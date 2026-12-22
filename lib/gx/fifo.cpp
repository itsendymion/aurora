#include "fifo.hpp"

#include "../thread.hpp"
#include "command_processor.hpp"
#include "replay.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <chrono>

#include <tracy/Tracy.hpp>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace aurora::gx::fifo {
namespace detail {
uint8_t* sBufferData = nullptr;
uint32_t sBufferSize = 0;
uint32_t sBufferCapacity = 0;
bool sInDisplayList = false;
uint8_t* sDlBuffer = nullptr;
uint32_t sDlSize = 0;
uint32_t sDlWritePos = 0;
} // namespace detail

namespace {
constexpr Module Log{"aurora::gx::fifo"};
constexpr auto kProcessingMode = ProcessingMode::Thread;
// Draws are published to the worker in batches: each publish is a store and, when the
// worker sleeps, a wake, and per draw those cost the game thread more than the draw.
// A batch also closes when it holds kPublishBytes, so a run of large draws keeps the
// worker busy. AURORA_FIFO_DRAW_BATCH overrides the draw count (1 publishes every draw).
constexpr uint32_t kDefaultDrawBatchSize = 32;
constexpr uint32_t kPublishBytes = 16 * 1024;
uint32_t sDrawBatchSize = kDefaultDrawBatchSize;

bool sFrameActive = false;
uint32_t sPendingDraws = 0;
std::atomic<uint64_t> sPublished{0};
std::atomic<uint64_t> sProcessed{0};
uint64_t sStreamBase = 0;
std::mutex sBufferMutex;
std::atomic<uint32_t> sWorkerWake{0};
// Set while the worker is about to sleep or sleeping, and while drain() waits: a publish
// wakes the worker, and the worker notifies progress, only when the other side waits.
// Each flag is stored and the other side's value loaded in sequentially consistent
// order, so either the waiter sees the new value before it sleeps or the writer sees
// the flag and notifies.
std::atomic<bool> sWorkerSleeping{false};
std::atomic<bool> sDrainWaiting{false};
thread::Thread sWorkerThread;
std::atomic<DrawDoneCallback> sDrawDoneCallback{nullptr};
// GXAuroraHoldPublish and GXAuroraSetDrainHook: the caller's thread only (the game's).
bool sHoldPublish = false;
void (*sDrainHook)() = nullptr;

// A frame published whole at its end (publish_frame) is read from its own buffer, so the
// game can write the next frame's commands while the worker reads it: [sReadBase,
// sReadEnd) of the stream lives in sReadData. A read buffer the worker has finished is kept
// as the spare the next publish_frame writes into. Changed under sBufferMutex.
uint8_t* sReadData = nullptr;
uint32_t sReadCapacity = 0;
uint64_t sReadBase = 0;
uint64_t sReadEnd = 0;
uint8_t* sSpareData = nullptr;
uint32_t sSpareCapacity = 0;
// Runs at the start of every drain (aurora.cpp: finishes a frame published by
// publish_frame and opens the next), unless publishing is blocked (while that frame is being
// finished: a drain then only waits for what is published).
void (*sPendingHook)() = nullptr;
bool sInPendingHook = false;
bool sPublishBlocked = false;

void dispatch_draw_done() noexcept {
  if (const auto callback = sDrawDoneCallback.load(std::memory_order_acquire); callback != nullptr) {
    callback();
  }
}

void wake_worker() noexcept {
  sWorkerWake.fetch_add(1, std::memory_order_release);
  sWorkerWake.notify_all();
}

void process_to(uint64_t target, std::memory_order order) noexcept {
  uint64_t processed = sProcessed.load(std::memory_order_relaxed);
  while (processed < target) {
    ProcessResult result{};
    {
      std::unique_lock lock{sBufferMutex};
      if (sReadData != nullptr && processed < sReadEnd) {
        // A frame publish_frame handed over whole, in its own buffer, which the game neither
        // grows nor frees until the worker is past it: read without the lock, so the game's
        // next frame can grow its own buffer meanwhile.
        const uint8_t* data = sReadData + (processed - sReadBase);
        const auto size = static_cast<uint32_t>(std::min(target, sReadEnd) - processed);
        lock.unlock();
        result = process(data, size);
      } else {
        AURORA_ASSERT(processed >= sStreamBase && target <= sStreamBase + detail::sBufferSize,
                      "FIFO processing range [{}, {}) is outside buffered range [{}, {})", processed, target,
                      sStreamBase, sStreamBase + detail::sBufferSize);
        const auto start = static_cast<uint32_t>(processed - sStreamBase);
        const auto size = static_cast<uint32_t>(target - processed);
        result = process(detail::sBufferData + start, size);
      }
    }
    AURORA_ASSERT(result.bytesProcessed > 0 && result.bytesProcessed <= target - processed,
                  "FIFO processor made invalid progress: processed {} of {} remaining bytes", result.bytesProcessed,
                  target - processed);
    if (result.drawDone) {
      dispatch_draw_done();
    }
    processed += result.bytesProcessed;
    sProcessed.store(processed, order == std::memory_order_relaxed ? order : std::memory_order_seq_cst);
    if (sDrainWaiting.load(std::memory_order_seq_cst)) {
      sProcessed.notify_all();
    }
  }
}

std::atomic<std::thread::id> sWorkerId{};
std::atomic<int32_t> sWorkerSystemId{0};

void worker_main(std::stop_token token) noexcept {
  sWorkerId.store(std::this_thread::get_id(), std::memory_order_release);
#if defined(__linux__)
  sWorkerSystemId.store(static_cast<int32_t>(syscall(SYS_gettid)), std::memory_order_release);
#endif
  std::stop_callback wakeOnStop{token, wake_worker};
  while (true) {
    const uint32_t event = sWorkerWake.load(std::memory_order_acquire);
    const uint64_t processed = sProcessed.load(std::memory_order_relaxed);
    const uint64_t published = sPublished.load(std::memory_order_acquire);
    if (published != processed) {
      process_to(published, std::memory_order_release);
      continue;
    }

    if (token.stop_requested()) {
      break;
    }
    sWorkerSleeping.store(true, std::memory_order_seq_cst);
    if (sPublished.load(std::memory_order_seq_cst) != processed || token.stop_requested()) {
      sWorkerSleeping.store(false, std::memory_order_relaxed);
      continue;
    }
    sWorkerWake.wait(event, std::memory_order_acquire);
    sWorkerSleeping.store(false, std::memory_order_relaxed);
  }
}

// Publishes up to target and wakes the worker if it sleeps.
void publish_to(uint64_t target) noexcept {
  sPublished.store(target, std::memory_order_seq_cst);
  if (sWorkerSleeping.load(std::memory_order_seq_cst)) {
    wake_worker();
  }
}

// Under sBufferMutex: a read buffer the worker has finished becomes the spare.
void recycle_read_buffer_locked(uint64_t processed) noexcept {
  if (sReadData == nullptr || processed < sReadEnd) {
    return;
  }
  if (sSpareData == nullptr || sReadCapacity > sSpareCapacity) {
    free(sSpareData);
    sSpareData = sReadData;
    sSpareCapacity = sReadCapacity;
  } else {
    free(sReadData);
  }
  sReadData = nullptr;
  sReadCapacity = 0;
}

void wait_processed(uint64_t target) noexcept {
  uint64_t processed = sProcessed.load(std::memory_order_acquire);
  if (processed < target) {
    sDrainWaiting.store(true, std::memory_order_seq_cst);
    processed = sProcessed.load(std::memory_order_seq_cst);
    while (processed < target) {
      sProcessed.wait(processed, std::memory_order_acquire);
      processed = sProcessed.load(std::memory_order_acquire);
    }
    sDrainWaiting.store(false, std::memory_order_relaxed);
  }
}

void start_worker() {
  if (kProcessingMode != ProcessingMode::Thread || sWorkerThread.joinable()) {
    return;
  }
  sWorkerThread = thread::Thread{{
                                     .name = "Aurora FIFO processor",
                                     .affinity = thread::Affinity::SharedCache,
                                 },
                                 worker_main};
}

void stop_worker() {
  if (!sWorkerThread.joinable()) {
    return;
  }
  sWorkerThread.request_stop();
  sWorkerThread.join();
  sWorkerSystemId.store(0, std::memory_order_release);
}
} // namespace

ProcessingMode processing_mode() noexcept { return kProcessingMode; }

void init() {
  stop_worker();

  constexpr uint32_t initialCapacity = 64 * 1024;
  free(detail::sBufferData);
  detail::sBufferData = static_cast<uint8_t*>(malloc(initialCapacity));
  AURORA_ASSERT(detail::sBufferData != nullptr, "fifo::init: failed to allocate {} bytes", initialCapacity);
  detail::sBufferSize = 0;
  detail::sBufferCapacity = initialCapacity;
  detail::sInDisplayList = false;
  detail::sDlBuffer = nullptr;
  detail::sDlSize = 0;
  detail::sDlWritePos = 0;

  free(sReadData);
  free(sSpareData);
  sReadData = nullptr;
  sReadCapacity = 0;
  sReadBase = 0;
  sReadEnd = 0;
  sSpareData = nullptr;
  sSpareCapacity = 0;
  sPublishBlocked = false;

  sFrameActive = false;
  sPendingDraws = 0;
  sStreamBase = 0;
  sPublished.store(0, std::memory_order_relaxed);
  sProcessed.store(0, std::memory_order_relaxed);
  sWorkerWake.store(0, std::memory_order_relaxed);
  sWorkerSleeping.store(false, std::memory_order_relaxed);
  sDrainWaiting.store(false, std::memory_order_relaxed);
  sDrawBatchSize = kDefaultDrawBatchSize;
  if (const char* batch = std::getenv("AURORA_FIFO_DRAW_BATCH"); batch != nullptr && *batch != '\0') {
    const long value = std::strtol(batch, nullptr, 10);
    sDrawBatchSize = value >= 1 ? static_cast<uint32_t>(std::min<long>(value, 1 << 20)) : 1;
  }

  start_worker();
}

void shutdown() { stop_worker(); }

void begin_frame() noexcept { sFrameActive = true; }

void end_frame() noexcept {
  sFrameActive = false;
  clear_draw_cache(); // command_processor
}

void write_data_grow(const void* data, uint32_t length) {
  const uint64_t needed64 = static_cast<uint64_t>(detail::sBufferSize) + length;
  AURORA_ASSERT(needed64 <= std::numeric_limits<uint32_t>::max(), "fifo::write_data: buffer size overflow");
  const auto needed = static_cast<uint32_t>(needed64);
  const auto doubledCapacity = static_cast<uint64_t>(detail::sBufferCapacity) * 2;
  const auto newCapacity = static_cast<uint32_t>(
      std::min<uint64_t>(std::max(doubledCapacity, needed64), std::numeric_limits<uint32_t>::max()));
  const auto grow = [newCapacity] {
    auto* resized = static_cast<uint8_t*>(realloc(detail::sBufferData, newCapacity));
    AURORA_ASSERT(resized != nullptr, "fifo::write_data: failed to allocate {} bytes", newCapacity);
    detail::sBufferData = resized;
  };
  if (sWorkerThread.joinable()) {
    std::lock_guard lock{sBufferMutex};
    grow();
  } else {
    grow();
  }
  std::memcpy(detail::sBufferData + detail::sBufferSize, data, length);
  detail::sBufferSize = needed;
  detail::sBufferCapacity = newCapacity;
}

void publish() noexcept {
  if (!sFrameActive || sHoldPublish || kProcessingMode == ProcessingMode::Drain || detail::sInDisplayList) {
    return;
  }

  const uint64_t target = sStreamBase + detail::sBufferSize;
  if (target > sPublished.load(std::memory_order_relaxed)) {
    sPendingDraws = 0;
    if (kProcessingMode == ProcessingMode::Thread) {
      publish_to(target);
    } else {
      sPublished.store(target, std::memory_order_release);
      process_to(target, std::memory_order_relaxed);
    }
  }
}

DrawDoneCallback set_draw_done_callback(DrawDoneCallback callback) noexcept {
  return sDrawDoneCallback.exchange(callback, std::memory_order_acq_rel);
}

void finish_draw() noexcept {
  if (!sFrameActive || sHoldPublish || kProcessingMode == ProcessingMode::Drain || detail::sInDisplayList) {
    return;
  }
  if (++sPendingDraws >= sDrawBatchSize ||
      sStreamBase + detail::sBufferSize - sPublished.load(std::memory_order_relaxed) >= kPublishBytes) {
    publish();
  }
}

void patch_u32(uint32_t offset, uint32_t val) {
  AURORA_ASSERT(!detail::sInDisplayList && offset <= detail::sBufferSize &&
                    sizeof(uint32_t) <= detail::sBufferSize - offset,
                "fifo::patch_u32: invalid patch offset {} (buffer size {})", offset, detail::sBufferSize);
  AURORA_ASSERT(sStreamBase + offset >= sPublished.load(std::memory_order_relaxed),
                "fifo::patch_u32: offset {} is below the published watermark", offset);
  const auto out = bswap(val);
  std::memcpy(detail::sBufferData + offset, &out, sizeof(out));
}

void begin_display_list(uint8_t* buf, uint32_t size) {
  detail::sInDisplayList = true;
  detail::sDlBuffer = buf;
  detail::sDlSize = size;
  detail::sDlWritePos = 0;
}

uint32_t end_display_list() {
  detail::sInDisplayList = false;
  const uint32_t bytesWritten = detail::sDlWritePos;
  const uint32_t padded = (bytesWritten + 31) & ~31u;
  while (detail::sDlWritePos < padded && detail::sDlWritePos < detail::sDlSize) {
    detail::sDlBuffer[detail::sDlWritePos++] = 0;
  }
  detail::sDlBuffer = nullptr;
  detail::sDlSize = 0;
  detail::sDlWritePos = 0;
  return padded;
}

bool in_display_list() { return detail::sInDisplayList; }

void hold_publish(bool hold) noexcept {
  if (hold && !sHoldPublish) {
    // What came before the hold goes to the worker now: wait_published() covers it.
    publish();
  }
  sHoldPublish = hold;
}

void (*set_drain_hook(void (*hook)()) noexcept)() {
  const auto previous = sDrainHook;
  sDrainHook = hook;
  return previous;
}

void wait_published() {
  const uint64_t target = sPublished.load(std::memory_order_relaxed);
  if (kProcessingMode != ProcessingMode::Thread) {
    process_to(target, std::memory_order_relaxed);
    return;
  }
  wait_processed(target);
}

void wait_published_polling() noexcept {
  const uint64_t target = sPublished.load(std::memory_order_acquire);
  for (uint32_t spins = 0; sProcessed.load(std::memory_order_acquire) < target; ++spins) {
    if (spins < 64) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds{20});
    }
  }
}

bool on_worker_thread() noexcept { return sWorkerId.load(std::memory_order_acquire) == std::this_thread::get_id(); }

bool published_processed() noexcept {
  return sProcessed.load(std::memory_order_acquire) >= sPublished.load(std::memory_order_acquire);
}

uint64_t publish_frame() noexcept {
  if (sDrainHook != nullptr) {
    sDrainHook();
  }
  sHoldPublish = false;
  sFrameActive = false;
  sPendingDraws = 0;
  const uint64_t target = sStreamBase + detail::sBufferSize;
  if (detail::sBufferSize == 0) {
    return sPublished.load(std::memory_order_relaxed);
  }
  if (kProcessingMode != ProcessingMode::Thread) {
    sPublished.store(target, std::memory_order_relaxed);
    process_to(target, std::memory_order_relaxed);
    std::lock_guard lock{sBufferMutex};
    sStreamBase = target;
    detail::sBufferSize = 0;
    return target;
  }
  {
    // The frame's buffer goes to the worker; the game writes the next frame into the spare.
    std::lock_guard lock{sBufferMutex};
    const uint64_t processed = sProcessed.load(std::memory_order_acquire);
    recycle_read_buffer_locked(processed);
    AURORA_ASSERT(sReadData == nullptr, "fifo::publish_frame: the frame before is still being read");
    sReadData = detail::sBufferData;
    sReadCapacity = detail::sBufferCapacity;
    sReadBase = sStreamBase;
    sReadEnd = target;
    if (sSpareData == nullptr) {
      sSpareCapacity = 64 * 1024;
      sSpareData = static_cast<uint8_t*>(malloc(sSpareCapacity));
      AURORA_ASSERT(sSpareData != nullptr, "fifo::publish_frame: failed to allocate {} bytes", sSpareCapacity);
    }
    detail::sBufferData = sSpareData;
    detail::sBufferCapacity = sSpareCapacity;
    sSpareData = nullptr;
    sSpareCapacity = 0;
    sStreamBase = target;
    detail::sBufferSize = 0;
  }
  publish_to(target);
  return target;
}

void wait_frame(uint64_t target) noexcept {
  if (kProcessingMode == ProcessingMode::Thread) {
    wait_processed(target);
  }
}

void set_pending_frame_hook(void (*hook)()) noexcept { sPendingHook = hook; }

void set_publish_blocked(bool blocked) noexcept { sPublishBlocked = blocked; }

void drain() {
  if (sPublishBlocked) {
    // A frame published whole is being finished: what follows it waits for the next frame.
    wait_published();
    return;
  }
  if (sPendingHook != nullptr && !sInPendingHook) {
    // A frame published whole (publish_frame) is finished first, and the next one opened.
    sInPendingHook = true;
    sPendingHook();
    sInPendingHook = false;
  }
  // The hook runs first, at every drain: it may fill memory the held commands point at.
  if (sDrainHook != nullptr) {
    sDrainHook();
  }
  sHoldPublish = false;
  if (detail::sBufferSize == 0) {
    return;
  }

  ZoneScoped;
  const uint64_t target = sStreamBase + detail::sBufferSize;

  switch (kProcessingMode) {
  case ProcessingMode::Drain:
  case ProcessingMode::Inline:
    sPublished.store(target, std::memory_order_relaxed);
    process_to(target, std::memory_order_relaxed);
    break;
  case ProcessingMode::Thread: {
    publish_to(target);

    uint64_t processed = sProcessed.load(std::memory_order_acquire);
    if (processed < target) {
      sDrainWaiting.store(true, std::memory_order_seq_cst);
      processed = sProcessed.load(std::memory_order_seq_cst);
      while (processed < target) {
        sProcessed.wait(processed, std::memory_order_acquire);
        processed = sProcessed.load(std::memory_order_acquire);
      }
      sDrainWaiting.store(false, std::memory_order_relaxed);
    }
    break;
  }
  }

  if (replay::capturing()) {
    replay::append(detail::sBufferData, detail::sBufferSize);
  }
  {
    std::lock_guard lock{sBufferMutex};
    recycle_read_buffer_locked(target);
    sStreamBase = target;
    detail::sBufferSize = 0;
  }
  sPendingDraws = 0;
}

const uint8_t* get_buffer_data() { return detail::sBufferData; }
uint32_t get_buffer_size() { return detail::sBufferSize; }
uint32_t published_size() noexcept {
  const uint64_t published = sPublished.load(std::memory_order_relaxed);
  return published > sStreamBase ? static_cast<uint32_t>(published - sStreamBase) : 0;
}

void clear_buffer() {
  const uint64_t processed = sProcessed.load(std::memory_order_acquire);
  AURORA_ASSERT(sPublished.load(std::memory_order_acquire) == processed,
                "fifo::clear_buffer: published commands are still pending");
  std::lock_guard lock{sBufferMutex};
  recycle_read_buffer_locked(processed);
  if (replay::capturing()) {
    replay::append(detail::sBufferData, static_cast<u32>(processed - sStreamBase));
  }
  sStreamBase = processed;
  detail::sBufferSize = 0;
  sPendingDraws = 0;
}

} // namespace aurora::gx::fifo

extern "C" int32_t aurora_fifo_thread_id() {
  return aurora::gx::fifo::sWorkerSystemId.load(std::memory_order_acquire);
}
