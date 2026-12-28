#pragma once

#include "../internal.hpp"

#include <cstring>

namespace aurora::gx::fifo {

namespace detail {
extern uint8_t* sBufferData;
extern uint32_t sBufferSize;
extern uint32_t sBufferCapacity;
extern bool sInDisplayList;
extern uint8_t* sDlBuffer;
extern uint32_t sDlSize;
extern uint32_t sDlWritePos;
} // namespace detail

enum class ProcessingMode : uint8_t {
  // Process FIFO synchronously at drain()
  Drain,
  // Process FIFO synchronously at publish() (useful for profiling)
  Inline,
  // Process FIFO asynchronously on a worker thread; drain() synchronizes
  Thread
};
ProcessingMode processing_mode() noexcept;

void init();
void shutdown();

void begin_frame() noexcept;
void end_frame() noexcept;

// Out-of-line slow path: grows internal buffer then appends data
void write_data_grow(const void* data, uint32_t length);

inline void write_data(const void* data, const uint32_t length) {
  if (!detail::sInDisplayList)
    LIKELY {
      if (length <= detail::sBufferCapacity - detail::sBufferSize)
        LIKELY {
          std::memcpy(detail::sBufferData + detail::sBufferSize, data, length);
          detail::sBufferSize += length;
          return;
        }
      write_data_grow(data, length);
    }
  else if (length <= detail::sDlSize - detail::sDlWritePos) {
    std::memcpy(detail::sDlBuffer + detail::sDlWritePos, data, length);
    detail::sDlWritePos += length;
  }
}

inline void write_u8(const uint8_t val) {
  if (!detail::sInDisplayList)
    LIKELY {
      if (detail::sBufferSize < detail::sBufferCapacity)
        LIKELY {
          detail::sBufferData[detail::sBufferSize++] = val;
          return;
        }
      write_data_grow(&val, 1);
    }
  else if (detail::sDlWritePos < detail::sDlSize) {
    detail::sDlBuffer[detail::sDlWritePos++] = val;
  }
}

inline void write_u16(const uint16_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_u32(const uint32_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_u64(const uint64_t val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

inline void write_f32(const float val) {
  const auto out = bswap(val);
  write_data(&out, sizeof(out));
}

// Overwrites an unpublished u32 previously written at the given offset.
void patch_u32(uint32_t offset, uint32_t val);

// Marks a complete draw and publishes when the configured draw batch is full.
void finish_draw() noexcept;

// Makes commands written so far available to the FIFO processor.
void publish() noexcept;

// While held, publish() and finish_draw() hand the worker nothing; holding first publishes
// what was written before it. drain() releases the hold, after running the drain hook.
void hold_publish(bool hold) noexcept;
// Waits until the worker has processed every published command, leaving held ones held
// (no drain hook, no publish).
void wait_published();
// wait_published without the futex wait: a spin and short sleeps, for a fault handler.
void wait_published_polling() noexcept;
// Whether the worker has processed everything published.
bool published_processed() noexcept;
// Whether the caller is the FIFO processor's thread.
bool on_worker_thread() noexcept;
void (*set_drain_hook(void (*hook)()) noexcept)();

// The frame's end without waiting for the worker (aurora_end_frame_deferred): runs the drain
// hook, releases the hold, closes the frame (publish() hands nothing until begin_frame) and
// hands the worker every command written, in a buffer of their own, so the next frame's
// commands are written while it reads them. Returns the stream position the worker is done
// with the frame at (wait_frame).
uint64_t publish_frame() noexcept;
void wait_frame(uint64_t target) noexcept;
// Called at the start of every drain, to finish a frame publish_frame handed over first.
void set_pending_frame_hook(void (*hook)()) noexcept;
// While set, drain() only waits for what is published.
void set_publish_blocked(bool blocked) noexcept;

using DrawDoneCallback = void (*)();
DrawDoneCallback set_draw_done_callback(DrawDoneCallback callback) noexcept;

// Display list recording
void begin_display_list(uint8_t* buf, uint32_t size);
uint32_t end_display_list();
bool in_display_list();
/// Bytes written to the display list being recorded.
inline uint32_t display_list_size() { return detail::sDlWritePos; }

// Ensure all buffered commands have been processed.
void drain();

// Internal buffer inspection
const uint8_t* get_buffer_data();
uint32_t get_buffer_size();
// How much of the buffer is published (whole commands, which the worker may have processed).
uint32_t published_size() noexcept;
void clear_buffer();

} // namespace aurora::gx::fifo
