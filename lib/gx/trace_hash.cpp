#include "trace_hash.hpp"

#include "../gfx/hash.hpp"
#include "replay.hpp"

#include <aurora/gfx.h>

#include <absl/container/flat_hash_map.h>

#include <cstdlib>
#include <cstring>

namespace aurora::gx::trace_hash {
bool g_stream = false;
bool g_draws = false;
bool g_unmerged = false;
u64 g_frames = 0;

namespace {
AuroraTraceMapper sMapper = nullptr;
// Written by the decoder (the FIFO thread, or the game thread when it drains), read by the
// game thread once the FIFO is drained (aurora_gx_trace_take).
Hasher sStream;
Hasher sDraws;
absl::flat_hash_map<u64, u64> sBindGroups;

// The chunk being decoded: its start, and where the bytes not yet hashed begin.
const u8* sChunk = nullptr;
size_t sDone = 0;
bool sActive = false;

void flush(size_t offset) noexcept {
  if (offset > sDone) {
    sStream.update(sChunk + sDone, offset - sDone);
  }
  if (offset > sDone) {
    sDone = offset;
  }
}
} // namespace

u32 map_pointer(const void* host) noexcept {
  if (host == nullptr || sMapper == nullptr) {
    return 0;
  }
  return sMapper(host);
}

void stream_begin(const u8* data) noexcept {
  sActive = g_stream && !replay::replaying();
  sChunk = data;
  sDone = 0;
}

void stream_pointer(size_t offset) noexcept {
  if (!sActive) {
    return;
  }
  flush(offset);
  u64 big;
  std::memcpy(&big, sChunk + offset, sizeof(big));
  const auto host = reinterpret_cast<const void*>(static_cast<uintptr_t>(bswap(big)));
  const u32 mapped = map_pointer(host);
  // A pointer with no guest address (host memory of the port's own) hashes as a marker, not
  // as its address, which changes from run to run.
  const u8 kind = host == nullptr ? 0 : mapped != 0 ? 1 : 2;
  sStream.update(kind);
  sStream.update(mapped);
  sDone = offset + sizeof(big);
}

void stream_skip(size_t offset, size_t length) noexcept {
  if (!sActive) {
    return;
  }
  flush(offset);
  sDone = offset + length;
}

void stream_end(size_t offset) noexcept {
  if (!sActive) {
    return;
  }
  flush(offset);
  sActive = false;
}

void note_bind_group(u64 ref, u64 key) noexcept {
  if (!replay::replaying()) {
    sBindGroups[ref] = key;
  }
}

u64 bind_group_key(u64 ref) noexcept {
  if (ref == 0) {
    return 0;
  }
  const auto it = sBindGroups.find(ref);
  return it != sBindGroups.end() ? it->second : 1; // 1: a bind group the trace never saw built
}

u32 g_scalesAt = 0;
static absl::flat_hash_map<u64, u32> sUnreadScales;
void note_unread_scales(u64 pipeline, u32 at) noexcept { sUnreadScales[pipeline] = at; }
u32 unread_scales(u64 pipeline) noexcept {
  const auto it = sUnreadScales.find(pipeline);
  return it != sUnreadScales.end() ? it->second : ~0u;
}

void update_draws(const void* data, size_t size) noexcept {
  if (size != 0) {
    sDraws.update(data, size);
  }
}
} // namespace aurora::gx::trace_hash

using namespace aurora::gx;

void aurora_gx_trace_begin(AuroraTraceMapper mapper, bool stream, bool draws) {
  trace_hash::sMapper = mapper;
  trace_hash::g_stream = stream;
  trace_hash::g_draws = draws;
  trace_hash::g_unmerged = draws && std::getenv("AURORA_TRACE_DRAW_LIST") != nullptr;
  trace_hash::g_frames = 0;
  trace_hash::sStream = aurora::Hasher{};
  trace_hash::sDraws = aurora::Hasher{};
}

void aurora_gx_trace_take(uint64_t* stream, uint64_t* draws) {
  if (stream != nullptr) {
    *stream = trace_hash::g_stream ? trace_hash::sStream.digest() : 0;
  }
  if (draws != nullptr) {
    *draws = trace_hash::g_draws ? trace_hash::sDraws.digest() : 0;
  }
  trace_hash::sStream = aurora::Hasher{};
  trace_hash::sDraws = aurora::Hasher{};
  ++trace_hash::g_frames;
  // Every frame's first draw builds its bind groups again (fifo::end_frame clears the draw
  // cache), so the map need hold only this frame's.
  trace_hash::sBindGroups.clear();
}
