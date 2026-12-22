#pragma once

// Per-frame hashes of what the game hands aurora and of what aurora's decoder hands the
// GPU (skies-eternal fork change, aurora_gx_trace_begin in GXAurora.h). Both exist to prove
// that a performance change draws exactly the same thing on every frame without comparing
// pictures:
//
//  - The stream hash covers every byte the decoder reads from the FIFO, command by command,
//    with each host pointer in it (array bases, texture and TLUT data, copy destinations)
//    replaced by the address the caller's mapper gives it, and with aurora's own object ids
//    and data versions left out (they name objects, they are not what is drawn).
//  - The draw hash covers each render pass the decoder seals: its targets and clears, its
//    viewport and scissor commands, and for each GX draw the pipeline, every bound texture's
//    content (the hash the texture was made from, or the copy it came from) and sampler,
//    and the vertex, index, uniform and storage bytes the draw reads.
//
// Neither runs while a frame replay (--fps) decodes its kept stream.

#include "../internal.hpp"

#include <dolphin/types.h>

#include <cstddef>
#include <cstdint>

namespace aurora::gx::trace_hash {
extern bool g_stream;
extern bool g_draws;
extern bool g_unmerged; // AURORA_TRACE_DRAW_LIST: each draw stays its own (gfx/recording.cpp trace_draw)
extern u64 g_frames;    // frames taken since the trace began

// The stream: begin at the start of a decoded chunk, pointer/skip for fields inside it (by
// offset from the chunk's start), end with the chunk offset reached.
void stream_begin(const u8* data) noexcept;
void stream_pointer(size_t offset) noexcept; // an 8-byte big-endian host pointer
void stream_skip(size_t offset, size_t length) noexcept;
void stream_end(size_t offset) noexcept;

// The guest address the caller's mapper gives a host pointer (0 for none).
u32 map_pointer(const void* host) noexcept;

// Draws: a bind group's textures and samplers, keyed by its ref; then each sealed pass.
void note_bind_group(u64 ref, u64 key) noexcept;
u64 bind_group_key(u64 ref) noexcept;
// Where in a pipeline's uniforms the texture coordinate scales lie (128 bytes of the last texture sizes the
// game set), when its shader never reads them: only the indirect texture stages do (shader.cpp). ~0 when it does.
void note_unread_scales(u64 pipeline, u32 at) noexcept;
u32 unread_scales(u64 pipeline) noexcept;
extern u32 g_scalesAt; // where the last uniforms filled have them (shader_info.cpp fill_uniform)
void update_draws(const void* data, size_t size) noexcept;
template <typename T>
void update_draws(const T& value) noexcept {
  update_draws(&value, sizeof(T));
}
} // namespace aurora::gx::trace_hash
