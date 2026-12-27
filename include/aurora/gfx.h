#ifndef AURORA_GFX_H
#define AURORA_GFX_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

extern "C" {
#else
#include <stddef.h>
#include "stdint.h"
#endif

#if !defined(NDEBUG) && !defined(AURORA_GFX_DEBUG_GROUPS)
#define AURORA_GFX_DEBUG_GROUPS
#endif

void push_debug_group(const char* label);
void pop_debug_group();

typedef struct {
  uint32_t queuedPipelines;
  uint32_t createdPipelines;
  uint32_t drawCallCount;
  uint32_t mergedDrawCallCount;
  uint32_t lastVertSize;
  uint32_t lastUniformSize;
  uint32_t lastIndexSize;
  uint32_t lastStorageSize;
  uint32_t lastTextureUploadSize;
  // Pipelines a draw has asked for that are still compiling. Unlike queuedPipelines,
  // this leaves out the startup warmup of every pipeline in the pipeline cache.
  uint32_t requestedPipelines;
} AuroraStats;

const AuroraStats* aurora_get_stats();
float aurora_get_fps();

void aurora_enable_vsync(bool enabled);

// The player's texture filtering (skies-eternal fork change), for perspective draws only: the
// 2D overlay keeps the game's choice. filter: as the game sets each texture, Sharp (nearest,
// crisp texels) or Smooth (linear). anisotropy: 0 or 1 leaves it to the game (GX_ANISO_*,
// scaled to AuroraConfig.maxTextureAnisotropy); 2 to 16 is forced on every texture drawn with
// linear filtering, as Dolphin's setting is, and never on one the game filters nearest both
// ways. Takes effect from the next texture bound.
typedef enum {
  AURORA_TEXTURE_FILTER_GAME,
  AURORA_TEXTURE_FILTER_NEAREST,
  AURORA_TEXTURE_FILTER_LINEAR,
} AuroraTextureFilter;
void aurora_set_texture_filtering(AuroraTextureFilter filter, uint16_t anisotropy);

// Keeps the scene's normals from the next frame on (skies-eternal fork change), where the device can,
// for a game that knows it will resolve them. Otherwise the first resolve that asks for them turns
// them on for the frame after it, whose draws all need pipelines for the new target.
void aurora_want_normals();

// Whether a draw of the frame being recorded wanted a pipeline that was still compiling
// (skies-eternal fork change), so that it may be left out of the picture: for a game that would
// rather not show such a picture. Read after the draws and before the frame's end. False once the
// pipelines are there, and for one that failed to compile, which no wait brings back.
bool aurora_frame_lacks_pipelines();

// Merge small draws (skies-eternal fork change; off by default, or AURORA_MERGE_SMALL_DRAWS=1).
// For a game that invalidates the vertex cache before every primitive and points a texture
// coordinate array at each primitive's own few coordinates, so no two draws share state: an
// array whose bytes match its last upload reuses it, small texture coordinate arrays are carried
// in the vertex stream, and draws that then share state merge. Far fewer draws on a tile-based
// GPU; the pictures differ only in texture detail along edges where a merged triangle meets an
// earlier one (see command_processor.cpp). Call before the frame it should apply to.
void aurora_gx_merge_small_draws(bool enabled);

// Per-frame hashes for proving a change draws the same thing (skies-eternal fork change; off
// until aurora_gx_trace_begin). The stream hash covers every byte the decoder reads from the
// FIFO, with each host pointer in it replaced by mapper's address for it (0 when it has
// none) and aurora's object ids and data versions left out. The draw hash covers each render
// pass the decoder seals: targets, clears, viewports, scissors, and per GX draw the pipeline,
// each bound texture's content key and sampler, and the vertex, index, uniform and storage
// bytes it reads. aurora_gx_trace_take, after aurora_end_frame, gives the frame's two hashes
// (0 for one not taken) and starts the next frame's. mapper is called on the FIFO thread.
typedef uint32_t (*AuroraTraceMapper)(const void* host);
void aurora_gx_trace_begin(AuroraTraceMapper mapper, bool stream, bool draws);
void aurora_gx_trace_take(uint64_t* stream, uint64_t* draws);

// The FIFO processor's thread, as the system numbers it (gettid: Linux and Android; 0 elsewhere
// or before it runs), for a caller that chooses the cores the game's threads run on.
int32_t aurora_fifo_thread_id();

// Frame replay, for frame rates above the game's own (skies-eternal, decision 0019 fork
// change; off by default, and nothing below runs until aurora_replay_enable(true)).
//
// aurora_replay_begin_tick, right after aurora_begin_frame, starts keeping the frame's GX
// stream and copies the decoder's state. aurora_replay_close_tick, after the frame's last
// GX command, drains the FIFO and stops keeping. aurora_end_frame_hidden then ends the
// frame without presenting it and pairs each draw with the previous tick's. Each
// aurora_replay_draw(blend), inside a frame of its own (aurora_begin_frame ...
// aurora_end_frame), decodes the kept stream again from the copied state with every draw's
// matrices blended from the previous tick (0) to this one (1), skipping draw-done,
// depth snapshots and evictions; false if it could not. aurora_replay_end_tick, after the
// last of them, puts back the state the tick ended with.
typedef struct {
  uint32_t records;  // distinct matrix sets the last closed tick drew with
  uint32_t matched;  // of those, paired with one from the tick before
  uint32_t rejected; // paired, but moved too far to blend
  bool cut;          // the tick looked like a camera cut and is not blended
  uint32_t bytes;    // size of the kept stream
  uint32_t blended;  // draws blended, all replays so far
  uint32_t unknown;  // replayed uniform builds with no record, all replays so far
  uint32_t replays;  // replays so far
  // Draws with positions in the stream (the game transformed them on the CPU): their
  // positions are blended the same way, pairing each with the previous tick's draw of the
  // same format, primitive, vertex count and texture coordinates, nearest first.
  uint32_t draws;         // such draws in the last closed tick
  uint32_t drawsMatched;  // of those, paired with one from the tick before
  uint32_t drawsRejected; // paired, but moved too far to blend
  uint32_t drawsWorldStill; // paired as having stood still in the world while the camera moved
  uint32_t drawsBlended;  // draws whose positions were blended, all replays so far
  uint32_t ticksSkipped;  // ticks not replayed because something drew outside the stream, so far
  // Of the paired position draws of the last closed tick, those that turned as a rigid body
  // (a propeller): blended along the turn rather than straight across it.
  uint32_t drawsRigid;
  // Uniform builds whose colours, fog or texture matrices were blended, all replays so far
  // (each of those is also in blended).
  uint32_t looksBlended;
  // Position draws whose vertex colours were blended (the screen fade), all replays so far.
  uint32_t colorsBlended;
  // Of the paired position draws of the last closed tick, by how their texture coordinates in
  // the stream changed: moved a little (a scroll, blended), stepped by a cell or more (a
  // flipbook, not blended), or drew another texture (a flipbook of textures); and of the
  // stepped or swapped ones, those drawn additively (a glow, a flame).
  uint32_t drawsUvMoved;
  uint32_t drawsUvStepped;
  uint32_t drawsTexSwapped;
  uint32_t drawsStepAdditive;
  // Draws of the last closed tick with texture coordinates in the stream but indexed
  // positions: not paired, so their coordinates are never blended.
  uint32_t drawsUvUnpaired;
  // Position draws whose texture coordinates were blended, all replays so far.
  uint32_t uvsBlended;
  // Indexed texture coordinate arrays the game rewrote between ticks (Noxus's vortex) and
  // that were blended, all replays so far.
  uint32_t uvArraysBlended;
  // Flipbook draws drawn twice, the previous tick's cell and this one's cross-faded
  // (crossfade=1), all replays so far.
  uint32_t crossfaded;
  // Marks (aurora_replay_mark) whose callback a replay ran, all replays so far.
  uint32_t marksReplayed;
  // The last closed tick's distinct views (aurora_replay_view), tasks that drew
  // (aurora_replay_task), and draws made inside a task and under a view.
  uint32_t views;
  uint32_t tasks;
  uint32_t drawsInTask;
  uint32_t drawsUnderView;
  // Uniform builds a replay placed (another camera, a moved or hidden task), all replays so far.
  uint32_t drawsPlaced;
} AuroraReplayStats;

void aurora_replay_enable(bool enabled);
void aurora_replay_begin_tick();
void aurora_replay_close_tick();
void aurora_end_frame_hidden();
bool aurora_replay_draw(float blend);
// aurora_replay_draw with the motion and the looks placed apart. motion places matrices,
// positions in the stream, texture coordinates and texture matrices: 0 the previous tick, 1
// this one, and above 1 (up to 2) ahead of it, carried on at the rate they moved between the
// two ticks (extrapolated). looks places colours, fog, vertex colours and a crossfade's
// weight, 0 to 1 only: a fade is never shown ahead of the tick. Draws that are not paired, a
// pair that moved too far and a cut tick are shown as the tick has them, as by
// aurora_replay_draw. aurora_replay_draw(b) is aurora_replay_draw_at(b, b).
bool aurora_replay_draw_at(float motion, float looks);

// Views and tasks: what each draw of the kept tick was drawn under and by whom, so a replay
// can draw part of the scene from another camera, or move or leave out one task's draws
// (skies-eternal's docs/design/true-high-fps.md, step 2: the live player and camera, the live
// battle leader and slow motion stand on these). All of it is off until a call asks for it.
//
// aurora_replay_view, while a tick is kept: the game's camera from here on, the 3x4 row-major
// world-to-view matrix its models are multiplied by (null: none). A draw made under a
// perspective projection after it is under that view; an orthographic one (the HUD, menus)
// never is. The same matrix marked again is the same view.
void aurora_replay_view(const float* view);
// aurora_replay_task, while a tick is kept: the task whose draws follow (any non-zero id the
// caller chooses; 0 none), until the next call.
void aurora_replay_task(uint64_t task);
// aurora_replay_name, while a tick is kept: the draws that follow are pieces of one thing, in an order of
// their own that does not change, until the next call; 0: of nothing named. The caller gives a thing the same
// name (any non-zero id) in every tick it lives, and never to another; a thing drawn in several goes, in any
// order, has a part number for each. Those that write no depth pair with the same piece of that thing in the
// previous tick, all of them or none, and with none when it was not there; the rest, and all of a thing with a
// part said twice in a tick or whose pieces changed, pair as unnamed draws do.
void aurora_replay_name(uint64_t name, uint32_t part);
// Added to the part: the draws keep the name where they write depth too. Without it such a draw is taken for a
// solid thing's, which pairs well enough without a name.
#define AURORA_REPLAY_PART_ANY_DEPTH 0x80000000u
// For the kept tick's replays (cleared when the next tick begins): leave out a task's draws,
// or draw them moved by `world` (3x4 row major, applied in world space before the camera;
// null stops). Only draws under a view can move.
void aurora_replay_hide_task(uint64_t task, bool hidden);
void aurora_replay_move_task(uint64_t task, const float* world);
// For the replays from now on: draw the draws under the kept tick's last view as if the
// camera were `view` (world to view, 3x4 row major; null: the replay's own camera). The tick's
// own view leaves every draw exactly as it is. Lights move with the camera; the projection
// does not change.
void aurora_replay_set_camera(const float* view);
// For the replays from now on: draws under the kept tick's last view with a perspective
// projection have it scaled about the screen's centre by `zoom` (above 1 narrows the field of
// view), and their far plane and perspective fog moved `reach` further out, the near plane
// kept (1 and 0: as the tick has them). For a camera moved `reach` away from the game's eye:
// every draw then still reaches as far past the game's eye, and fogs it as the game did.
void aurora_replay_set_lens(float zoom, float reach);
// For the replays from now on: leave out every draw under an orthographic projection made in
// no task (aurora_replay_task 0): in skies-eternal the message window and the port's own 2D;
// a task's 2D (the HUD, a full-screen tint, a shadow's finishing pass) is left to
// aurora_replay_hide_task. False draws them again.
void aurora_replay_hide_2d(bool hidden);
// Draws the task made in the last closed tick.
uint32_t aurora_replay_task_draws(uint64_t task);
void aurora_replay_end_tick();
// Whether the last closed tick's first decode read game memory overlapping [data, data +
// size) (vertex arrays, indexed matrix loads, textures, TLUTs), so its replays would read
// it again: a block the game freed during the tick matters only if this is true.
bool aurora_replay_reads(const void* data, size_t size);
// A block of game memory the game freed after the kept tick's stream read it: its bytes as
// freed, and where in the stream it was freed (aurora_replay_position, called at the free).
typedef struct {
  const void* data;
  const void* copy;
  size_t size;
  size_t position;
} AuroraReplayFreed;
// Where the kept tick's stream stands: past every command aurora has been handed. Taken when
// the game frees a block, once aurora has processed the commands that read it. SIZE_MAX once
// the tick is closed.
size_t aurora_replay_position();
// The blocks freed since the kept tick began that its stream read, in the order freed. Its
// replays read each one's copy for the commands before its position, so a picture is right
// whatever the game has put there since. The list is kept until the next call or the next
// tick; the copies are the caller's and must stay until then. Without this a replay reads
// what the memory holds now.
void aurora_replay_set_freed(const AuroraReplayFreed* blocks, size_t count);
// Something drew into the tick being kept by calling the renderer directly (aurora::gfx::
// create_pass, resolve_pass, push_custom_draw: the port's padded texture copy) rather than
// through the GX stream. A replay decodes only the stream, so it would miss that drawing
// and could rebuild a copied texture without it: the tick is not replayed, and is shown as
// it is.
void aurora_replay_skip_tick();
// A pass the game's side draws by calling the renderer directly (aurora::gfx::resolve_pass,
// push_encoder_task, push_custom_draw: the port's cel-shading outlines and bloom), at a
// point of the tick that the replays should repeat. Called just before that drawing, while
// a tick is kept, it drains the FIFO and marks the stream there with `callback` and a copy
// of `size` bytes at `data` (at most 256); each replay calls callback(copy, size) when its
// decode reaches the mark, to draw the pass again over the replayed picture. Outside a kept
// tick it does nothing. The callback must draw only from the renderer and its copy, not
// from game state, which has moved on by the time a replay runs.
typedef void (*AuroraReplayMarkCallback)(const void* data, size_t size);
void aurora_replay_mark(AuroraReplayMarkCallback callback, const void* data, size_t size);
// camera (1: draws under a view blend in world space and the camera on its own), forceview,
// maxturn, jumprel, jumpabs, cutmin, cutfraction, nearestmax, blend (0 draws replays unblended),
// vertices (0 leaves positions in the stream unblended), rotation (0 blends matrices element by
// element), rigid (the residual a turning draw may have, 0 never turns), rigidmin (degrees),
// colors (0 leaves colours, fog and texture matrices unblended), colormax, texjump (also for
// texture coordinates in the stream), uvs (0 leaves texture coordinates in the stream
// unblended), crossfade (1 cross-fades additive flipbooks; off by default), debug.
bool aurora_replay_set_tunable(const char* name, float value);
const AuroraReplayStats* aurora_replay_stats();

#ifdef __cplusplus
}
#endif

#endif
