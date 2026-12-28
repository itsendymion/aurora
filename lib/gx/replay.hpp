#pragma once

// Frame replay for high frame rates (aurora_replay_*, include/aurora/gfx.h).
//
// While enabled, the bytes of one frame's GX stream (a game tick) are kept as the FIFO
// drains them, and the command processor's state is copied when the frame opens and when
// it closes. aurora_replay_draw decodes the kept bytes again into another frame, starting
// from the opening state, with every draw's matrices blended between the previous frame
// and this one, and without the side effects of the first decode (draw-done, depth
// snapshots, evictions). Off by default; when off, none of this runs.

#include "../internal.hpp"
#include "../gfx/texture.hpp"

#include <array>
#include <span>
#include <vector>

#include <dolphin/gx/GXEnum.h>

namespace aurora::gx {
struct AttrArray;
}

namespace aurora::gx::replay {

// The FIFO is keeping the bytes it drains.
bool capturing() noexcept;
// Called by the FIFO with the bytes a drain or clear consumed, in order.
void append(const u8* data, u32 size) noexcept;

// The command processor is decoding a replay (no side effects).
bool replaying() noexcept;
// A replay met bytes it cannot decode; it stops, and the picture is dropped.
void fail(const char* why) noexcept;
bool failed() noexcept;

// The first decode of a kept frame read `size` bytes of game memory at `data` (vertex
// arrays, indexed matrix loads, textures, TLUTs): a replay may read them again.
void note_read(const void* data, size_t size) noexcept;
// Where to read [data, data + size) of game memory from: `data` itself, or on a replay, where
// the game freed that memory after the commands here first read it, a copy of the bytes it held
// (aurora_replay_set_freed), valid until the next replay.
const void* source(const void* data, size_t size) noexcept;

// A draw's vertex bytes as the FIFO holds them: on the first decode, records the
// positions of a draw that has them in the stream (GX_DIRECT); on a replay, returns the
// bytes with those positions blended toward the previous tick's matching draw (in a buffer
// valid until the next call), or `data` itself.
const u8* vertices(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept;

// A texture the previous tick's draw sampled, by texture map.
struct PreviousTexture {
  u32 map;
  gfx::TextureBind bind;
};
struct Crossfade {
  const u8* previous = nullptr; // the vertices with the previous tick's texture coordinates
  float weight = 1.f;           // this tick's share
  std::span<const PreviousTexture> textures; // to bind for the previous cell (a swapped texture)
};
// After vertices(), on a replay with crossfade=1: true when that draw is an additive
// flipbook that stepped a cell or swapped its texture since the previous tick. It is then
// drawn twice: with the bytes vertices() returned, its colour scaled by `weight`, and with
// `previous` and the previous tick's textures, scaled by 1 - weight. Valid until the next
// vertices().
bool crossfade(Crossfade& out) noexcept;
// After a draw is pushed (its textures resolved): on the first decode, notes which textures
// the draw vertices() last recorded samples.
void note_draw_textures() noexcept;
// Whether crossfade=1: additive draws then get shaders that can scale their colour.
bool crossfade_enabled() noexcept;

// A vertex attribute array's bytes for the GPU: on the first decode, keeps a copy of a
// texture coordinate array; on a replay, returns the array blended from the previous tick's
// copy when the game rewrote it (a scroll, taken the short way round a wrap), as floats
// (the game's fixed point moves a whole step a tick: a blend between rounds to one end),
// setting the array's replayType and replayStride and `size` to the bytes to push, in a
// buffer valid until the next call; or the array's own bytes.
const void* array_bytes(GXAttr attr, GXVtxFmt fmt, AttrArray& array, u32& size) noexcept;

// The stream's view, task and item commands (GX_AURORA_REPLAY_VIEW, GX_AURORA_REPLAY_TASK,
// GX_AURORA_REPLAY_ITEM), as the first decode and each replay meet them: the camera, the task
// and the scene item the draws after them are under. Nothing outside a kept tick or a replay.
void on_view(const float* view) noexcept;
void on_task(u64 task) noexcept;
void on_item(u32 item, const float* matrix) noexcept;
void on_part(u64 part, u32 order) noexcept;
void on_facing(u8 facing, const float* pivot) noexcept;
// A pose of an item (GX_AURORA_REPLAY_POSE, aurora_replay_pose). While posing() the draws met are not
// made: pose_draw keeps where the first decode's would have been.
void on_pose(u8 what) noexcept;
void on_pose_with(u32 item) noexcept;
bool posing() noexcept;
void pose_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept;
// The parts named while a display list is recorded (aurora_replay_part), kept beside it until
// the tick ends: list_begin forgets what a buffer's last list had, and list_call sends a list's
// bytes with the parts in their places. False when it has none (or it is called while another
// is recorded): nothing was sent.
void list_begin(const void* list) noexcept;
bool list_call(const void* list, u32 size) noexcept;
void on_name(u64 name, u32 part) noexcept;

// Around build_uniform: records the draw's matrices (first decode) or swaps in the
// blended ones (replay). after_uniform puts the state's matrices back.
void before_uniform(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept;
void after_uniform() noexcept;
// The same, for a look at the matrices a build would see (for off_screen) without building:
// the replay's counts are left as they were.
void before_uniform_probe(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept;
void after_uniform_probe() noexcept;

// For the tests: the pairs a tick's position draws get, each this tick's draw's index in the
// previous tick or -1, under a camera that stands still. Not while a tick is kept.
namespace testing {
struct Draw {
  float at[3];
  float radius;
  u64 model;             // draws of one model are alike in all but place
  bool additive = false; // ... and drawn over the picture, sorted by depth
  u64 name = 0;          // what it is a piece of (aurora_replay_name)
  u32 part = 0;          // which piece
  std::array<std::array<float, 3>, 4> corners{}; // of a quad that is not a square facing us; `at` is their mean
  u32 item = 0;          // the scene item it is a draw of (aurora_replay_item), the same in both ticks
  float nearPlane = 0.f; // how far before the eye it is cut
  bool flat = false;     // laid over the picture, in no view, with colours of its own
  u32 with = 0;          // the item that carries its item (aurora_replay_pose_with)
  u32 carried = 0;       // ... when neither has a pose
  bool slides = false;   // AURORA_REPLAY_PART_SLIDES
  u32 was = 0;           // the item it was, when not `item`; with AURORA_REPLAY_ITEM_GROWS the one it grows from
  bool sheer = false;    // seen through, by its alpha, and writes no depth
  bool solid = false;    // writes depth
};
// What the camera cut test goes by: the pairs that moved, and those of them that went too far.
struct Moved {
  u32 near = 0;
  u32 far = 0;
  std::vector<float> then; // the previous tick's places, 12 floats a draw; those made for new pieces of a row last
};
// `held`: where each draw's positions are held past the lens, 0 nowhere, 1 at this tick's place, 2 at the last one's.
// `puffs`: lenspuff.
std::vector<s32> pair_draws(std::span<const Draw> previous, std::span<const Draw> current, bool names = true,
                            Moved* moved = nullptr, std::vector<int>* held = nullptr, float back = 0.f,
                            std::vector<std::array<float, 3>>* then = nullptr, float puffs = 0.f);
// Where each draw is blended from while the camera draws back so far: itself, when it has no partner. `partner`: the last
// draw's item has a matrix set that was paired with one several things shared; the pair it is left with.
std::vector<std::array<float, 3>> stood(std::span<const Draw> previous, std::span<const Draw> current, float back,
                                        s32* partner = nullptr);
// Whether a draw's pose has its own turn of this tick, held, and the pictures go straight from the pose to the tick:
// its vertices in the last tick (none without a pair), in the pose and in this tick.
bool turn_held(std::span<const float> then, std::span<const float> half, std::span<const float> now);
// The same as pair_draws for the matrix sets things are drawn with, paired apart from the draws: alike in all but these.
struct Set {
  float at[3];
  u64 textures;
  u64 name = 0;
  u32 part = 0;
  bool shared = false; // something else drew with it too
  u32 item = 0;        // the scene item it is drawn with (aurora_replay_item), the same in both ticks
  bool direct = false; // its positions are in the stream
};
// `back`: how far the camera drew back since the previous tick.
std::vector<s32> pair_sets(std::span<const Set> previous, std::span<const Set> current, bool names = true,
                           bool byPlace = false, float back = 0.f);
// The same for draws given by their vertices in order, all alike but in place.
using Row = std::vector<std::array<float, 3>>;
std::vector<s32> pair_rows(std::span<const Row> previous, std::span<const Row> current, bool sheets = true);
// Whether a view's camera cut that turned and went so far this tick and the last; `apart`: the scene opens half way.
bool camera_cuts(float turn, float turnBefore, float gone, float goneBefore, bool apart = false);
// How much more of the picture shows a solid thing from inside on the way between two ticks when the camera goes through it:
// strips of four corners, each the same one in both, clockwise as seen from outside.
float inside(std::span<const Draw> previous, std::span<const Draw> current);
// Whether any of the draws, each the same in both ticks, stood still in the world while the camera went `cameraX` to the right.
bool stood_still(std::span<const Draw> previous, std::span<const Draw> current, float cameraX);
// Where three pieces of a posed item that went so far stand half way (posefill): one that was there in the last tick,
// one with a pose alone, which has it 3 higher, and one with neither.
std::vector<std::array<float, 3>> filled(float went);
// How far the body that went furthest in the world went, in its own size.
float body_went(std::span<const Draw> previous, std::span<const Draw> current, float cameraX);
// Whether one went so far, for its size and in units, that it was put elsewhere: with this share of the picture new,
// the camera jumping or not, and the tick before a new shot or not.
bool body_jumped(std::span<const Draw> previous, std::span<const Draw> current, float cameraX, float share = 0.3f,
                 bool cameraJumps = true, bool afterNewShot = false);
// Whether a tick that draws the items `now` (one draw each), after one that drew `before`, is another shot.
bool new_shot_cuts(std::span<const u32> before, std::span<const u32> now, float turn, float gone);
// A tick's draws, and the record a replay blends each uniform it builds by (built or rebuilt), in order.
struct Uniform {
  float state;          // draws in one state share a uniform
  u16 vtxCount;
  bool built = false;   // the tick built one here
  bool rebuilt = false; // the replay does too (a blended array's own pipeline)
};
std::vector<s32> uniform_records(std::span<const Uniform> draws, bool standing = true);
// A tick's draws and the record each is drawn with, every record paired with the last tick's only one, which several
// items drew with: each record's partner once the draws are paired. `lensMoved`: the projection is another.
struct SharedDraw {
  u32 record;
  bool paired = false;
  u32 item = 0;          // the record's, 0 several
  bool positions = true; // in the stream
  int lens = 0;          // the record's, with `lensMoved`
  float at = 0.f;        // where the record stands; the last tick's stood at 0
};
// What a record is blended from: where it stood and through which lens (the last tick's 0, its own 2 and up).
struct SharedFrom {
  float at;
  float lens;
};
std::vector<s32> shared_partners(std::span<const SharedDraw> draws, bool lensMoved = true,
                                 std::vector<SharedFrom>* from = nullptr);
} // namespace testing

} // namespace aurora::gx::replay
