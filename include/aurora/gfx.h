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

// The frame being recorded, or the next one to begin, is drawn whole (skies-eternal fork change):
// at its end it waits for the pipelines its draws asked for, at most 10 seconds, before any of its
// passes is encoded. A draw whose pipeline is still compiling is otherwise left out, which shows
// when a game changes its whole scene from one frame to the next and little is cached.
void aurora_whole_frame();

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
  // Items (aurora_replay_item_pairs), the last closed tick: position draws made in one, and of
  // those the ones paired by it, and the ones it paired that were then too far apart; matrix
  // sets of one item, and of those the ones paired by it. All 0 when the tick's items were ignored.
  uint32_t drawsInItem;
  uint32_t drawsByItem;
  uint32_t drawsItemFar;
  uint32_t recordsInItem;
  uint32_t recordsByItem;
  // Draws and matrix sets of the last closed tick with a pose half way (aurora_replay_pose), and
  // those a replay took through it, all replays so far.
  uint32_t posedDraws;
  uint32_t drawsPosed;
  // Uniform builds a replay turned toward another camera (aurora_replay_facing), all replays so far.
  uint32_t drawsFaced;
  // Uniform builds whose light, ambient or fog a replay changed (aurora_replay_relight), and draws
  // whose vertex colours it did (aurora_replay_recolor_task), all replays so far.
  uint32_t drawsRelit;
  uint32_t drawsRecolored;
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
// Items: for a caller that keeps a scene of its own and knows which thing each draw is of, so
// the pairs do not have to be guessed from the draws (skies-eternal's docs/design/scene.md).
//
// aurora_replay_item, while a tick is kept: the item whose draws follow (its number in the
// tick, 1 and up; 0 none), until the next call. `matrix` is what the item is drawn through
// (model to view, 3x4 row major), so that its draws can be told apart by their places in it
// whatever the item did since the tick before; NULL when it is not known, or was given with
// the item's number before.
void aurora_replay_item(uint32_t item, const float* matrix);
// aurora_replay_part, while a tick is kept: the part of that item whose draws follow (a model
// of its tree, say), until the next call or the next item. `part` is an id that stays the
// part's own from tick to tick (its address; 0 none), and a draw of a part pairs only with a
// draw of the same part: parts leave an item and come back as the camera sees them. `order` is
// the draws' place in the item in the order the caller made them, for those that reach the
// stream in another order (display lists called in another order than recorded). While a
// display list is being recorded the call is kept beside it, since the buffer is the game's and
// sized for the console, and takes effect at that place when the list is called in the tick.
void aurora_replay_part(uint64_t part, uint32_t order);
// aurora_replay_pose, while a tick is kept: an item posed at the moment half way between the last
// tick and this one, for a caller that can pose its things at any moment (an animation has a
// pose between two of its frames; the two ticks' places of a vertex only have a line between
// them, which a swung arm is nowhere near). Call it with AURORA_REPLAY_POSE_BEGIN, then
// aurora_replay_item, draw the item as it is half way but through the matrix it has in this
// tick, and end it with AURORA_REPLAY_POSE_END; then draw the item as the tick has it, under the
// same number. The draws of the pose are not made. A replay takes each of the item's draws from
// the previous tick through the same draw of the pose to this tick; a draw with no counterpart
// in the pose blends as it would without. A display list the pose records is to be called at
// once, between AURORA_REPLAY_POSE_LIST and AURORA_REPLAY_POSE_LIST_END (what it leaves of the
// state is then put back), and not again with the tick's own lists. False when no tick is kept: draw no pose.
typedef enum AuroraReplayPose {
  AURORA_REPLAY_POSE_END = 0,
  AURORA_REPLAY_POSE_BEGIN = 1,
  AURORA_REPLAY_POSE_LIST = 2,
  AURORA_REPLAY_POSE_LIST_END = 3,
  AURORA_REPLAY_POSE_WITH = 4, // aurora_replay_pose_with
} AuroraReplayPose;
bool aurora_replay_pose(AuroraReplayPose what);
// aurora_replay_pose_with, after AURORA_REPLAY_POSE_BEGIN: the thing being posed is carried by
// another item of this tick (a sword in a hand), which stood posed under its own matrix of this
// tick when it gave the place this pose is drawn at. The pose is then half way where that item
// is, not where the thing's own two matrices would put it.
// Outside a pose, after aurora_replay_item: that item is carried by the other in this tick and was in the last, and
// neither has a pose. When the carrier turns round and is held in the tick's shape, so is what it carries.
void aurora_replay_pose_with(uint32_t item);
// aurora_replay_facing, while a tick is kept: the draws that follow were turned toward the
// camera when they were made (a flame's flat picture, a spark), until the next call. A replay
// under another camera (aurora_replay_set_camera) then turns them toward that one, about
// `pivot`: a point in the space of the view they are drawn under (NULL with
// AURORA_REPLAY_FACING_NONE). Under the tick's own camera they are drawn as the tick has them.
// While a display list is being recorded the call is kept beside it, as aurora_replay_part's is, and counts when the list is called; what the list gave last holds
// after it, as the matrices it loaded do.
typedef enum AuroraReplayFacing {
  AURORA_REPLAY_FACING_NONE = 0,
  AURORA_REPLAY_FACING_CAMERA = 1,  // square to the camera's direction, its up as near the world's as it can be
  AURORA_REPLAY_FACING_UPRIGHT = 2, // turned about the world's up axis (y) alone
  AURORA_REPLAY_FACING_EYE = 3,     // square to the line to the camera's eye, its up as FACING_CAMERA's
} AuroraReplayFacing;
void aurora_replay_facing(AuroraReplayFacing facing, const float* pivot);
// Before aurora_end_frame_hidden: which item of the previous tick each of this tick's is.
// previous[i] is for item i + 1: the previous tick's number for it, or 0 when it is new. A
// draw of an item then pairs only with a draw of the item's own previous one, in the order
// drawn, and a new item's draws are drawn as the tick has them. Draws in screen space pair as
// without items. `tick` is the caller's number for the tick: items count only when the tick
// kept before was given its pairs too, under the number before this one; otherwise every draw
// pairs as if it had none.
void aurora_replay_item_pairs(uint32_t tick, const uint32_t* previous, uint32_t count);
// Added to previous[i]: item i + 1 is new, a piece come in at the front of a row (the newest quad of a
// blade's trail), and `previous` is the previous tick's front piece, one quad, which another item of this
// tick continues. The new piece grows out of that one's front edge, where it would otherwise stand
// whole ahead of what the row comes from.
#define AURORA_REPLAY_ITEM_GROWS 0x80000000u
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
// Added to the part: the thing is a row of quads that new ones join at the front, each with a number below the
// rest, while the oldest go. Its pieces pair by their numbers although they are not the ones it had, and the
// new ones grow as AURORA_REPLAY_ITEM_GROWS says. Parts without it in the same thing keep to their numbers.
#define AURORA_REPLAY_PART_SLIDES 0x40000000u
// For the kept tick's replays (cleared when the next tick begins): leave out a task's draws,
// or draw them moved by `world` (3x4 row major, applied in world space before the camera;
// null stops). Only draws under a view can move.
void aurora_replay_hide_task(uint64_t task, bool hidden);
void aurora_replay_move_task(uint64_t task, const float* world);
// ... and draw a task's draws as the tick has them, whatever the blend (a HUD that runs at another
// rate than the scene); 0 for the draws made in no task.
void aurora_replay_still_task(uint64_t task);
// For the kept tick's replays (cleared when the next tick begins): the task's draws are one
// body's, which stood at `previous` in the tick kept before (null: not known, or it jumped)
// and stands at `current` in this one, and is to be shown at `shown` (model to world, 3x4 row
// major; null for the last two stops). What the body does in its own space (a propeller, a
// flapping sail) goes on by `motion` (as aurora_replay_draw_at's: 0 is as it was in the tick
// before, 1 as it is in this one, below 0 the replay's own); where it is comes from `shown`
// alone. So a body can be shown ahead of the tick while its limbs run between two ticks that
// happened, with no guess at a pose to come. Needs
// the camera taken out of the paired draws (the tunable camera=1). Only draws under a view
// are placed, and the lights stay in the world. Goes before aurora_replay_move_task for the same task.
void aurora_replay_pose_task(uint64_t task, const float* previous, const float* current, const float* shown,
                             float motion);
// For the replays from now on: draw the draws under the kept tick's last view as if the
// camera were `view` (world to view, 3x4 row major; null: the replay's own camera). The tick's
// own view leaves every draw exactly as it is. Lights move with the camera; the projection
// does not change.
void aurora_replay_set_camera(const float* view);
// For ticks kept some game time apart, whose replays are always given their camera
// (aurora_replay_set_camera): from the next tick kept on, blend what is drawn where it stands in
// the world, with the camera's move between the two ticks taken out (as the tunable camera=1
// does), and never take that move, however far, for a cut. Things that did jump are still drawn
// as the tick has them, and nothing is blended from what another task (aurora_replay_task) drew.
// False goes back to the tunables.
void aurora_replay_camera_apart(bool apart);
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
// Inside a mark's callback (aurora_replay_mark), for a pass that draws by the camera: `view`, the
// turn of the tick's last view (3x3 row major, world to view), becomes that of the picture's
// camera, and `projection`, the tick's perspective (4x4 row major), takes the lens in force
// (aurora_replay_set_lens). Both are left alone where the picture has the tick's; either may be
// NULL. False outside a replay.
bool aurora_replay_picture(float* view, float* projection);
// ... and for a pass that keeps its own view of the tick: `move` (3x4 row major) takes a point in
// the space of the tick's last view to the space of the picture's camera (aurora_replay_set_camera).
// False, with `move` left alone, outside a replay and where the picture has the tick's camera.
bool aurora_replay_picture_move(float* move);
// For the kept tick's replays: the scene's light and fog changed to what they would be at another
// time of day. A draw's fog of the colour fogWas takes fog; hardware light 0, where it has the
// colour lightWas, takes light, and shines from `toward` (a unit vector in the world, to the
// light), kept as far off as the tick has it. A draw lit from elsewhere than towardWas is of an
// object that turned the light with itself, and its new light takes the same turn. Every ambient colour of a perspective draw is
// multiplied by `ambient`. Colours are 0 to 1. NULL draws the tick as it was lit. What a task
// writes into its vertices goes by aurora_replay_recolor_task.
typedef struct {
  float fogWas[3];
  float fog[3];
  float lightWas[3];
  float light[3];
  float towardWas[3]; // where the tick's light shines from, in the world; 0 for not known
  float toward[3];
  float ambient[3];
} AuroraReplayRelight;
void aurora_replay_relight(const AuroraReplayRelight* relight);
// ... the vertex colours of one task's draws that have their positions in the stream: each
// channel (r, g, b, a) times scale plus offset, held to 0 to 1. A colour carried in texture
// coordinates, as a Ninja model's can be (blue and green, then red and alpha), counts too. NULL leaves them as they were.
// Forgotten when the next tick opens, as aurora_replay_hide_task's are.
typedef struct {
  float scale[4];
  float offset[4];
} AuroraReplayRecolor;
void aurora_replay_recolor_task(uint64_t task, const AuroraReplayRecolor* recolor);
// Draws the task made in the last closed tick.
uint32_t aurora_replay_task_draws(uint64_t task);
// Small flat draws (at most 8 vertices) the task made in the last closed tick that stood square
// to the camera, or to the line to its eye, with no aurora_replay_facing: the likely ones to be
// missing it. A wall seen head on counts too. Counted only with the tunable facecheck=1.
uint32_t aurora_replay_task_unmarked(uint64_t task);
void aurora_replay_end_tick();
// aurora_replay_end_tick for a tick that is to stay on screen while the game goes on with other
// work: until the next aurora_replay_begin_tick (the frames between keep no stream of their own)
// aurora_replay_draw_under draws it, blended as aurora_replay_draw_at does, into the frame the
// game is drawing, over what is there and under what comes after. The game's own state is as it
// was afterwards. False when the tick cannot be drawn; part of it may then be in the frame.
void aurora_replay_rest_tick();
bool aurora_replay_draw_under(float motion, float looks);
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
// unblended), crossfade (1 cross-fades additive flipbooks; off by default), items (0 ignores
// the caller's items), debug.
bool aurora_replay_set_tunable(const char* name, float value);
const AuroraReplayStats* aurora_replay_stats();

#ifdef __cplusplus
}
#endif

#endif
