// Frame replay for high frame rates. See replay.hpp and aurora_replay_* in
// include/aurora/gfx.h; the design is skies-eternal's docs/design/high-frame-rate.md.
#include "replay.hpp"

#include "../gfx/recording.hpp"

#include "command_processor.hpp"
#include "dolphin/gx/GXAurora.h"
#include "dolphin/gx/GXCommandList.h"
#include "fifo.hpp"
#include "gx.hpp"
#include "texture.hpp"

#include <aurora/aurora.h>
#include <aurora/gfx.h>
#include <dolphin/gx/GXManage.h>

#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace aurora::gx::replay {
namespace {
constexpr Module Log{"aurora::gx::replay"};

// What a draw is, as opposed to where it is: the same model has the same key from one
// tick to the next.
struct Key {
  const void* posArray = nullptr; // indexed position data, null for direct positions
  u32 posDesc = 0;
  u32 fmt = 0;
  u32 prim = 0;
  u32 vtxCount = 0;
  u32 currentPnMtx = 0;

  bool operator==(const Key& rhs) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const Key& key) {
    return H::combine(std::move(h), key.posArray, key.posDesc, key.fmt, key.prim, key.vtxCount, key.currentPnMtx);
  }
};

constexpr float IdentityMatrix[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

struct Matrices {
  std::array<Mat3x4<float>, MaxPnMtx> pos;
  std::array<Mat3x4<float>, MaxPnMtx> nrm;
  Mat4x4<float> proj;
  GXProjectionType projType;
};

// The colour state a draw's uniforms carry, with the texture matrices: what a fade, a
// colour animation or a scrolling texture changes from tick to tick.
struct Look {
  std::array<Vec4<float>, MaxTevRegs> colorRegs;
  std::array<Vec4<float>, GX_MAX_KCOLOR> kcolors;
  std::array<Vec4<float>, MaxColorChannels> mat;
  std::array<Vec4<float>, MaxColorChannels> amb;
  Vec4<float> fogColor;
  float fogA = 0.f;
  float fogB = 0.f;
  float fogC = 0.f;
  GXFogType fogType = GX_FOG_NONE;
  std::array<Mat3x4<float>, MaxTexMtx> texMtxs;
  std::array<Mat3x4<float>, MaxPTTexMtx> ptTexMtxs;
};

// A record's item when draws of more than one item (or of an item and of none) share it.
constexpr u32 SharedItem = ~0u;

// One uniform build of the first decode.
struct Record {
  Key key;
  Matrices m;
  Look look;
  s32 match = -1; // index of the previous tick's record it blends from
  s32 view = -1;  // the view it was drawn under (index in sViews), -1 none
  u32 item = 0;   // the item it was drawn in (aurora_replay_item), 0 none, SharedItem several
  u64 part = 0;   // the part of the item (aurora_replay_part), 0 none or several
  bool world = false; // set when the tick closes (camera=1): blended in world space
  s32 pose = -1;      // the half-way pose of the draw it was first used for (index in sPoseDraws), -1 none
  // The textures its TEV stages sample: records under one key pair with the same textures
  // first (match()).
  u64 textures = 0;
  // The name of the thing it was drawn for (aurora_replay_name), 0 none, or when another thing drew with it too
  // (sSharedNames), and which piece of the thing drew with it first.
  u64 name = 0;
  u32 namePart = 0;
  // debug=1: what else the draw read, to find what changes between ticks that is not
  // blended (indexed texture coordinates, indexed colours).
  u64 uvData = 0;
  u64 clrData = 0;
  u64 state = 0; // state_hash of its state alone, whatever draw it was built for
};

// A draw with its positions in the stream (CPU-transformed geometry), as the first decode
// saw it.
struct DrawKey {
  u32 fmt = 0;
  u32 prim = 0;
  u32 vtxCount = 0;
  u32 vtxSize = 0;
  u64 uvHash = 0; // the texture coordinates' bytes (or their indices): same model, same strip

  bool operator==(const DrawKey& rhs) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const DrawKey& key) {
    return H::combine(std::move(h), key.fmt, key.prim, key.vtxCount, key.vtxSize, key.uvHash);
  }
};

constexpr u32 PartShift = 12; // of DrawRecord::namePart: a list draws fewer than 4,096 pieces

enum LensHold : u8 {
  LensClear, // nowhere: blended
  LensNow,   // where this tick has them
  LensThen,  // ... or the previous one
};

struct DrawRecord {
  DrawKey key;
  u32 posOffset = 0; // within a vertex
  u8 posType = 0;    // GXCompType
  u8 posFrac = 0;
  u8 posCount = 0;   // 2 or 3
  u32 first = 0;     // first position in sPositions (or sPrevPositions), 3 floats a vertex
  float centroid[3] = {};
  float radius = 0.f;
  s32 match = -1;
  s32 view = -1;      // the view it was drawn under (index in sViews), -1 none
  u32 item = 0;       // the item it was drawn in (aurora_replay_item), 0 none
  u64 task = 0;       // the task that drew it (aurora_replay_task), 0 none
  u32 order = 0;      // its place among the item's parts, as the caller made them
  u32 place = 0;      // its place among all of the tick's draws (sPrimIndex): tells its uniform's record (sBuilds)
  u64 part = 0;       // the part of the item (aurora_replay_part), 0 none
  bool identity = false; // drawn with the identity (positions already in view space)
  bool inWorld = false; // set when the tick closes (camera=1): its positions are in sWorldPositions
  bool world = false; // ... and it blends with its match there
  s32 pose = -1;      // the same draw half way between the ticks (index in sPoseDraws), -1 none
  u64 name = 0;       // the name of what it is a piece of (aurora_replay_name), 0 none
  u32 namePart = 0;   // which of that thing's draws it is
  bool madeUp = false; // the last tick never drew it: stood_still or made_up_quad did, and it says nothing of it

  bool slides = false; // ... which is a row that new pieces join at the front (AURORA_REPLAY_PART_SLIDES)
  u64 posHash = 0;   // its positions' values: a draw that did not move has the same
  u32 raw = 0;       // first byte of its vertices in sRaw (or sPrevRaw)
  u8 clrCount = 0;   // colours in the stream (GX_DIRECT), 0 to 2
  u8 clrType[2] = {};
  u32 clrOffset[2] = {};
  // Set when the tick closes, for a paired draw that turned as a rigid body from its match:
  // the turn's axis (unit), angle (radians), a point on the axis and the slide along it.
  bool rigid = false;
  float axis[3] = {};
  float angle = 0.f;
  float pivot[3] = {};
  float slide = 0.f;
  // Texture coordinates in the stream (GX_DIRECT), the first four.
  u8 uvCount = 0;
  u8 uvType[4] = {};
  u8 uvFrac[4] = {};
  u8 uvComps[4] = {}; // 1 or 2
  u32 uvOffset[4] = {};
  u64 texHash = 0;       // the textures its TEV stages sample
  u64 clrHash = 0;       // its vertex colours' values
  const void* tex0 = nullptr; // the first of them (debug logging)
  u8 stages = 0;
  u32 texFirst = 0; // an additive draw's textures in sDrawTextures (or sPrevDrawTextures)
  u8 texCount = 0;
  bool additive = false; // added onto what is drawn (blend destination factor one)
  bool solid = false;    // writes depth
  bool sheer = false;    // seen through: laid over what is drawn by its alpha, and writes no depth
  u8 cull = GX_CULL_NONE; // the faces it leaves out (GXCullMode)
  float nearPlane = 0.f; // how far before the eye its projection cuts, 0 when it has no such plane (orthographic)
  float slope[2] = {};   // half the width and height of what that projection shows, one unit before the eye
  u8 lens = LensClear;   // set when the tick closes: where its positions are held (lens_hold)
  // Set when the tick closes, for a paired draw: how its texture coordinates changed.
  u8 uvMode = 0;
};

// How a paired draw's texture coordinates in the stream changed between ticks.
enum UvMode : u8 {
  UvSame,    // not at all (or the draw has none)
  UvMoved,   // by a little (a scroll, a wrap taken the short way): blended
  UvStepped, // all by the same offset, at least half the draw's extent: a flipbook's next cell
  UvSwapped, // it samples another texture: a flipbook of textures
  UvJumped,  // by more than texjump, or laid out differently: shown as it is
};

struct Tunables {
  // A match whose main matrix turns a basis vector by more than this many degrees is
  // drawn unblended.
  float maxTurn = 45.f;
  // ... or whose translation jumps by more than this fraction of its distance from the
  // camera, plus jumpAbs.
  float jumpRel = 0.5f;
  float jumpAbs = 0.f;
  // A tick where at least cutMin draws matched and more than cutFraction of them were
  // turned away is a camera cut: nothing in it is blended. Through the opening and the
  // s35 sail and battles, cuts turned away 35 to 98% (two at 47 and 48%), and the fastest
  // battle-start sweep 26%: a missed cut shows the old scene smeared into the new one, a
  // false one only shows a tick at 30.
  float cutMin = 8.f;
  float cutFraction = 0.3f;
  // ... and so is one where more than this share of what is drawn under a view is of items that drew nothing in the last
  // tick (new_share) and the camera turns more than cutNewTurn degrees or goes more than cutNewMove units. A new shot's
  // items have no last place to be turned away from, so cutFraction misses it, and they were seen from a camera half way
  // between the two shots (session 37, ticks 26736, 26961 and 43093; an arena back from black with a tiny enemy,
  // moves0123, 12336). The camera's last step says nothing: a cut may follow a cut, or a flash. Over 222,898 ticks of
  // five sessions that are no cut, 4 are taken for one, each a picture held for a tick. 0: off.
  float cutNew = 0.5f;
  float cutNewTurn = 2.f;
  float cutNewMove = 20.f;
  // Less than half will do when nothing that goes on stood still in the world: in a camera's own move the place it is in does.
  // From a black scene back to the room, only the four characters went on, three of them put in another place, and half way
  // they stood sunk in the floor (moves0145, tick 7532: 0.337 new). 0: off.
  float cutNewPlace = 0.f;
  // ... or when a body went further in the world than this many times its size (body_steps). 0 off.
  float cutNewJump = 0.8f;
  float cutNewJumpShare = 0.15f; // ... with a new share over this when the camera stands still (put_elsewhere)
  float cutNewJumpAfter = 0.5f;  // ... this many times in the tick after a new shot, when not 0
  float cutNewJumpFar = 20.f; // ... and further than this many units: a small one's own size is soon gone
  // ... and so is one between which the camera goes through a solid thing, when more of the picture by this share shows
  // the thing from inside on the way than in either (goes_inside): the inside of a guard's helmet filled a picture (the
  // opening, tick 22016: 0.255). Of eight such pictures in six sessions (242,000 ticks) it finds seven, the least at 0.099,
  // and holds eleven that were good. 0: off.
  float cutInside = 0.09f;
  float cutLog = 0.f; // 1: a line a tick with that share, the camera's step and whether the tick is a cut
  // ... and so is one where a view's camera turns by more than cutTurn degrees and more than
  // cutTurnRatio times its turn in the tick before: a pan, however fast, gathers speed over
  // ticks (Nasrad's swing behind Vyse, session 30, 5 to 16 degrees a tick in steps of under
  // 1.6 times; the battle camera's sweeps alike), and a cut comes from standing (session 35's
  // live battle, ticks 13028 and 13030: 135 and 42 degrees after none, close enough that too
  // few draws were turned away). 0 leaves cuts to the draws turned away. A turn of more than
  // cutTurnMax degrees in a tick is a cut however it came: the battle start's spin round Vyse
  // (session 31, ticks 1240-1249) gathers from 1 to 32 degrees a tick, and halfway through
  // 32 the deck's slabs paired with others and lay tilted across the view.
  float cutTurn = 20.f;
  float cutTurnRatio = 3.f;
  float cutTurnMax = 30.f;
  // ... and so is a turn of more than cutTurnSwing in which more than cutOpen of the screen opens half way between
  // pieces of the scene (opening): at 25 to 30 degrees a tick so much comes into view at once that the floor of
  // Veltarn's arena opened on the sky. Not every such turn: the battles' quarter turns go as fast, for up to six
  // ticks, and most stay whole; as cuts they would run at the game's own rate. 0 leaves it to cutTurnMax.
  float cutTurnSwing = 25.f;
  float cutOpen = 0.025f;
  // ... and so is one where a view's camera goes further than cutMove units and more than cutMoveRatio times as far
  // as in the tick before, turned or not: the sewer's next stretch is put 2,858 units off with the camera (session 35,
  // tick 23859), and half way the wall stood open. 0 leaves moves to the draws turned away.
  float cutMove = 1000.f;
  float cutMoveRatio = 3.f;
  // A draw in view space under a view the previous tick had too, paired by the nearest after
  // the passes that follow runs and anchors, must have moved no further than worldJump of its
  // distance from the camera, or worldJumpRadius of its size, whichever allows more, as drawn
  // or with the camera's move taken out. jumpRel allows half the distance so that a turning
  // camera's sweep still pairs; with the move known, a shop sign's panel just come into view
  // took one of another sign's 105 units away (Nasrad, session 30, tick 5020: 145 with the
  // move out, the panel 5 across) and stood half way between in the picture before. 0 leaves
  // it to jumpRel.
  float worldJump = 0.15f;
  // A window of world draws in the order whose centres turned more than this many degrees in a
  // tick, as one body, turned round: drawn as the tick has them (match_draws). 0 never.
  float snapTurn = 100.f;
  // A turned window's snap takes in the draws elsewhere in the order that lie where it lies
  // and turned with it (match_draws). 0 leaves it to the window.
  float snapJoin = 1.f;
  // A draw that stood still in the world turns by the camera's move, not its own fit
  // (camera_screw). 0 leaves it its own fit.
  float cameraScrew = 1.f;
  float worldJumpRadius = 8.f;
  // A draw looks at most this many unpaired candidates for the nearest.
  float nearestMax = 2048.f;
  // 0 turns blending off (replays draw the tick as it is).
  float blend = 1.f;
  // Non-zero logs each tick's matching.
  float debug = 0.f;
  // 0 leaves positions in the stream (CPU-transformed draws) unblended.
  float vertices = 1.f;
  // 0 blends matrices element by element (a turning thing shrinks halfway); otherwise the
  // 3x3 part is blended as a rotation and a stretch.
  float rotation = 1.f;
  // A paired position draw whose positions fit a rigid turn from its match, leaving a residual
  // of at most this fraction of its spread, turns along the arc; 0 never does.
  float rigid = 0.1f;
  // ... when it turned at least this many degrees (below, a straight blend is as good).
  float rigidMin = 3.f;
  // 0 leaves colours, fog and texture matrices unblended.
  float colors = 1.f;
  // A colour channel that changes by more than this (1 is full intensity) between paired draws
  // is a switch, not a fade, and is not blended.
  float colorMax = 0.25f;
  // A texture matrix whose translation moves by more than this (in texture widths, after
  // taking a wrap the short way) jumped (a flipbook) and is not blended.
  float texJump = 0.25f;
  // 0 leaves texture coordinates in the stream unblended.
  float uvs = 1.f;
  // 0 looks up a uniform that only a replay builds by its own draw; otherwise it is the one that stood (standing_record).
  float standing = 1.f;
  // 1 draws an additive flipbook draw twice, the previous tick's cell faded out and this one's
  // faded in; 0 shows the cell as it is.
  float crossfade = 0.f;
  // 1 takes the camera out of paired draws: draws under a view are blended in world space and
  // the camera on its own (its position straight, its turn along the arc), so a turning camera
  // sweeps the scene round rather than across. Needs the game to mark its views
  // (aurora_replay_view). 0 blends everything in view space, as the game drew it.
  float camera = 0.f;
  // 1 puts every draw under a view through the picture's camera even when that camera is the
  // view itself (a check that the placement is exact to rounding); 0 leaves those draws alone.
  float forceView = 0.f;
  // Counts the small flat draws that stand square to the camera with no facing given
  // (aurora_replay_task_unmarked).
  float faceCheck = 0.f;
  // 1 weighs a pair of records, or of draws left after the runs, under the same view by the
  // nearer of where the previous one stood on screen and where it would stand now had it stood
  // still in the world while the camera moved (this view after the inverse of the last one):
  // a camera that turns or flies further in a tick than alike things stand apart (a plaza's
  // benches, the boot intro's cloud field) made the nearest on screen a neighbour, and the
  // pictures between ticks drew each half way to it. Needs the game to mark its views. 0 weighs
  // them on screen only.
  float pairCamera = 1.f;
  // 1 pairs records and the draws left after the runs in draw order, each taking the nearest
  // left, instead of the nearest pairs first. With paircamera=0 and resync=0, the pairing as it
  // was before 2026-12-07: for comparing.
  float pairOrder = 0.f;
  // 0 ends a run of paired draws where the draws stop agreeing; otherwise a long run picks up
  // again past draws inserted or gone (match_draws).
  float resync = 1.f;
  // 0 leaves draws that stood still in the world while the camera moved to the runs (match_draws);
  // otherwise they pair first, each with the previous tick's draw of its key whose every vertex,
  // after the camera's move, lies within stillWorldTol of (its size plus a tenth of its distance)
  // of its own.
  float stillWorld = 1.f;
  float stillWorldTol = 0.01f;
  // 0 lets screen-space draws (no view: the HUD, menus, text) pair like any other; otherwise
  // one pairs only with a draw of the same texture coordinates and textures (a glyph with the
  // same glyph) that moved at most screenJump (in the 640x480 screen's units).
  float screenPairs = 1.f;
  float screenJump = 32.f;
  // 0 keeps the pairs as found; otherwise two pairs of alike draws whose textures crossed (each
  // paired with the other's texture) swap partners when that costs no distance (match_draws).
  float texSwap = 1.f;
  // 0 leaves draws the game named (aurora_replay_name) to the pair the other passes find;
  // otherwise such a draw pairs with the previous tick's of its name, or with none (match_draws).
  float byName = 1.f;
  // 0 leaves the matrix sets of what the game named to the pair the other passes find (match_named_records).
  float setsByName = 1.f;
  // 0 lets matrix sets pair with those of their textures however far off; otherwise a group of them that would go
  // much further so than each to the nearest goes to the nearest (settle_by_place).
  float setsByPlace = 1.f;
  // ... in groups of at most this many in a tick (nearest_of_many past 256 by 256).
  float placeMost = 2048.f;
  // ... and in one past 256 by 256, a set paired by place further off than this much of its distance from the camera
  // is drawn unblended; 0 blends it.
  float placeFar = 0.1f;
  // 1 logs, each tick, how many draws of named things were paired with another thing's (the replay suite's
  // check: tools/regress of skies-eternal). It counts with byName 0 as well.
  float crossed = 0.f;
  // 0 pairs draws whatever their material; otherwise only draws with the same number of TEV
  // stages and the same blending (additive or not) pair (match_draws).
  float sameMaterial = 1.f;
  // 0 lets a run of paired draws go on through any draws whose keys agree; otherwise a pair that
  // moved further than runMotion of its size from the run's last pair's motion (the camera's move
  // taken out), where a skip of one or two draws in either tick moves with the run, skips
  // (match_draws).
  float runMotion = 0.5f;
  // 0 judges whether a pair is near enough as drawn only; otherwise also with the camera's move
  // taken out (match_draws). The cut test judges as drawn either way.
  float farCamera = 1.f;
  // 0 leaves the rows of a surface drawn a row at a time to pair one by one; otherwise they pair
  // together, in order, or not at all (match_draws).
  float sheets = 1.f;
  // 0 lets each strip that turned as a rigid body turn along its own arc; otherwise strips that
  // share a vertex in both ticks and would part it half way blend straight (settle_seams).
  float seams = 1.f;
  // 0 blends a sheet of light that goes past the lens between the ticks; otherwise it is held where one of them has it
  // (lens_hold).
  float lens = 1.f;
  // 1 holds a see-through sheet that faces the camera (a cloud's puff) where the tick has it when it goes past the lens
  // between the ticks; 2 only when half way it covers much more of the picture than in either; 0 blends it (puff_hold).
  float lensPuff = 1.f;
  // 0 blends light laid over the picture whatever is laid over it with it; otherwise not while one begins or ends on
  // the same place (match_draws).
  float overlays = 1.f;
  // 0 blends the depth of flat (orthographic) draws; otherwise they keep the tick's (blended_vertices).
  float layers = 1.f;
  // 0 counts a run's length from the pair it grows from; otherwise from the pairs in a row
  // before it, whichever pass took them, so a run of still scenery picks up again past draws new
  // in view (match_draws).
  float runFromStill = 1.f;
  // 0 ignores the caller's items (aurora_replay_item): every draw pairs as if it had none.
  float items = 1.f;
  // 0 judges each of an item's draws by its own move; otherwise an item of which only some went too far
  // is blended whole when at least this share of them went less far, and not at all otherwise (settle_split_items).
  float itemWhole = 0.1f;
  // An item that hangs on another (aurora_replay_pose_with) is blended whole with fewer near enough too, or none, when
  // what carries it is blended and none of its draws went further than this many times the limit; 0 judges it by
  // itself (settle_split_items). The limit grows with the distance, so something put far aside may go only twice it.
  float itemCarried = 1.5f;
  // 0 judges how far an item's matrix sets went as drawn; otherwise also with the camera's move taken out, as its draws
  // are (match).
  float itemCamera = 1.f;
  // The share of an item's paired draws, those with a pose half way left out, that have to turn round (snapturn) for
  // the whole item to be held where it stands in the tick (held_whole). 0 holds the draws that turned and no others.
  float snapItem = 0.1f;
  // 0 leaves such an item standing for the whole tick; otherwise it goes as far as its draws went on average, in the
  // shape the tick has it in.
  float snapMove = 1.f;
  // A draw of an item that found no partner, and lies vertex for vertex on one that did, takes that one's. A
  // character that begins to fade is drawn twice, first for the depth and then for the colour, where the tick
  // before drew him once: the half of his draws left over stood where the tick has them beside the half that was
  // blended, two see-through Vyses side by side (zone 2, tick 31384). One draw beside each at most, and never light
  // laid on light (additive): a sheet more of that is a sheet more of brightness, not the same thing drawn again.
  // 0 leaves them.
  float itemTwins = 1.f;
  // 1 draws an item that is new this tick from the half-way camera, as if it had stood still in the world
  // (carry_new_items); 0 draws it where the tick has it, as any draw without a partner.
  float newCamera = 1.f;
  // 1 takes the draws of a posed item that found no partner half way with the rest of it (go_along); 0 leaves them
  // where the tick has them, but for those whose pose is the tick's own shape.
  float poseFill = 1.f;
  // An item is not new when it draws what one that is gone drew, where that was: so many times the larger of the two
  // aside with the camera's move taken out, and neither over twice the other's size (carry_new_items). 0 counts such a
  // draw wherever it was.
  float newPlace = 1.f;
  // A new item is left where the tick has it when what it comes at flies along with the camera: moved, as the camera
  // sees it, by less than this much of what it moved in the world (carry_new_items). 0 has it stand in the world there
  // too.
  float newAboard = 0.5f;
  // An item whose draws line up one for one with those it had, every one the same shape and none smaller, may have
  // grown up to this many times in the tick (item_grew); 0 turns away a draw that more than doubled, like any other.
  float itemGrow = 4.f;
  // 0 leaves out the poses the caller drew (aurora_replay_pose): those items blend like any other.
  float poses = 1.f;
};

bool sEnabled = false;
bool sCapturing = false;
bool sRecording = false;
bool sReplaying = false;
bool sFailed = false;
bool sReady = false; // a closed tick waits to be replayed
bool sResting = false; // aurora_replay_rest_tick: a closed tick can be drawn under later frames
bool sSkip = false;  // the kept tick drew outside the stream (aurora_replay_skip_tick)
bool sCut = false;
bool sNewShot = false; // the last closed tick was a cut by itself, not held for what followed one (put_elsewhere)
// What the replay has changed of the state a uniform is built from (and kept, for
// after_uniform to put back), by part.
enum : u32 {
  SwapMatrices = 1u << 0, // pnMtx: pos and nrm
  SwapProj = 1u << 1,
  SwapColors = 1u << 2, // colorRegs, kcolors, the channels' mat and amb
  SwapFog = 1u << 3,    // the fog's colour, a, b and c
  SwapTex = 1u << 4,    // texMtxs, ptTexMtxs
  SwapLights = 1u << 5,
};
u32 sSwapped = 0;
// Where a replay shows the tick (aurora_replay_draw_at): motion (matrices, positions, texture
// coordinates and texture matrices) from the previous tick (0) to this one (1) and on ahead
// of it (above 1, up to 2: extrapolated); looks (colours, fog, vertex colours, a crossfade's
// weight) from 0 to 1. Both 1: the tick as it is.
float sMotion = 1.f;
float sLooks = 1.f;
Tunables sTunables;
AuroraReplayStats sStats{};

std::vector<u8> sCapture;
// The blocks the game freed after the tick's stream read them, in the order freed, with their
// bytes as freed (aurora_replay_set_freed; the copies are the caller's), and during a replay
// the first of them the decode has not passed yet.
std::vector<AuroraReplayFreed> sFreed;
size_t sFreedNext = 0;
// Ranges a replay reads that lie only partly in a freed block, put together (source).
std::deque<std::vector<u8>> sStitched;
// The kept tick's marks (aurora_replay_mark): where in sCapture, the callback, and its
// payload's place in sMarkBytes.
struct Mark {
  size_t offset;
  AuroraReplayMarkCallback callback;
  u32 data;
  u32 size;
};
std::vector<Mark> sMarks;
std::vector<u8> sMarkBytes;
std::vector<Record> sCurrent;
std::vector<Record> sPrevious;
std::vector<u64> sSharedNames; // the names that drew with a record something else drew with too
std::vector<u64> sPrevSharedNames;
std::vector<DrawRecord> sDraws;
std::vector<DrawRecord> sPrevDraws;
std::vector<float> sPositions;
std::vector<float> sPrevPositions;
// Which draws of the tick built a uniform (before_uniform), by their place among all of its draws, and the place of the
// decode's draw. A run of draws in one state has one uniform, the first draw's; a replay builds more, as a draw with a
// blended array has a pipeline of its own (resolve_gx_draw), and those take the run's record (standing_record).
std::vector<u32> sBuilds;
std::vector<u32> sBuildRecords; // the record (index in sCurrent) of each of sBuilds
size_t sBuildCursor = 0; // replay: the first of sBuilds not before the decode's draw
u32 sPrimIndex = 0;      // the draws decoded so far, this one included
s32 sStanding = -1;      // replay: the record the last uniform was blended by
u32 sDrawIndex = 0; // the next direct-position draw of the decode
u32 sStillPaired = 0; // position draws of the last closed tick paired because they did not move
u32 sUvUnpaired = 0;  // draws of the tick being kept with coordinates but indexed positions
std::vector<u8> sRaw;     // the vertices of this tick's position draws, as the stream held them
std::vector<u8> sPrevRaw; // ... and the previous tick's
std::vector<u8> sVertexScratch;
std::vector<float> sCarriedScratch; // a posed body's draw: its previous positions, carried (BodyPose)
// The texture coordinate arrays (indexed) the tick's first decode read, by address: their
// bytes, and the previous tick's.
struct ArrayCopy {
  u32 offset;
  u32 size;
};
constexpr u32 MaxArrayCopy = 256 * 1024;
absl::flat_hash_map<const void*, ArrayCopy> sArrays;
absl::flat_hash_map<const void*, ArrayCopy> sPrevArrays;
std::vector<u8> sArrayBytes;
std::vector<u8> sPrevArrayBytes;
std::vector<u8> sArrayScratch;
// What sArrays and sPrevArrays hold for an address, as array_bytes last found it: each draw
// with an indexed texture coordinate array looks both up, and on the Valuan ship's deck that
// was 2% of the game thread, nearly always for an address the draw before it had. Entries are
// good until the tables are cleared (sArrayGeneration moves by 2) or swapped (by 1); array_bytes
// is the only place that adds to sArrays, and it updates the entry as it adds. At a swap this
// tick's table becomes the previous tick's and this tick's starts empty, so an entry from the
// tick before carries over: what it knew of cur is now prev, and cur is known absent (an add
// since the swap would have gone through this entry). Each such tick's first lookups were
// still 2.6% of the game thread on the Valuan ship's deck on an Odin 2 Portal.
struct ArrayMemo {
  const void* data = nullptr;
  u32 generation = 0;
  u8 known = 0; // 1: cur looked up, 2: prev looked up
  u8 same = 0;  // cur's bytes against prev's: 0 not compared yet, 1 differ, 2 the same
  bool hasCur = false;
  bool hasPrev = false;
  ArrayCopy cur{};
  ArrayCopy prev{};
};
std::array<ArrayMemo, 256> sArrayMemo{};
u32 sArrayGeneration = 2;

ArrayMemo& array_memo(const void* data) noexcept {
  const u64 mixed = static_cast<u64>(reinterpret_cast<uintptr_t>(data)) * 0x9E3779B97F4A7C15ull;
  auto& m = sArrayMemo[mixed >> 56];
  if (m.data == data && m.generation == sArrayGeneration) {
    return m;
  }
  if (m.data == data && m.generation + 1 == sArrayGeneration) {
    const bool knewCur = (m.known & 1) != 0;
    m.generation = sArrayGeneration;
    m.known = knewCur ? 3 : 1;
    m.same = 0;
    m.prev = m.cur;
    m.hasPrev = knewCur && m.hasCur;
    m.hasCur = false;
    m.cur = {};
    return m;
  }
  m = ArrayMemo{.data = data, .generation = sArrayGeneration};
  return m;
}

void memo_cur(ArrayMemo& m) noexcept {
  if ((m.known & 1) == 0) {
    const auto it = sArrays.find(m.data);
    m.hasCur = it != sArrays.end();
    if (m.hasCur) {
      m.cur = it->second;
    }
    m.known |= 1;
  }
}

void memo_prev(ArrayMemo& m) noexcept {
  if ((m.known & 2) == 0) {
    const auto it = sPrevArrays.find(m.data);
    m.hasPrev = it != sPrevArrays.end();
    if (m.hasPrev) {
      m.prev = it->second;
    }
    m.known |= 2;
  }
}
std::vector<u8> sCrossScratch; // a cross-faded draw's vertices with the previous tick's cell
bool sCrossPending = false;
std::vector<PreviousTexture> sDrawTextures;     // the additive draws' textures, this tick
std::vector<PreviousTexture> sPrevDrawTextures; // ... and the previous tick's
const DrawRecord* sCrossPrev = nullptr;          // the cross-faded draw's match
bool sTexturesPending = false; // the last draw recorded waits for its textures (note_draw_textures)    // vertices() made sCrossScratch for the draw it returned
float sCrossWeight = 1.f;
// The first decode's records by the hash of their key and matrices: a replay recomputes
// the hash from the same state and finds its record without relying on build order.
absl::flat_hash_map<u64, u32> sCurrentByHash;
// Game memory the tick's first decode read, as [begin, end) ranges: noted while
// recording, sorted and merged when the tick closes.
std::vector<std::pair<uintptr_t, uintptr_t>> sReads;
// The ranges noted lately, by a hash of the range: a draw notes its arrays each time, the same
// few again and again, and a repeat found here is not listed twice. One it misses is: merging
// makes one of the two. (A hash set of every range was 2.7% of the recording thread on an
// Odin 2 Portal in the opening's busiest stretch.)
constexpr size_t ReadSeenSize = 512;
std::array<std::pair<uintptr_t, uintptr_t>, ReadSeenSize> sReadSeen{};
void forget_reads_seen() noexcept { sReadSeen.fill({0, 0}); }
std::unique_ptr<GXState> sStart;
std::unique_ptr<GXState> sEnd;
Matrices sSaved;
Look sSavedLook;
std::array<Light, GX::MaxLights> sSavedLights;

// Views and tasks (aurora_replay_view, aurora_replay_task, ...). A view is the game's camera,
// world to view, as the 3x4 row-major matrix the game multiplies its models by; a draw made
// under a perspective projection after a view mark is under that view (orthographic ones, the
// HUD and the menus, never are). A task is any non-zero id the game's side gives the code
// whose draws follow.
using Affine = Mat3x4<float>;
std::vector<Affine> sViews;     // this tick's views, distinct, in the order first marked
std::vector<Affine> sPrevViews; // ... and the previous tick's
std::vector<float> sPrevTurns;  // each view's camera turn (degrees) in the previous tick
std::vector<float> sPrevMoves;  // ... and how far it went
// How far each screen-space draw moved from its partner (x, y; NaN where it had none), this
// tick's and the previous tick's, indexed as the draws are.
std::vector<std::array<float, 2>> sScreenMoves;
std::vector<std::array<float, 2>> sPrevScreenMoves;
s32 sView = -1;                 // the view the decode is under (index in sViews), -1 none
u64 sTask = 0;                  // the task whose draws the decode is in, 0 none
u32 sItem = 0;                  // the item whose draws the decode is in, 0 none (aurora_replay_item)
u64 sPart = 0;                  // ... the part of it, 0 none (aurora_replay_part)
u32 sPartOrder = 0;             // ... and that part's place in the item
// How the draws being decoded were turned toward the camera (aurora_replay_facing), and the point
// they turn about in their view's space.
struct Facing {
  u8 how = AURORA_REPLAY_FACING_NONE;
  std::array<float, 3> pivot{};
  bool operator==(const Facing&) const = default;
};
Facing sFacing;
std::vector<std::optional<Affine>> sItemMatrices;     // each item's matrix, by its number (none given: none)
std::vector<std::optional<Affine>> sPrevItemMatrices; // ... and in the previous kept tick
std::vector<u32> sItemPairs;    // aurora_replay_item_pairs for the tick being kept (or last closed)
std::vector<u32> sItemGrows;    // ... and what a new one grows from (AURORA_REPLAY_ITEM_GROWS), 0 none; empty when none does
std::optional<u32> sItemTick;     // ... and the caller's number for that tick, when it was called for it
std::optional<u32> sPrevItemTick; // ... and for the tick kept before
bool sItemsOn = false;            // this match pairs by items: both ticks have them, one after the other
u64 sName = 0;                  // the name of what the decode is drawing (aurora_replay_name), 0 none
u32 sNamePart = 0;              // the next of its draws
bool sNameSlides = false;       // ... and its pieces are a row that new ones join (AURORA_REPLAY_PART_SLIDES)
bool sNameAnyDepth = false;     // the name holds for draws that write depth too (AURORA_REPLAY_PART_ANY_DEPTH)
absl::flat_hash_map<u64, u32> sTaskDraws; // draws each task made in the tick kept (or last closed)
absl::flat_hash_map<u64, u32> sTaskUnmarked; // ... and those that face the camera unmarked (facecheck=1)
absl::flat_hash_set<u64> sHidden;         // tasks whose draws this tick's replays leave out
absl::flat_hash_set<u64> sStill;          // tasks whose draws this tick's replays do not blend
absl::flat_hash_map<u64, Affine> sMoves;  // tasks whose draws this tick's replays move (world space)
absl::flat_hash_map<u64, AuroraReplayRecolor> sRecolors; // ... and whose vertex colours they change
std::optional<AuroraReplayRelight> sRelight;             // aurora_replay_relight
// Tasks whose draws are one body's, drawn where the caller says (aurora_replay_pose_task):
// where the body stood in the two ticks and where it is to be shown (model to world). Its
// draws blend with the body's own move taken out: `carry` takes the previous tick's draws to
// where the body stands in this one, so what is left between the two is what the body does in
// its own space (a propeller, a flapping sail), and `move` then takes the draw, blended or as
// the tick has it, to where the body is shown. (Blended with the move in and then taken back by
// a blend of the body's own two places, a draw that turned rigidMin or more went along its arc
// and came back along the chord: the ship drifted within each tick of a climb and stepped back
// 7 pixels at the next, session 35, ticks 10850 and 10851, and turning blades left their hubs.)
struct BodyFit { // a draw's turn with the body's move taken out (DrawRecord's fields)
  bool rigid = false;
  float axis[3] = {};
  float angle = 0.f;
  float pivot[3] = {};
  float slide = 0.f;
};
struct BodyPose {
  std::optional<Affine> previous;
  Affine current;
  Affine shown;
  float motion = -1.f;  // how far its draws' own motion goes, below 0 as far as the picture's
  Affine carry;         // as seen from the anchor, like the draws
  Affine move;          // ... and so is this
  bool placed = false;  // the move could be worked out
  bool carried = false; // and the carry: the body's draws can blend
  absl::flat_hash_map<u32, BodyFit> fits; // by draw, worked out when first needed
};
absl::flat_hash_map<u64, BodyPose> sPoses;
// The pose the current task's draws are placed by, or null.
BodyPose* task_pose(u64 task) noexcept {
  if (task == 0 || sPoses.empty()) {
    return nullptr;
  }
  const auto found = sPoses.find(task);
  return found != sPoses.end() && found->second.placed ? &found->second : nullptr;
}
// Whether the draw about to be made is shown as the tick has it (aurora_replay_still_task).
bool still() noexcept { return !sStill.empty() && sStill.contains(sTask); }
// How far a draw's motion goes in the picture being made: a posed body's its own way.
float motion_of(const BodyPose* body) noexcept { return body != nullptr && body->motion >= 0.f ? body->motion : sMotion; }
bool sCameraSet = false;                  // aurora_replay_set_camera

// Poses (aurora_replay_pose): items the caller drew twice, first posed half way between the last
// tick and this one. The draws of that pose are never made: the first decode keeps where each
// put its vertices or which matrices it would have used, and a replay takes the same draw of the
// item through it.
struct PoseDraw {
  u32 fmt = 0;
  u32 prim = 0;
  u32 vtxCount = 0;
  u32 vtxSize = 0;
  u32 pose = 0;           // whose it is (index in sItemPoses)
  bool placed = false;    // its positions are in view space (drawn with the identity): sPosePositions has them
  u32 first = 0;          // ... from here, 3 floats a vertex
  u32 matrices = 0;       // otherwise the matrices it would have used (index in sPoseMatrices)
  bool onward = false; // the pictures go straight on from it, without the last tick's vertices (goes_onward)
};
struct PoseMatrices {
  std::array<Affine, MaxPnMtx> pos;
  std::array<Affine, MaxPnMtx> nrm;
};
// One pose: an item, drawn half way in its own space but where the item stands in this tick.
struct ItemPose {
  u32 item = 0;
  u32 with = 0; // the item that carries it (aurora_replay_pose_with), 0 none
  s32 view = -1;
  bool valid = false; // the item was in the previous tick, and where it stood in both is known
  // From where the item stands in this tick to where it is half way: in the view's space, and
  // as seen from the anchor in world space (none when that is not known).
  Affine viewed;
  std::optional<Affine> world;
};
// A draw of an item by its place in it: the part, that part's place, and which of its draws.
struct PlaceInItem {
  u32 item;
  u32 order;
  u64 part;
  bool operator==(const PlaceInItem& rhs) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const PlaceInItem& p) {
    return H::combine(std::move(h), p.item, p.order, p.part);
  }
};
bool sPosing = false;                   // the decode is in a pose's draws
std::unique_ptr<GXState> sPoseKept;     // the state before a list the pose calls (aurora_replay_pose_list)
std::vector<ItemPose> sItemPoses;
std::vector<PoseDraw> sPoseDraws;
std::vector<float> sPosePositions;
std::vector<PoseMatrices> sPoseMatrices;
absl::flat_hash_map<PlaceInItem, std::vector<u32>> sPosesByPlace; // a pose's draws
absl::flat_hash_map<PlaceInItem, u32> sPosesTaken;                // how many of them the tick's own draws have had
absl::flat_hash_set<u32> sPosedItems;
absl::flat_hash_map<u32, u32> sCarriedBy; // by item, the one that carries it, neither of them posed
s32 sDrawPose = -1;                     // the pose of the draw being recorded
Affine sCamera;
float sZoom = 1.f;      // aurora_replay_set_lens: the projection's scale for draws under the last view
float sReach = 0.f;     // aurora_replay_set_lens: how far the far plane and perspective fog move out
bool sHide2d = false;   // aurora_replay_hide_2d: orthographic draws in no task are left out
// Per view of the tick, for the picture being made: the camera it is drawn under, the view's
// inverse, and the change from the one to the other (camera x inverse).
struct Placement {
  Affine camera;
  Affine inverse;
  Affine delta;
  bool invertible = false;
  bool moved = false; // the camera is not the view: draws under it are placed
  bool last = false;  // the view is the tick's last (aurora_replay_set_camera and _set_lens act on it)
};
std::vector<Placement> sPlacements;
bool sPlacing = false;     // the picture places some draws (a camera, a move, a hidden task, a lens)
bool sLens = false;        // the picture changes the projection of draws under the last view
bool sInWorld = false;     // the two ticks' draws and records are known in the world (camera=1)
bool sCameraBlend = false; // ... and the picture is between them, its camera blended on its own
// camera=1: each position draw's positions in world space, in step with sPositions (copies
// for draws under no view), and the previous tick's; each record's matrices in world space.
std::vector<float> sWorldPositions;
std::vector<float> sPrevWorldPositions;
struct WorldMatrices {
  bool valid = false;
  std::array<Affine, MaxPnMtx> pos;
  std::array<Affine, MaxPnMtx> nrm;
};
// Each tick's anchor (where the camera of its last view stands, in world space) and its views
// as seen from there (x -> view(x + anchor)), with their inverses (prepare_views).
std::array<double, 3> sAnchor{};
std::array<double, 3> sPrevAnchor{};
bool sHasAnchor = false;
bool sPrevHasAnchor = false;
std::vector<Affine> sRelViews;
std::vector<Affine> sRelInverses;
std::vector<u8> sRelInvertible;
std::vector<WorldMatrices> sWorldRecords;     // by this tick's record
std::vector<WorldMatrices> sPrevWorldRecords; // by the previous tick's
bool sWrittenView = false;               // the last view command written in the kept tick ...
std::array<float, 12> sWrittenViewMatrix{}; // ... and its matrix
u64 sWrittenTask = 0;                    // the last task command written in the kept tick
u32 sWrittenItem = 0;                    // ... and the last item command
u64 sWrittenPart = 0;                    // ... and the last part command
u32 sWrittenPartOrder = 0;
Facing sWrittenFacing;                   // ... and the last facing command
// The parts named and the facings given inside each display list recorded in the kept tick, by
// the list's buffer.
struct ListPart {
  u32 at; // bytes of the list before it
  u32 order;
  u64 part;
  bool turns = false; // a facing, not a part
  Facing facing{};
};
absl::flat_hash_map<const void*, std::vector<ListPart>> sListParts;
const void* sRecordedList = nullptr;     // the list being recorded
u64 sWrittenName = 0;                    // ... and the last name command
u32 sTickDrawsInTask = 0;    // draws of the tick being kept made inside a task
u32 sTickDrawsUnderView = 0; // ... and under a view

// Hashes `size` bytes into `h`, eight bytes a step, each word mixed in full (a multiply and a
// shift, so a change in any bit reaches every bit of the result), then the bytes left over
// one at a time (FNV-1a). The hashes only key maps within a run; none is kept. state_hash
// hashes about 2 KB of GX state for every draw, as the tick is recorded and again in each
// replay; byte-at-a-time FNV-1a made it 35% of the FIFO thread's time on Alfonso's bridge at
// --fps 60 on an Odin 2 Portal, and a tick waited about 7 ms for that thread. Eight bytes a
// step took 3 ms off a tick there, with the same draws matched and blended. From 32 bytes
// on, four words a step go into four lanes mixed apart and folded at the end: each lane's
// multiply waits only for its own, so the four run side by side.
u64 fnv(u64 h, const void* data, size_t size) noexcept {
  const auto* bytes = static_cast<const u8*>(data);
  size_t i = 0;
  if (size >= 32) {
    u64 lane[4] = {h, h ^ 0x9E3779B97F4A7C15ull, h ^ 0xC2B2AE3D27D4EB4Full, h ^ 0x165667B19E3779F9ull};
    for (; i + 32 <= size; i += 32) {
      for (int k = 0; k < 4; ++k) {
        u64 word;
        std::memcpy(&word, bytes + i + 8 * k, sizeof(word));
        word *= 0x9E3779B97F4A7C15ull;
        word ^= word >> 29;
        lane[k] = (lane[k] ^ word) * 0xBF58476D1CE4E5B9ull;
        lane[k] ^= lane[k] >> 32;
      }
    }
    h = lane[0];
    for (int k = 1; k < 4; ++k) {
      h = (h ^ lane[k]) * 0xBF58476D1CE4E5B9ull;
      h ^= h >> 32;
    }
  }
  for (; i + 8 <= size; i += 8) {
    u64 word;
    std::memcpy(&word, bytes + i, sizeof(word));
    word *= 0x9E3779B97F4A7C15ull;
    word ^= word >> 29;
    h = (h ^ word) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
  }
  for (; i < size; ++i) {
    h ^= bytes[i];
    h *= 0x100000001B3ull;
  }
  return h;
}

Key current_key(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept {
  const auto& state = g_gxState;
  const auto posDesc = state.vtxDesc[GX_VA_POS];
  const bool indexed = posDesc == GX_INDEX8 || posDesc == GX_INDEX16;
  return Key{
      .posArray = indexed ? state.arrays[GX_VA_POS].data : nullptr,
      .posDesc = static_cast<u32>(posDesc),
      .fmt = static_cast<u32>(fmt),
      .prim = static_cast<u32>(prim),
      .vtxCount = vtxCount,
      .currentPnMtx = state.currentPnMtx,
  };
}

// Whether `size` bytes at a and b are the same, eight at a time and inline: what memcmp(...) == 0
// says. state_hash and texture_matrices_hash compare 2 KB of state a uniform build this way:
// as some twenty memcmp calls (each through the PLT on Android) they were a third of the
// recording thread's memcmp time on an Odin 2 Portal in the opening's busiest stretch (4% of
// the thread's).
template <size_t size>
bool same_bytes(const void* a, const void* b) noexcept {
  const auto* x = static_cast<const u8*>(a);
  const auto* y = static_cast<const u8*>(b);
  u64 diff = 0;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    u64 p;
    u64 q;
    std::memcpy(&p, x + i, 8);
    std::memcpy(&q, y + i, 8);
    diff |= p ^ q;
  }
  for (; i < size; ++i) {
    diff |= static_cast<u64>(x[i] ^ y[i]);
  }
  return diff == 0;
}

// The texture matrices' hash (1.4 KB of the 2 KB state_hash reads), kept with a copy of them
// while they stay as they were, which they do over most draws: comparing them is several
// times cheaper than hashing them. One for each thread that records.
u64 texture_matrices_hash() noexcept {
  const auto& state = g_gxState;
  struct Kept {
    decltype(GXState::texMtxs) tex;
    decltype(GXState::ptTexMtxs) pt;
    u64 hash = 0;
    bool valid = false;
  };
  thread_local Kept kept;
  if (!kept.valid || !same_bytes<sizeof(kept.tex)>(&kept.tex, &state.texMtxs) ||
      !same_bytes<sizeof(kept.pt)>(&kept.pt, &state.ptTexMtxs)) {
    kept.tex = state.texMtxs;
    kept.pt = state.ptTexMtxs;
    kept.hash = fnv(fnv(0xCBF29CE484222325ull, state.texMtxs.data(), sizeof(state.texMtxs)), state.ptTexMtxs.data(),
                    sizeof(state.ptTexMtxs));
    kept.valid = true;
  }
  return kept.hash;
}

// The state a record is told apart by, as state_hash last hashed it on this thread.
struct HashedState {
  bool valid = false;
  u64 hash = 0;
  std::array<decltype(PnMtx::pos), MaxPnMtx> pos;
  decltype(GXState::proj) proj;
  decltype(GXState::projType) projType;
  decltype(GXState::colorRegs) colorRegs;
  decltype(GXState::kcolors) kcolors;
  std::array<decltype(ColorChannelState::matColor), MaxColorChannels> mat;
  std::array<decltype(ColorChannelState::ambColor), MaxColorChannels> amb;
  decltype(FogState::color) fogColor;
  float fog[3]; // a, b, c
};

// The record's key: the draw's key and the state its uniform is built from. Many builds in a
// row share one state (in the opening some 1,000 builds a picture of about 55 records), and
// hashing it (nearly 900 bytes) was 6% of an in-between picture's time on the Mac: the state
// last hashed on this thread is kept with its hash, compared bit for bit, and hashed again
// only when it differs. The hash is only ever compared with another of this process.
u64 state_hash(const Key& key) noexcept {
  const auto& state = g_gxState;
  thread_local HashedState kept;
  bool same = kept.valid && same_bytes<sizeof(kept.proj)>(&kept.proj, &state.proj) &&
              same_bytes<sizeof(kept.projType)>(&kept.projType, &state.projType) &&
              same_bytes<sizeof(kept.colorRegs)>(kept.colorRegs.data(), state.colorRegs.data()) &&
              same_bytes<sizeof(kept.kcolors)>(kept.kcolors.data(), state.kcolors.data()) &&
              same_bytes<sizeof(kept.fogColor)>(&kept.fogColor, &state.fog.color) &&
              same_bytes<sizeof(kept.fog)>(kept.fog, &state.fog.a);
  for (u32 i = 0; i < MaxPnMtx && same; ++i) {
    same = same_bytes<sizeof(kept.pos[i])>(&kept.pos[i], &state.pnMtx[i].pos);
  }
  for (u32 i = 0; i < MaxColorChannels && same; ++i) {
    same = same_bytes<sizeof(kept.mat[i])>(&kept.mat[i], &state.colorChannelState[i].matColor) &&
           same_bytes<sizeof(kept.amb[i])>(&kept.amb[i], &state.colorChannelState[i].ambColor);
  }
  if (!same) {
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      kept.pos[i] = state.pnMtx[i].pos;
    }
    kept.proj = state.proj;
    kept.projType = state.projType;
    kept.colorRegs = state.colorRegs;
    kept.kcolors = state.kcolors;
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      kept.mat[i] = state.colorChannelState[i].matColor;
      kept.amb[i] = state.colorChannelState[i].ambColor;
    }
    kept.fogColor = state.fog.color;
    std::memcpy(kept.fog, &state.fog.a, sizeof(kept.fog));
    u64 h = 0xCBF29CE484222325ull;
    for (const auto& mtx : kept.pos) {
      h = fnv(h, &mtx, sizeof(mtx));
    }
    h = fnv(h, &kept.proj, sizeof(kept.proj));
    h = fnv(h, &kept.projType, sizeof(kept.projType));
    // The colours too: two builds with the same matrices and other colours are two records.
    h = fnv(h, kept.colorRegs.data(), sizeof(kept.colorRegs));
    h = fnv(h, kept.kcolors.data(), sizeof(kept.kcolors));
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      h = fnv(h, &kept.mat[i], sizeof(kept.mat[i]));
      h = fnv(h, &kept.amb[i], sizeof(kept.amb[i]));
    }
    h = fnv(h, &kept.fogColor, sizeof(kept.fogColor));
    h = fnv(h, kept.fog, sizeof(kept.fog));
    kept.hash = h;
    kept.valid = true;
  }
  u64 h = fnv(kept.hash, &key.posArray, sizeof(key.posArray));
  h = fnv(h, &key.posDesc, sizeof(u32) * 5);
  const u64 tex = texture_matrices_hash();
  return fnv(h, &tex, sizeof(tex));
}

void save_matrices(Matrices& out) noexcept {
  const auto& state = g_gxState;
  for (u32 i = 0; i < MaxPnMtx; ++i) {
    out.pos[i] = state.pnMtx[i].pos;
    out.nrm[i] = state.pnMtx[i].nrm;
  }
  out.proj = state.proj;
  out.projType = state.projType;
}

void load_matrices(const Matrices& in) noexcept {
  auto& state = g_gxState;
  for (u32 i = 0; i < MaxPnMtx; ++i) {
    state.pnMtx[i].pos = in.pos[i];
    state.pnMtx[i].nrm = in.nrm[i];
  }
  state.proj = in.proj;
  state.projType = in.projType;
}

void save_look(Look& out) noexcept {
  const auto& state = g_gxState;
  out.colorRegs = state.colorRegs;
  out.kcolors = state.kcolors;
  for (u32 i = 0; i < MaxColorChannels; ++i) {
    out.mat[i] = state.colorChannelState[i].matColor;
    out.amb[i] = state.colorChannelState[i].ambColor;
  }
  out.fogColor = state.fog.color;
  out.fogA = state.fog.a;
  out.fogB = state.fog.b;
  out.fogC = state.fog.c;
  out.fogType = state.fog.type;
  out.texMtxs = state.texMtxs;
  out.ptTexMtxs = state.ptTexMtxs;
}

void load_look(const Look& in) noexcept {
  auto& state = g_gxState;
  state.colorRegs = in.colorRegs;
  state.kcolors = in.kcolors;
  for (u32 i = 0; i < MaxColorChannels; ++i) {
    state.colorChannelState[i].matColor = in.mat[i];
    state.colorChannelState[i].ambColor = in.amb[i];
  }
  state.fog.color = in.fogColor;
  state.fog.a = in.fogA;
  state.fog.b = in.fogB;
  state.fog.c = in.fogC;
  state.texMtxs = in.texMtxs;
  state.ptTexMtxs = in.ptTexMtxs;
}

float color_distance(const Vec4<float>& a, const Vec4<float>& b) noexcept {
  float d = 0.f;
  for (int i = 0; i < 4; ++i) {
    d += std::abs(a.m[i] - b.m[i]);
  }
  return d;
}

// How far apart two looks' colours are: only to choose between records whose matrices are
// the same (one model's materials).
float look_distance(const Look& a, const Look& b) noexcept {
  float d = 0.f;
  for (u32 i = 0; i < MaxTevRegs; ++i) {
    d += color_distance(a.colorRegs[i], b.colorRegs[i]);
  }
  for (u32 i = 0; i < GX_MAX_KCOLOR; ++i) {
    d += color_distance(a.kcolors[i], b.kcolors[i]);
  }
  for (u32 i = 0; i < MaxColorChannels; ++i) {
    d += color_distance(a.mat[i], b.mat[i]) + color_distance(a.amb[i], b.amb[i]);
  }
  return d;
}

// Whether a colour changes by more than colormax in a channel (a switch, not a fade).
bool fog_switched(const Vec4<float>& a, const Vec4<float>& b) noexcept {
  for (int i = 0; i < 4; ++i) {
    if (std::abs(b.m[i] - a.m[i]) > sTunables.colorMax) {
      return true;
    }
  }
  return false;
}

// A colour blended from a to b, or b when a channel jumps by more than colormax: a switch
// (a flash, a value used as a flag), not a fade.
Vec4<float> blend_color(const Vec4<float>& a, const Vec4<float>& b, float t) noexcept {
  Vec4<float> out = b;
  for (int i = 0; i < 4; ++i) {
    if (std::abs(b.m[i] - a.m[i]) > sTunables.colorMax) {
      return b;
    }
    out.m[i] = a.m[i] + (b.m[i] - a.m[i]) * t;
  }
  return out;
}

// A texture matrix blended from a to b. Its translation is taken the short way round a wrap
// (a scroll from 0.95 to 0.05 moves 0.1, not 0.9), which is what a repeating texture shows;
// a move of more than texjump after that is a flipbook's jump and is not blended.
Mat3x4<float> blend_tex_mtx(const Mat3x4<float>& a, const Mat3x4<float>& b, float t) noexcept {
  if (std::memcmp(&a, &b, sizeof(a)) == 0) {
    return b;
  }
  float fa[12];
  float fb[12];
  std::memcpy(fa, &a, sizeof(fa));
  std::memcpy(fb, &b, sizeof(fb));
  float out[12];
  for (int i = 0; i < 12; ++i) {
    if (i == 3 || i == 7) {
      float delta = fb[i] - fa[i];
      delta -= std::round(delta);
      if (std::abs(delta) > sTunables.texJump) {
        return b;
      }
      out[i] = fb[i] - (1.f - t) * delta;
    } else {
      out[i] = fa[i] + (fb[i] - fa[i]) * t;
    }
  }
  Mat3x4<float> m;
  std::memcpy(static_cast<void*>(&m), out, sizeof(out));
  return m;
}

using M3 = std::array<float, 9>; // row major

float det3(const M3& m) noexcept {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

// The rotation of a polar decomposition (m = R S, R orthogonal, S symmetric), by Higham's
// iteration R <- (R + R^-T) / 2. False when m is (nearly) singular.
bool polar_rotation(const M3& m, M3& r) noexcept {
  r = m;
  for (int iter = 0; iter < 30; ++iter) {
    const float d = det3(r);
    if (!std::isfinite(d) || std::abs(d) < 1e-12f) {
      return false;
    }
    // R^-T = cofactor matrix / det.
    M3 c{
        r[4] * r[8] - r[5] * r[7], r[5] * r[6] - r[3] * r[8], r[3] * r[7] - r[4] * r[6],
        r[2] * r[7] - r[1] * r[8], r[0] * r[8] - r[2] * r[6], r[1] * r[6] - r[0] * r[7],
        r[1] * r[5] - r[2] * r[4], r[2] * r[3] - r[0] * r[5], r[0] * r[4] - r[1] * r[3],
    };
    float change = 0.f;
    for (int i = 0; i < 9; ++i) {
      const float next = 0.5f * (r[i] + c[i] / d);
      change = std::max(change, std::abs(next - r[i]));
      r[i] = next;
    }
    if (change < 1e-6f) {
      break;
    }
  }
  return true;
}

// Quaternion (w, x, y, z) of a proper rotation matrix.
std::array<float, 4> to_quat(const M3& m) noexcept {
  std::array<float, 4> q;
  const float trace = m[0] + m[4] + m[8];
  if (trace > 0.f) {
    const float s = std::sqrt(trace + 1.f) * 2.f;
    q = {0.25f * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s};
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const float s = std::sqrt(1.f + m[0] - m[4] - m[8]) * 2.f;
    q = {(m[7] - m[5]) / s, 0.25f * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s};
  } else if (m[4] > m[8]) {
    const float s = std::sqrt(1.f + m[4] - m[0] - m[8]) * 2.f;
    q = {(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25f * s, (m[5] + m[7]) / s};
  } else {
    const float s = std::sqrt(1.f + m[8] - m[0] - m[4]) * 2.f;
    q = {(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25f * s};
  }
  return q;
}

M3 from_quat(const std::array<float, 4>& q) noexcept {
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  return {
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
      2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
  };
}

std::array<float, 4> slerp(std::array<float, 4> a, const std::array<float, 4>& b, float t) noexcept {
  float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (dot < 0.f) {
    for (auto& v : a) {
      v = -v;
    }
    dot = -dot;
  }
  std::array<float, 4> out;
  if (dot > 0.9995f) {
    float len = 0.f;
    for (int i = 0; i < 4; ++i) {
      out[i] = a[i] + (b[i] - a[i]) * t;
      len += out[i] * out[i];
    }
    len = std::sqrt(len);
    for (auto& v : out) {
      v /= len;
    }
    return out;
  }
  const float theta = std::acos(std::min(dot, 1.f));
  const float sa = std::sin((1.f - t) * theta) / std::sin(theta);
  const float sb = std::sin(t * theta) / std::sin(theta);
  for (int i = 0; i < 4; ++i) {
    out[i] = sa * a[i] + sb * b[i];
  }
  return out;
}

// The rotation by angle about a unit axis (Rodrigues).
M3 axis_angle(const float* u, float angle) noexcept {
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float k = 1.f - c;
  return {
      c + u[0] * u[0] * k,        u[0] * u[1] * k - u[2] * s, u[0] * u[2] * k + u[1] * s,
      u[1] * u[0] * k + u[2] * s, c + u[1] * u[1] * k,        u[1] * u[2] * k - u[0] * s,
      u[2] * u[0] * k - u[1] * s, u[2] * u[1] * k + u[0] * s, c + u[2] * u[2] * k,
  };
}

void apply(const M3& m, const float* v, float* out) noexcept {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

template <typename M>
M lerp(const M& a, const M& b, float t) noexcept {
  static_assert(sizeof(M) % sizeof(float) == 0);
  constexpr size_t N = sizeof(M) / sizeof(float);
  float fa[N];
  float fb[N];
  std::memcpy(fa, &a, sizeof(M));
  std::memcpy(fb, &b, sizeof(M));
  for (size_t i = 0; i < N; ++i) {
    fa[i] += (fb[i] - fa[i]) * t;
  }
  M out;
  std::memcpy(static_cast<void*>(&out), fa, sizeof(M));
  return out;
}

// How a 3x4 matrix blends from a to b, worked out once when the tick closes: the
// translation straight across, the 3x3 part as a rotation (slerp) times a stretch (lerp)
// from their polar decompositions, so a turning thing keeps its size halfway. Element by
// element when either part cannot be decomposed (singular), when one mirrors and the
// other does not, or with rotation=0.
struct Turn {
  u8 kind = 0; // 0 the same, 1 element by element, 2 turn
  std::array<float, 4> qa{};
  std::array<float, 4> qb{};
  M3 sa{};
  M3 sb{};
};

Turn prepare_turn(const Mat3x4<float>& a, const Mat3x4<float>& b) noexcept {
  Turn turn;
  if (std::memcmp(&a, &b, sizeof(a)) == 0) {
    return turn;
  }
  turn.kind = 1;
  if (sTunables.rotation == 0.f) {
    return turn;
  }
  float fa[12];
  float fb[12];
  std::memcpy(fa, &a, sizeof(fa));
  std::memcpy(fb, &b, sizeof(fb));
  const M3 ma{fa[0], fa[1], fa[2], fa[4], fa[5], fa[6], fa[8], fa[9], fa[10]};
  const M3 mb{fb[0], fb[1], fb[2], fb[4], fb[5], fb[6], fb[8], fb[9], fb[10]};
  M3 ra;
  M3 rb;
  if (!polar_rotation(ma, ra) || !polar_rotation(mb, rb)) {
    return turn;
  }
  const bool mirrorA = det3(ra) < 0.f;
  if (mirrorA != (det3(rb) < 0.f)) {
    return turn;
  }
  if (mirrorA) { // m = (-R)(-S), -R a proper rotation
    for (int i = 0; i < 9; ++i) {
      ra[i] = -ra[i];
      rb[i] = -rb[i];
    }
  }
  // S = R^T m for each; the blend is R(t) lerp(Sa, Sb, t), exact at both ends.
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      float sa = 0.f;
      float sb = 0.f;
      for (int k = 0; k < 3; ++k) {
        sa += ra[k * 3 + r] * ma[k * 3 + c];
        sb += rb[k * 3 + r] * mb[k * 3 + c];
      }
      turn.sa[r * 3 + c] = sa;
      turn.sb[r * 3 + c] = sb;
    }
  }
  turn.qa = to_quat(ra);
  turn.qb = to_quat(rb);
  turn.kind = 2;
  return turn;
}

Mat3x4<float> blend_matrix(const Mat3x4<float>& a, const Mat3x4<float>& b, const Turn& turn, float t) noexcept {
  if (turn.kind == 0) {
    return b;
  }
  if (turn.kind == 1) {
    return lerp(a, b, t);
  }
  float fa[12];
  float fb[12];
  std::memcpy(fa, &a, sizeof(fa));
  std::memcpy(fb, &b, sizeof(fb));
  M3 s;
  for (int i = 0; i < 9; ++i) {
    s[i] = turn.sa[i] + (turn.sb[i] - turn.sa[i]) * t;
  }
  const M3 rt = from_quat(slerp(turn.qa, turn.qb, t));
  float out[12];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      float v = 0.f;
      for (int k = 0; k < 3; ++k) {
        v += rt[r * 3 + k] * s[k * 3 + c];
      }
      out[r * 4 + c] = v;
    }
    out[r * 4 + 3] = fa[r * 4 + 3] + (fb[r * 4 + 3] - fa[r * 4 + 3]) * t;
  }
  Mat3x4<float> m;
  std::memcpy(static_cast<void*>(&m), out, sizeof(out));
  return m;
}

// Each record's turns from its match, position matrices then normal matrices, by record.
std::vector<std::array<Turn, 2 * MaxPnMtx>> sTurns;

// A 3x4 matrix as twelve floats, row major: rows x, y, z, each three basis components
// and a translation.
std::array<float, 12> flat(const Mat3x4<float>& m) noexcept {
  std::array<float, 12> f;
  static_assert(sizeof(Mat3x4<float>) == sizeof(float) * 12);
  std::memcpy(f.data(), &m, sizeof(f));
  return f;
}

const Mat3x4<float>& main_matrix(const Record& r) noexcept {
  return r.m.pos[std::min<u32>(r.key.currentPnMtx, MaxPnMtx - 1)];
}

Affine from_flat(const float* f) noexcept {
  Affine m;
  std::memcpy(static_cast<void*>(&m), f, sizeof(float) * 12);
  return m;
}

// a b, both 3x4 affine (a fourth row 0 0 0 1). With linear, a's translation is left out: for
// normal matrices, which a camera turns but does not move.
Affine compose(const Affine& a, const Affine& b, bool linear = false) noexcept {
  const auto fa = flat(a);
  const auto fb = flat(b);
  float out[12];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      float v = c == 3 && !linear ? fa[r * 4 + 3] : 0.f;
      for (int k = 0; k < 3; ++k) {
        v += fa[r * 4 + k] * fb[k * 4 + c];
      }
      out[r * 4 + c] = v;
    }
  }
  return from_flat(out);
}

// The inverse of a 3x4 affine matrix, worked in double; false when it is (nearly) singular.
bool invert(const Affine& m, Affine& out) noexcept {
  const auto f = flat(m);
  const double a = f[0], b = f[1], c = f[2], d = f[4], e = f[5], g = f[6], h = f[8], i = f[9], k = f[10];
  const double det = a * (e * k - g * i) - b * (d * k - g * h) + c * (d * i - e * h);
  if (!std::isfinite(det) || std::abs(det) < 1e-20) {
    return false;
  }
  const double r[9] = {
      (e * k - g * i) / det, (c * i - b * k) / det, (b * g - c * e) / det,
      (g * h - d * k) / det, (a * k - c * h) / det, (c * d - a * g) / det,
      (d * i - e * h) / det, (b * h - a * i) / det, (a * e - b * d) / det,
  };
  float o[12];
  for (int row = 0; row < 3; ++row) {
    double t = 0.0;
    for (int col = 0; col < 3; ++col) {
      o[row * 4 + col] = static_cast<float>(r[row * 3 + col]);
      t -= r[row * 3 + col] * f[col * 4 + 3];
    }
    o[row * 4 + 3] = static_cast<float>(t);
  }
  out = from_flat(o);
  return true;
}

void transform_point(const Affine& m, const float* in, float* out) noexcept {
  const auto f = flat(m);
  for (int r = 0; r < 3; ++r) {
    out[r] = f[r * 4] * in[0] + f[r * 4 + 1] * in[1] + f[r * 4 + 2] * in[2] + f[r * 4 + 3];
  }
}

void transform_direction(const Affine& m, const float* in, float* out) noexcept {
  const auto f = flat(m);
  for (int r = 0; r < 3; ++r) {
    out[r] = f[r * 4] * in[0] + f[r * 4 + 1] * in[1] + f[r * 4 + 2] * in[2];
  }
}

// Where a view looks from, in world space: -L^-1 t, in double. False when singular.
bool view_position(const Affine& v, std::array<double, 3>& out) noexcept {
  const auto f = flat(v);
  const double a = f[0], b = f[1], c = f[2], d = f[4], e = f[5], g = f[6], h = f[8], i = f[9], k = f[10];
  const double det = a * (e * k - g * i) - b * (d * k - g * h) + c * (d * i - e * h);
  if (!std::isfinite(det) || std::abs(det) < 1e-20) {
    return false;
  }
  const double r[9] = {
      (e * k - g * i) / det, (c * i - b * k) / det, (b * g - c * e) / det,
      (g * h - d * k) / det, (a * k - c * h) / det, (c * d - a * g) / det,
      (d * i - e * h) / det, (b * h - a * i) / det, (a * e - b * d) / det,
  };
  for (int row = 0; row < 3; ++row) {
    out[row] = -(r[row * 3] * f[3] + r[row * 3 + 1] * f[7] + r[row * 3 + 2] * f[11]);
  }
  return true;
}

// A view as seen from an anchor: x -> view(x + anchor), its translation worked in double.
Affine shift_view(const Affine& v, const std::array<double, 3>& anchor) noexcept {
  auto f = flat(v);
  for (int r = 0; r < 3; ++r) {
    f[r * 4 + 3] = static_cast<float>(static_cast<double>(f[r * 4 + 3]) + f[r * 4] * anchor[0] +
                                      f[r * 4 + 1] * anchor[1] + f[r * 4 + 2] * anchor[2]);
  }
  return from_flat(f.data());
}

// A move in world space as seen from an anchor: x -> move(x + anchor) - anchor.
Affine relative_move(const Affine& m, const std::array<double, 3>& anchor) noexcept {
  auto f = flat(m);
  for (int r = 0; r < 3; ++r) {
    f[r * 4 + 3] = static_cast<float>(static_cast<double>(f[r * 4 + 3]) + f[r * 4] * anchor[0] +
                                      f[r * 4 + 1] * anchor[1] + f[r * 4 + 2] * anchor[2] - anchor[r]);
  }
  return from_flat(f.data());
}

// The camera between two views: its place (the inverse of a view) blended, the position
// straight across and the turn along the arc, then turned back into a view. t above 1 carries
// it on (a picture ahead of the tick).
Affine blend_camera(const Affine& va, const Affine& vb, float t) noexcept {
  Affine ca;
  Affine cb;
  if (!invert(va, ca) || !invert(vb, cb)) {
    return vb;
  }
  const Turn turn = prepare_turn(ca, cb);
  Affine view;
  return invert(blend_matrix(ca, cb, turn, t), view) ? view : vb;
}

// The view a draw being decoded now is under: the decode's view, when it draws in perspective.
s32 draw_view() noexcept { return sView >= 0 && g_gxState.projType == GX_PERSPECTIVE ? sView : -1; }

// Before the replay changes parts of the state a uniform is built from: keeps each part, once
// a build, for after_uniform to put back. Keeping all of it (3 KB: the texture matrices are
// half) for every build of every picture was the most of what the replay's hooks cost a
// picture in the opening's busiest stretch, where most builds change only the matrices.
void swap_begin(u32 parts) noexcept {
  const u32 fresh = parts & ~sSwapped;
  if (fresh == 0) {
    return;
  }
  const auto& state = g_gxState;
  if (fresh & SwapMatrices) {
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      sSaved.pos[i] = state.pnMtx[i].pos;
      sSaved.nrm[i] = state.pnMtx[i].nrm;
    }
  }
  if (fresh & SwapProj) {
    sSaved.proj = state.proj;
  }
  if (fresh & SwapColors) {
    sSavedLook.colorRegs = state.colorRegs;
    sSavedLook.kcolors = state.kcolors;
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      sSavedLook.mat[i] = state.colorChannelState[i].matColor;
      sSavedLook.amb[i] = state.colorChannelState[i].ambColor;
    }
  }
  if (fresh & SwapFog) {
    sSavedLook.fogColor = state.fog.color;
    sSavedLook.fogA = state.fog.a;
    sSavedLook.fogB = state.fog.b;
    sSavedLook.fogC = state.fog.c;
  }
  if (fresh & SwapTex) {
    sSavedLook.texMtxs = state.texMtxs;
    sSavedLook.ptTexMtxs = state.ptTexMtxs;
  }
  if (fresh & SwapLights) {
    sSavedLights = state.lights;
  }
  sSwapped |= fresh;
}

float distance2(const Record& a, const Record& b) noexcept {
  const auto fa = flat(main_matrix(a));
  const auto fb = flat(main_matrix(b));
  const float dx = fa[3] - fb[3];
  const float dy = fa[7] - fb[7];
  const float dz = fa[11] - fb[11];
  return dx * dx + dy * dy + dz * dz;
}

// Whether a matched pair is the same thing having moved, not a jump.
bool close_enough(const Record& prev, const Record& cur) noexcept {
  if (prev.m.projType != cur.m.projType) {
    return false;
  }
  const auto a = flat(main_matrix(prev));
  const auto b = flat(main_matrix(cur));
  const float minCos = std::cos(sTunables.maxTurn * 3.14159265f / 180.f);
  for (int c = 0; c < 3; ++c) {
    const float ax = a[c], ay = a[4 + c], az = a[8 + c];
    const float bx = b[c], by = b[4 + c], bz = b[8 + c];
    const float la = std::sqrt(ax * ax + ay * ay + az * az);
    const float lb = std::sqrt(bx * bx + by * by + bz * bz);
    if (la < 1e-6f || lb < 1e-6f) {
      continue; // a collapsed axis (scaled to nothing) has no direction to compare
    }
    if ((ax * bx + ay * by + az * bz) / (la * lb) < minCos) {
      return false;
    }
  }
  const float da = std::sqrt(a[3] * a[3] + a[7] * a[7] + a[11] * a[11]);
  const float db = std::sqrt(b[3] * b[3] + b[7] * b[7] + b[11] * b[11]);
  const float jump = std::sqrt(distance2(prev, cur));
  return jump <= sTunables.jumpAbs + sTunables.jumpRel * std::max(da, db);
}

float read_comp(const u8* p, u8 type, u8 frac) noexcept {
  switch (type) {
  case GX_U8:
    return std::ldexp(static_cast<float>(*p), -frac);
  case GX_S8:
    return std::ldexp(static_cast<float>(static_cast<s8>(*p)), -frac);
  case GX_U16:
    return std::ldexp(static_cast<float>(static_cast<u16>(p[0] << 8 | p[1])), -frac);
  case GX_S16:
    return std::ldexp(static_cast<float>(static_cast<s16>(p[0] << 8 | p[1])), -frac);
  case GX_F32: {
    const u32 bits = static_cast<u32>(p[0]) << 24 | static_cast<u32>(p[1]) << 16 | static_cast<u32>(p[2]) << 8 | p[3];
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  default:
    return 0.f;
  }
}

void write_comp(u8* p, u8 type, u8 frac, float value) noexcept {
  const auto fixed = [&](float lo, float hi) {
    return static_cast<long>(std::lround(std::clamp(std::ldexp(value, frac), lo, hi)));
  };
  switch (type) {
  case GX_U8:
    *p = static_cast<u8>(fixed(0.f, 255.f));
    break;
  case GX_S8:
    *p = static_cast<u8>(static_cast<s8>(fixed(-128.f, 127.f)));
    break;
  case GX_U16: {
    const auto v = static_cast<u16>(fixed(0.f, 65535.f));
    p[0] = static_cast<u8>(v >> 8);
    p[1] = static_cast<u8>(v);
    break;
  }
  case GX_S16: {
    const auto v = static_cast<u16>(static_cast<s16>(fixed(-32768.f, 32767.f)));
    p[0] = static_cast<u8>(v >> 8);
    p[1] = static_cast<u8>(v);
    break;
  }
  case GX_F32: {
    u32 bits;
    std::memcpy(&bits, &value, 4);
    p[0] = static_cast<u8>(bits >> 24);
    p[1] = static_cast<u8>(bits >> 16);
    p[2] = static_cast<u8>(bits >> 8);
    p[3] = static_cast<u8>(bits);
    break;
  }
  default:
    break;
  }
}

// Where a format's position sits in a vertex, when the stream holds it, and where its
// texture coordinates start. False when the position is indexed (or absent).
bool position_layout(GXVtxFmt fmt, DrawRecord& r, u32& uvOffset) noexcept {
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  u32 offset = 0;
  bool direct = false;
  uvOffset = UINT32_MAX;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    const auto desc = g_gxState.vtxDesc[i];
    if (desc == GX_NONE) {
      continue;
    }
    if (i >= GX_VA_TEX0 && uvOffset == UINT32_MAX) {
      uvOffset = offset;
    }
    u32 size;
    if (desc == GX_DIRECT) {
      size = comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
    } else {
      size = desc == GX_INDEX8 ? 1 : 2;
      if (i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) {
        size *= 3;
      }
    }
    if ((i == GX_VA_CLR0 || i == GX_VA_CLR1) && desc == GX_DIRECT && r.clrCount < 2) {
      r.clrOffset[r.clrCount] = offset;
      r.clrType[r.clrCount] = static_cast<u8>(attrFmt.type);
      ++r.clrCount;
    }
    if (i >= GX_VA_TEX0 && desc == GX_DIRECT && r.uvCount < 4) {
      r.uvOffset[r.uvCount] = offset;
      r.uvType[r.uvCount] = static_cast<u8>(attrFmt.type);
      r.uvFrac[r.uvCount] = attrFmt.frac;
      r.uvComps[r.uvCount] = static_cast<u8>(comp_cnt_count(attr, attrFmt.cnt));
      ++r.uvCount;
    }
    if (i == GX_VA_POS && desc == GX_DIRECT) {
      direct = true;
      r.posOffset = offset;
      r.posType = static_cast<u8>(attrFmt.type);
      r.posFrac = attrFmt.frac;
      r.posCount = comp_cnt_count(attr, attrFmt.cnt);
    }
    offset += size;
  }
  return direct && (r.posCount == 2 || r.posCount == 3);
}

float draw_distance2(const DrawRecord& a, const DrawRecord& b) noexcept {
  const float dx = a.centroid[0] - b.centroid[0];
  const float dy = a.centroid[1] - b.centroid[1];
  const float dz = a.centroid[2] - b.centroid[2];
  return dx * dx + dy * dy + dz * dz;
}

// Whether a matched pair of draws is the same thing having moved, not a jump: its centre
// moved less than jumprel of its distance from the origin (the camera, for the view-space
// positions the CPU transform makes) plus jumpabs, and its size changed by less than half.
// `grown`: its item grew whole (item_grew), so its size says nothing against the pair.
bool draw_close_enough(const DrawRecord& prev, const DrawRecord& cur, bool grown = false) noexcept {
  const auto length = [](const float* c) { return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]); };
  const float jump = std::sqrt(draw_distance2(prev, cur));
  if (jump > sTunables.jumpAbs + sTunables.jumpRel * std::max(length(prev.centroid), length(cur.centroid))) {
    return false;
  }
  const float big = std::max(prev.radius, cur.radius);
  return grown || big < 1e-6f || std::min(prev.radius, cur.radius) >= 0.5f * big;
}

// A vertex colour in the stream (GXCompType of a colour attribute) as four channels and
// their maxima, and back.
void read_color(const u8* p, u8 type, int c[4], int max[4]) noexcept {
  switch (type) {
  case GX_RGB565: {
    const int v = p[0] << 8 | p[1];
    c[0] = v >> 11, c[1] = (v >> 5) & 63, c[2] = v & 31, c[3] = 1;
    max[0] = 31, max[1] = 63, max[2] = 31, max[3] = 1;
    break;
  }
  case GX_RGB8:
  case GX_RGBX8:
    c[0] = p[0], c[1] = p[1], c[2] = p[2], c[3] = 1;
    max[0] = max[1] = max[2] = 255, max[3] = 1;
    break;
  case GX_RGBA4: {
    const int v = p[0] << 8 | p[1];
    c[0] = v >> 12, c[1] = (v >> 8) & 15, c[2] = (v >> 4) & 15, c[3] = v & 15;
    max[0] = max[1] = max[2] = max[3] = 15;
    break;
  }
  case GX_RGBA6: {
    const int v = p[0] << 16 | p[1] << 8 | p[2];
    c[0] = v >> 18, c[1] = (v >> 12) & 63, c[2] = (v >> 6) & 63, c[3] = v & 63;
    max[0] = max[1] = max[2] = max[3] = 63;
    break;
  }
  default: // GX_RGBA8
    c[0] = p[0], c[1] = p[1], c[2] = p[2], c[3] = p[3];
    max[0] = max[1] = max[2] = max[3] = 255;
    break;
  }
}

void write_color(u8* p, u8 type, const int c[4]) noexcept {
  switch (type) {
  case GX_RGB565: {
    const int v = c[0] << 11 | c[1] << 5 | c[2];
    p[0] = static_cast<u8>(v >> 8), p[1] = static_cast<u8>(v);
    break;
  }
  case GX_RGB8:
  case GX_RGBX8: // the fourth byte is padding: left as the stream has it
    p[0] = static_cast<u8>(c[0]), p[1] = static_cast<u8>(c[1]), p[2] = static_cast<u8>(c[2]);
    break;
  case GX_RGBA4: {
    const int v = c[0] << 12 | c[1] << 8 | c[2] << 4 | c[3];
    p[0] = static_cast<u8>(v >> 8), p[1] = static_cast<u8>(v);
    break;
  }
  case GX_RGBA6: {
    const int v = c[0] << 18 | c[1] << 12 | c[2] << 6 | c[3];
    p[0] = static_cast<u8>(v >> 16), p[1] = static_cast<u8>(v >> 8), p[2] = static_cast<u8>(v);
    break;
  }
  default:
    for (int i = 0; i < 4; ++i) {
      p[i] = static_cast<u8>(c[i]);
    }
    break;
  }
}

// The eigenvector of a symmetric 4x4 matrix with the largest eigenvalue, by Jacobi
// rotations; false when the two largest are too close to tell apart.
bool largest_eigenvector(std::array<std::array<double, 4>, 4> a, std::array<double, 4>& out) noexcept {
  std::array<std::array<double, 4>, 4> v{};
  for (int i = 0; i < 4; ++i) {
    v[i][i] = 1.0;
  }
  for (int sweep = 0; sweep < 32; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        off += a[p][q] * a[p][q];
      }
    }
    if (off < 1e-24) {
      break;
    }
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        if (std::abs(a[p][q]) < 1e-30) {
          continue;
        }
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for (int k = 0; k < 4; ++k) {
          const double akp = a[k][p];
          const double akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 4; ++k) {
          const double apk = a[p][k];
          const double aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 4; ++k) {
          const double vkp = v[k][p];
          const double vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i) {
    if (a[i][i] > a[best][best]) {
      best = i;
    }
  }
  double second = -INFINITY;
  for (int i = 0; i < 4; ++i) {
    if (i != best) {
      second = std::max(second, a[i][i]);
    }
  }
  const double scale = std::max(std::abs(a[best][best]), 1e-30);
  if (a[best][best] - second < 1e-4 * scale) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i][best];
  }
  return true;
}

// Whether the best rotation of centred points a onto centred b surely turns less than
// `angle`, without finding it. With D = sum |a - b|^2: the best rotation R leaves no more than
// the identity does, so sum |Ra - a|^2 <= (sqrt D + sqrt D)^2 = 4D; and a turn by theta about
// axis u moves each point by 2 sin(theta/2) |a across u|, where sum |a across u|^2 is at least
// the trace of a's scatter S less its largest eigenvalue. So sin^2(theta/2) <= D / (tr S -
// lambda_max). Taken at 0.81 of the threshold's sin^2 (nine tenths of its sine), it stays clear
// of rounding; an elongated set of points (tr S - lambda_max near 0) bounds nothing, and is solved.
// The largest eigenvalue of a symmetric 3x3 (s: S00, S11, S22, S01, S02, S12), by the closed form.
double largest_eigenvalue3(const double s[6]) noexcept {
  const double tr = s[0] + s[1] + s[2];
  const double q = tr / 3.0;
  const double p1 = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
  const double p2 = (s[0] - q) * (s[0] - q) + (s[1] - q) * (s[1] - q) + (s[2] - q) * (s[2] - q) + 2.0 * p1;
  double lmax = q;
  if (p2 > 0.0) {
    const double pp = std::sqrt(p2 / 6.0);
    const double b00 = (s[0] - q) / pp, b11 = (s[1] - q) / pp, b22 = (s[2] - q) / pp;
    const double b01 = s[3] / pp, b02 = s[4] / pp, b12 = s[5] / pp;
    const double det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    const double r = std::clamp(det / 2.0, -1.0, 1.0);
    lmax = q + 2.0 * pp * std::cos(std::acos(r) / 3.0);
  }
  return lmax;
}

bool surely_under(double d, const double s[6], double angle) noexcept {
  const double tr = s[0] + s[1] + s[2];
  const double across = tr - largest_eigenvalue3(s);
  if (!(across > 1e-9 * tr)) {
    return false;
  }
  const double sinHalf = std::sin(angle / 2.0);
  return d < 0.81 * sinHalf * sinHalf * across;
}

// The same from Horn's matrix, without the points: N = [[t, n^T], [n, N']] with t the trace
// of the cross covariance M, n its antisymmetric part and N' = M + M^T - t I. The first
// eigenvector (q0, v) has (lambda I - N') v = q0 n with lambda >= t (t is N's first diagonal
// entry). Where A = t I - N' is positive definite, lambda I - N' is too, with the same
// eigenvectors and eigenvalues no smaller, so tan(theta/2) = |v| / q0 = |(lambda I - N')^-1 n|
// <= |A^-1 n|. A body that bends (a skinned strip) moves its points far, which loosens
// surely_under, but bending is symmetric and leaves n alone. Taken at nine tenths of the
// threshold's tangent; an A near singular (a body near a line) bounds nothing. (At half, as
// first, 70% of the solves in the opening's busiest stretch still came out under the threshold:
// swaying foliage and cloth turning 1.5 to 3 degrees a tick.)
bool surely_small_turn(const double m[3][3], double angle) noexcept {
  const double t = m[0][0] + m[1][1] + m[2][2];
  const double n[3] = {m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0]};
  // A = 2t I - (M + M^T)
  const double a00 = 2.0 * t - 2.0 * m[0][0], a11 = 2.0 * t - 2.0 * m[1][1], a22 = 2.0 * t - 2.0 * m[2][2];
  const double a01 = -(m[0][1] + m[1][0]), a02 = -(m[0][2] + m[2][0]), a12 = -(m[1][2] + m[2][1]);
  const double c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
  const double c11 = a00 * a22 - a02 * a02, c12 = a01 * a02 - a00 * a12, c22 = a00 * a11 - a01 * a01;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!(a00 > 0.0 && c22 > 0.0 && det > 1e-9 * a00 * a11 * a22)) {
    return false; // not positive definite, or too near singular to trust
  }
  const double w[3] = {(c00 * n[0] + c01 * n[1] + c02 * n[2]) / det, (c01 * n[0] + c11 * n[1] + c12 * n[2]) / det,
                       (c02 * n[0] + c12 * n[1] + c22 * n[2]) / det};
  return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) < 0.9 * std::tan(angle / 2.0);
}

// Whether a paired draw turned as a rigid body from its match, and if so about what: the
// best rotation of its positions about their centre (Horn's quaternion method), accepted
// when what it leaves unexplained is small against the draw's spread and the turn is big
// enough to matter. The turn and the move together are a screw: a rotation about an axis
// through `pivot`, and a slide along it, which a picture blends by angle.
// `pa` and `pb` are the draw's positions in the previous tick and in this one.
template <typename Fit>
void fit_rigid(Fit& cur, const float* pa, const float* pb, u32 n) noexcept {
  cur.rigid = false;
  if (sTunables.rigid <= 0.f || n < 3) {
    return;
  }
  // Positions the same as its match's, bit for bit, fit the identity exactly (the cross
  // covariance is then symmetric, so the quaternion matrix's first row and column are zero and
  // Jacobi never turns them): angle 0, which rigidMin turns down. Most draws of a still scene
  // under a still camera are such, and the eigenvector was the costliest step of the match.
  if (sTunables.rigidMin > 0.f && std::memcmp(pa, pb, static_cast<size_t>(n) * 3 * sizeof(float)) == 0) {
    return;
  }
  double ca[3] = {};
  double cb[3] = {};
  for (u32 v = 0; v < n; ++v) {
    for (int c = 0; c < 3; ++c) {
      ca[c] += pa[v * 3 + c];
      cb[c] += pb[v * 3 + c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    ca[c] /= n;
    cb[c] /= n;
  }
  double sxy[3][3] = {};
  double spread = 0.0;
  double moved = 0.0;
  double scatter[6] = {};
  for (u32 v = 0; v < n; ++v) {
    double a[3];
    double b[3];
    for (int c = 0; c < 3; ++c) {
      a[c] = pa[v * 3 + c] - ca[c];
      b[c] = pb[v * 3 + c] - cb[c];
      spread += a[c] * a[c];
      moved += (a[c] - b[c]) * (a[c] - b[c]);
    }
    scatter[0] += a[0] * a[0], scatter[1] += a[1] * a[1], scatter[2] += a[2] * a[2];
    scatter[3] += a[0] * a[1], scatter[4] += a[0] * a[2], scatter[5] += a[1] * a[2];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        sxy[i][j] += a[i] * b[j];
      }
    }
  }
  if (spread < 1e-12) {
    return;
  }
  // A turn surely under rigidMin is turned down without the eigenvector (most of a swaying
  // ship's draws: a tenth of a degree a tick).
  const double rigidMin = sTunables.rigidMin * 3.14159265358979 / 180.0;
  const bool under = sTunables.rigidMin > 0.f && (surely_small_turn(sxy, rigidMin) || surely_under(moved, scatter, rigidMin));
  if (under) {
    return;
  }
  const double xx = sxy[0][0], xy = sxy[0][1], xz = sxy[0][2];
  const double yx = sxy[1][0], yy = sxy[1][1], yz = sxy[1][2];
  const double zx = sxy[2][0], zy = sxy[2][1], zz = sxy[2][2];
  const std::array<std::array<double, 4>, 4> nm{{
      {xx + yy + zz, yz - zy, zx - xz, xy - yx},
      {yz - zy, xx - yy - zz, xy + yx, zx + xz},
      {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
      {xy - yx, zx + xz, yz + zy, -xx - yy + zz},
  }};
  std::array<double, 4> q;
  if (!largest_eigenvector(nm, q)) {
    return; // flat or symmetric: the turn is not determined
  }
  if (q[0] < 0) {
    for (auto& value : q) {
      value = -value;
    }
  }
  const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (auto& value : q) {
    value /= len;
  }
  const double half = std::acos(std::min(1.0, q[0]));
  const double angle = 2.0 * half;
  if (angle < sTunables.rigidMin * 3.14159265358979 / 180.0 || angle > 175.0 * 3.14159265358979 / 180.0) {
    return;
  }
  const double sinHalf = std::sin(half);
  const float axis[3] = {static_cast<float>(q[1] / sinHalf), static_cast<float>(q[2] / sinHalf),
                         static_cast<float>(q[3] / sinHalf)};
  const M3 r = from_quat({static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]),
                          static_cast<float>(q[3])});
  double residual = 0.0;
  for (u32 v = 0; v < n; ++v) {
    const float a[3] = {static_cast<float>(pa[v * 3] - ca[0]), static_cast<float>(pa[v * 3 + 1] - ca[1]),
                        static_cast<float>(pa[v * 3 + 2] - ca[2])};
    float ra[3];
    apply(r, a, ra);
    for (int c = 0; c < 3; ++c) {
      const double d = ra[c] - (pb[v * 3 + c] - cb[c]);
      residual += d * d;
    }
  }
  if (residual > static_cast<double>(sTunables.rigid) * sTunables.rigid * spread) {
    return;
  }
  // The move T = cb - R ca splits into a slide along the axis and a part across it, which
  // the rotation about a point p makes: (I - R) p = T_across, p = (T_across + cot(angle/2)
  // axis x T_across) / 2.
  const float fca[3] = {static_cast<float>(ca[0]), static_cast<float>(ca[1]), static_cast<float>(ca[2])};
  float rca[3];
  apply(r, fca, rca);
  float t[3];
  for (int c = 0; c < 3; ++c) {
    t[c] = static_cast<float>(cb[c]) - rca[c];
  }
  const float slide = t[0] * axis[0] + t[1] * axis[1] + t[2] * axis[2];
  float across[3];
  for (int c = 0; c < 3; ++c) {
    across[c] = t[c] - slide * axis[c];
  }
  const float cross[3] = {axis[1] * across[2] - axis[2] * across[1], axis[2] * across[0] - axis[0] * across[2],
                          axis[0] * across[1] - axis[1] * across[0]};
  const float cotHalf = static_cast<float>(std::cos(half) / sinHalf);
  for (int c = 0; c < 3; ++c) {
    cur.pivot[c] = 0.5f * (across[c] + cotHalf * cross[c]);
    cur.axis[c] = axis[c];
  }
  cur.angle = static_cast<float>(angle);
  cur.slide = slide;
  cur.rigid = true;
}

void fit_rigid(DrawRecord& cur, const DrawRecord& prev) noexcept {
  if (sTunables.byName != 0.f && cur.name != 0 && (cur.namePart >> PartShift) != 0) {
    // A strip of a thing drawn in several (a blade's trail) goes straight: when the three at the tip turned
    // 117 degrees along an arc and the rest went straight, the trail tore between them (the sirens route, tick
    // 17889). settle_seams does not see it: these are drawn through a matrix.
    cur.rigid = false;
    return;
  }
  fit_rigid(cur, sPrevPositions.data() + prev.first, sPositions.data() + cur.first, cur.key.vtxCount);
}

// The least distance from the eye to the triangle abc.
float eye_to_triangle(const float* a, const float* b, const float* c) noexcept {
  const auto dot = [](const float* x, const float* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
  const float* const at[3] = {a, b, c};
  float edges[3][3];
  for (int e = 0; e < 3; ++e) {
    for (int k = 0; k < 3; ++k) {
      edges[e][k] = at[(e + 1) % 3][k] - at[e][k];
    }
  }
  const float n[3] = {edges[0][1] * edges[1][2] - edges[0][2] * edges[1][1],
                      edges[0][2] * edges[1][0] - edges[0][0] * edges[1][2],
                      edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0]};
  const float n2 = dot(n, n);
  bool inside = n2 > 0.f;
  float least = INFINITY;
  for (int e = 0; e < 3; ++e) {
    const float* p = at[e];
    const float* d = edges[e];
    // The eye's side of this edge, in the triangle's plane: d x (-p) along n.
    const float side = (d[2] * p[1] - d[1] * p[2]) * n[0] + (d[0] * p[2] - d[2] * p[0]) * n[1] +
                       (d[1] * p[0] - d[0] * p[1]) * n[2];
    inside = inside && side >= 0.f;
    const float d2 = dot(d, d);
    const float s = d2 > 0.f ? std::clamp(-dot(p, d) / d2, 0.f, 1.f) : 0.f;
    const float q[3] = {p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]};
    least = std::min(least, std::sqrt(dot(q, q)));
  }
  return inside ? std::min(least, std::abs(dot(n, a)) / std::sqrt(n2)) : least;
}

// Calls fn with the three vertices of each triangle of a draw, until it returns true; whether it did.
template <typename Fn>
bool any_triangle(u32 prim, u32 n, Fn&& fn) noexcept {
  switch (prim) {
  case GX_TRIANGLES:
    for (u32 v = 0; v + 2 < n; v += 3) {
      if (fn(v, v + 1, v + 2)) {
        return true;
      }
    }
    return false;
  case GX_TRIANGLESTRIP:
    for (u32 v = 0; v + 2 < n; ++v) {
      if (fn(v, v + 1, v + 2)) {
        return true;
      }
    }
    return false;
  case GX_TRIANGLEFAN:
    for (u32 v = 1; v + 1 < n; ++v) {
      if (fn(0, v, v + 1)) {
        return true;
      }
    }
    return false;
  case GX_QUADS:
    for (u32 v = 0; v + 3 < n; v += 4) {
      if (fn(v, v + 1, v + 2) || fn(v, v + 2, v + 3)) {
        return true;
      }
    }
    return false;
  default:
    return false;
  }
}

// How often a draw covers each of a grid of points of the picture, with its vertices at `at`.
constexpr u32 LensColumns = 16;
constexpr u32 LensRows = 12;
// A triangle as the eye sees it: the planes through the eye and each edge, and the volume they span with it.
struct LensTriangle {
  float side[3][3];
  float volume;
  LensTriangle(const float* p0, const float* p1, const float* p2) noexcept {
    const float* const p[3] = {p0, p1, p2};
    for (int e = 0; e < 3; ++e) {
      const float* a = p[e];
      const float* b = p[(e + 1) % 3];
      side[e][0] = a[1] * b[2] - a[2] * b[1];
      side[e][1] = a[2] * b[0] - a[0] * b[2];
      side[e][2] = a[0] * b[1] - a[1] * b[0];
    }
    volume = side[0][0] * p2[0] + side[0][1] * p2[1] + side[0][2] * p2[2];
  }
  // Calls fn(point, how far) for each of the grid's points whose ray meets it past the draw's near plane: the ray is on the
  // same side of all three planes, and meets the triangle's own at volume / (what the three sides give it, added up).
  template <typename Fn>
  void meets(const DrawRecord& d, Fn&& fn) const noexcept {
    for (u32 y = 0; y < LensRows; ++y) {
      for (u32 x = 0; x < LensColumns; ++x) {
        const float ray[2] = {((static_cast<float>(x) + 0.5f) / LensColumns * 2.f - 1.f) * d.slope[0],
                              ((static_cast<float>(y) + 0.5f) / LensRows * 2.f - 1.f) * d.slope[1]};
        float along = 0.f;
        bool left = true;
        bool right = true;
        for (const auto& s : side) {
          const float v = s[0] * ray[0] + s[1] * ray[1] - s[2];
          along += v;
          left = left && v >= 0.f;
          right = right && v <= 0.f;
        }
        if ((left || right) && along != 0.f && volume / along >= d.nearPlane) {
          fn(size_t{y} * LensColumns + x, volume / along);
        }
      }
    }
  }
};
using LensCover = std::array<u8, LensColumns * LensRows>;
LensCover lens_cover(const DrawRecord& d, const float* at) noexcept {
  LensCover cover{};
  any_triangle(d.key.prim, d.key.vtxCount, [&](u32 i, u32 j, u32 k) {
    LensTriangle{at + i * 3, at + j * 3, at + k * 3}.meets(d, [&cover](size_t point, float) {
      cover[point] += cover[point] != 255;
    });
    return false;
  });
  return cover;
}

// Where a sheet of light that goes past the lens between the ticks is held, or LensClear. It goes past when the near
// plane reaches it in one of them and not in the other. What it covers then has nothing to do with what it covered,
// and a picture half way shows a third thing that neither tick has: a bolt of Pirates' Wrath that covered nothing
// before and a thirtieth of the picture after was a yellow wall over a third of it between (moves 0,1,4,5, tick
// 33237), and the shaft of light round Rain of Swords, whose wall the camera goes through, was cut across by a slanted
// edge (30838). Where that is so over a fifth of the picture, it is drawn where the tick has it that it covers least
// in: held where it covers more, a wall of light fading out was brighter than in either (moves 0,1,2,3, tick 2729).
// Only for light added onto the picture: a solid thing's pieces hold together, and one held would part from them.
LensHold lens_hold(const DrawRecord& cur, const DrawRecord& prev) noexcept {
  if (sTunables.lens == 0.f || !cur.additive || !prev.additive || !cur.identity || !prev.identity || cur.view < 0 ||
      cur.posCount != 3 || prev.posCount != 3 || cur.nearPlane <= 0.f || cur.posHash == prev.posHash) {
    return LensClear;
  }
  const u32 n = cur.key.vtxCount;
  const auto reached = [&cur, n](const DrawRecord& d, const float* at) {
    const auto& c = d.centroid;
    if (std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) > d.radius + cur.nearPlane) {
      return false; // no part of it is that near
    }
    return any_triangle(cur.key.prim, n, [&](u32 i, u32 j, u32 k) {
      return eye_to_triangle(at + i * 3, at + j * 3, at + k * 3) < cur.nearPlane;
    });
  };
  const float* now = &sPositions[cur.first];
  const float* then = &sPrevPositions[prev.first];
  if (reached(cur, now) == reached(prev, then)) {
    return LensClear;
  }
  std::vector<float> half(size_t(3) * n);
  for (size_t k = 0; k < half.size(); ++k) {
    half[k] = 0.5f * (now[k] + then[k]);
  }
  const auto after = lens_cover(cur, now);
  const auto before = lens_cover(cur, then);
  const auto between = lens_cover(cur, half.data());
  u32 strange = 0;
  u32 covers = 0;
  u32 covered = 0;
  for (size_t k = 0; k < after.size(); ++k) {
    strange += between[k] != after[k];
    covers += after[k];
    covered += before[k];
  }
  if (strange * 5 < after.size()) {
    return LensClear;
  }
  return covered < covers ? LensThen : LensNow;
}

// The same for a see-through sheet that faces the camera, a puff of cloud: behind the lens in one tick and before it in
// the other. Half way it is right before the eye, which sees a speck of it over the whole picture: a puff 350 units wide
// that went from 0.5 units behind the eye to 8.3 before it was a grey mist over the picture, in neither tick (the opening,
// tick 6834). It is drawn where the tick has it. `how` is lensPuff: 2 asks that half way it covers a fifth of the picture
// more than in either tick.
LensHold puff_hold(const DrawRecord& cur, const DrawRecord& prev, float how) noexcept {
  if (how == 0.f || !cur.sheer || !prev.sheer || !cur.identity || !prev.identity || cur.view < 0 || cur.posCount != 3 ||
      prev.posCount != 3 || cur.nearPlane <= 0.f || cur.posHash == prev.posHash) {
    return LensClear;
  }
  const u32 n = cur.key.vtxCount;
  const float* now = &sPositions[cur.first];
  const float* then = &sPrevPositions[prev.first];
  struct Depths {
    float nearest; // how far before the eye
    bool faces;
  };
  const auto depths = [n](const DrawRecord& d, const float* at) {
    float lo = -at[2];
    float hi = lo;
    for (u32 v = 1; v < n; ++v) {
      lo = std::min(lo, -at[v * 3 + 2]);
      hi = std::max(hi, -at[v * 3 + 2]);
    }
    return Depths{lo, hi - lo <= 0.1f * d.radius};
  };
  const Depths after = depths(cur, now);
  const Depths before = depths(prev, then);
  if (!after.faces || !before.faces || (after.nearest > cur.nearPlane) == (before.nearest > cur.nearPlane)) {
    return LensClear;
  }
  if (how >= 2.f) {
    std::vector<float> half(size_t(3) * n);
    for (size_t k = 0; k < half.size(); ++k) {
      half[k] = 0.5f * (now[k] + then[k]);
    }
    const auto share = [&cur](const float* at) {
      const auto cover = lens_cover(cur, at);
      return cover.size() - static_cast<size_t>(std::count(cover.begin(), cover.end(), u8{0}));
    };
    if ((share(half.data()) - std::min(share(half.data()), std::max(share(now), share(then)))) * 5 < LensCover{}.size()) {
      return LensClear;
    }
  }
  return LensNow;
}

// A draw that stood still in the world while the camera moved turns, in view space, by the
// camera's move: that move as its screw, the same for every such draw, in place of its own
// fit. Fitted one by one, neighbouring strips' fits differ by their rounding, and a hundred
// to a thousand units from the camera their half-way places for a vertex they share parted
// by 0.04 to 1.3 (session 35's ship battle, tick 31322: 1131 strips). The seams then blended
// them straight, and the chord between a strip's two places passes nearer the camera than
// the arc: the ship's deck, so blended, covered the moth's shadow drawn on it in the picture
// between ticks. Whether it stood still is judged as the pairing judges it
// (stillWorldTol); a move with no turn leaves the draw to blend straight, which is then exact.
// The camera's move as a screw, worked out once a tick for each view (the same for every draw
// under it): Unknown until then; None where the move has no rotation to take (camera_screw
// leaves the draw's own fit); NoTurn where the turn is too small to have an axis (the draw
// blends straight); else the screw.
struct CameraScrew {
  enum : u8 { Unknown, None, NoTurn, Turn } state = Unknown;
  std::array<float, 3> pivot{};
  std::array<float, 3> axis{};
  float angle = 0.f;
  float slide = 0.f;
};

CameraScrew screw_of(const Affine& move) noexcept {
  CameraScrew screw;
  const auto f = flat(move);
  M3 r;
  if (!polar_rotation(M3{f[0], f[1], f[2], f[4], f[5], f[6], f[8], f[9], f[10]}, r) || det3(r) <= 0.f) {
    screw.state = CameraScrew::None;
    return screw;
  }
  auto q = to_quat(r);
  if (q[0] < 0.f) {
    for (auto& value : q) {
      value = -value;
    }
  }
  const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  const double half = std::acos(std::min(1.0, static_cast<double>(q[0] / len)));
  const double sinHalf = std::sin(half);
  if (sinHalf < 1e-6) {
    screw.state = CameraScrew::NoTurn;
    return screw;
  }
  float axis[3];
  for (int c = 0; c < 3; ++c) {
    axis[c] = static_cast<float>(q[c + 1] / len / sinHalf);
  }
  const float t[3] = {f[3], f[7], f[11]};
  const float slide = t[0] * axis[0] + t[1] * axis[1] + t[2] * axis[2];
  float across[3];
  for (int c = 0; c < 3; ++c) {
    across[c] = t[c] - slide * axis[c];
  }
  const float cross[3] = {axis[1] * across[2] - axis[2] * across[1], axis[2] * across[0] - axis[0] * across[2],
                          axis[0] * across[1] - axis[1] * across[0]};
  const float cotHalf = static_cast<float>(std::cos(half) / sinHalf);
  for (int c = 0; c < 3; ++c) {
    screw.pivot[c] = 0.5f * (across[c] + cotHalf * cross[c]);
    screw.axis[c] = axis[c];
  }
  screw.angle = static_cast<float>(2.0 * half);
  screw.slide = slide;
  screw.state = CameraScrew::Turn;
  return screw;
}

// still: the world-still pairing paired these two by this same check (match_draws), so it
// passes without being made again. screw: the view's, worked out here the first time a draw
// under it needs it.
void camera_screw(DrawRecord& cur, const DrawRecord& prev, const Affine& move, CameraScrew& screw,
                  bool still) noexcept {
  if (sTunables.rigid <= 0.f || sTunables.cameraScrew == 0.f || !cur.identity || cur.posCount != 3 || !prev.identity ||
      prev.posCount != 3) {
    return;
  }
  if (!still) {
    const float length = std::sqrt(cur.centroid[0] * cur.centroid[0] + cur.centroid[1] * cur.centroid[1] +
                                   cur.centroid[2] * cur.centroid[2]);
    const float tol = sTunables.stillWorldTol * (cur.radius + 0.1f * length) + 1e-3f;
    for (u32 v = 0; v < cur.key.vtxCount; ++v) {
      float moved[3];
      transform_point(move, &sPrevPositions[prev.first + v * 3], moved);
      for (int c = 0; c < 3; ++c) {
        if (std::abs(moved[c] - sPositions[cur.first + v * 3 + c]) > tol) {
          return;
        }
      }
    }
  }
  if (screw.state == CameraScrew::Unknown) {
    screw = screw_of(move);
  }
  if (screw.state == CameraScrew::None) {
    return;
  }
  if (screw.state == CameraScrew::NoTurn) {
    cur.rigid = false;
    return;
  }
  for (int c = 0; c < 3; ++c) {
    cur.pivot[c] = screw.pivot[c];
    cur.axis[c] = screw.axis[c];
  }
  cur.angle = screw.angle;
  cur.slide = screw.slide;
  cur.rigid = true;
}

// A texture coordinate's component as the stream holds it, and back.
const u8* uv_at(const u8* vertex, const DrawRecord& r, u32 k, u32 c) noexcept {
  const u8 size = r.uvType[k] == GX_F32 ? 4 : r.uvType[k] >= GX_U16 ? 2 : 1;
  return vertex + r.uvOffset[k] + c * size;
}

// A change in texture coordinates taken the short way round a wrap (-0.5 to 0.5 of the
// texture).
float short_way(float d) noexcept { return d - std::round(d); }

// How a paired draw's texture coordinates in the stream changed from its match (UvMode).
// A scroll moves them a little; a flipbook steps every vertex by the same whole cell (at
// least half the draw's extent: a particle's quad spans one cell) or swaps the texture.
u8 uv_mode(const DrawRecord& cur, const DrawRecord& prev) noexcept {
  if (cur.texHash != prev.texHash) {
    return UvSwapped;
  }
  if (cur.uvCount == 0) {
    return UvSame;
  }
  if (cur.uvCount != prev.uvCount) {
    return UvJumped;
  }
  for (u32 k = 0; k < cur.uvCount; ++k) {
    if (cur.uvOffset[k] != prev.uvOffset[k] || cur.uvType[k] != prev.uvType[k] || cur.uvFrac[k] != prev.uvFrac[k] ||
        cur.uvComps[k] != prev.uvComps[k]) {
      return UvJumped;
    }
  }
  const u32 vtxCount = cur.key.vtxCount;
  const u32 vtxSize = cur.key.vtxSize;
  bool moved = false;
  bool stepped = false;
  for (u32 k = 0; k < cur.uvCount; ++k) {
    for (u32 c = 0; c < cur.uvComps[k]; ++c) {
      float lo = INFINITY;
      float hi = -INFINITY;
      float first = 0.f;
      bool uniform = true;
      float most = 0.f;
      for (u32 v = 0; v < vtxCount; ++v) {
        const float b = read_comp(uv_at(&sRaw[cur.raw + v * vtxSize], cur, k, c), cur.uvType[k], cur.uvFrac[k]);
        const float a =
            read_comp(uv_at(&sPrevRaw[prev.raw + v * vtxSize], cur, k, c), cur.uvType[k], cur.uvFrac[k]);
        const float d = short_way(b - a);
        lo = std::min(lo, b);
        hi = std::max(hi, b);
        if (v == 0) {
          first = d;
        } else if (std::abs(d - first) > 1e-3f) {
          uniform = false;
        }
        most = std::max(most, std::abs(d));
      }
      if (most == 0.f) {
        continue;
      }
      if (most > sTunables.texJump) {
        return UvJumped;
      }
      const float extent = hi - lo;
      // A glyph that changed (a counter's digit: another cell of a font whose glyphs differ in
      // width) moves its corners by different amounts, at least half its extent: a step too.
      if (extent > 1e-4f && (uniform ? std::abs(first) : most) >= 0.5f * extent) {
        stepped = true;
      } else {
        moved = true;
      }
    }
  }
  return stepped ? UvStepped : moved ? UvMoved : UvSame;
}

// What two draws must share to be paired: everything in the key but the texture
// coordinates, which scroll on some meshes (the world map's vortex) from tick to tick.
struct ShapeKey {
  u32 fmt, prim, vtxCount, vtxSize;
  bool operator==(const ShapeKey& rhs) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const ShapeKey& key) {
    return H::combine(std::move(h), key.fmt, key.prim, key.vtxCount, key.vtxSize);
  }
};

// A draw that did not move: its key and its positions' hash.
// Indices grouped by a key, each group in index order: one map to the group and one array
// for all of them, in place of a map of vectors, which cost an allocation for every key
// every tick (the match's hash map work and the allocator were a tenth of its time).
template <typename K>
struct IndexGroups {
  absl::flat_hash_map<K, u32> slot;
  std::vector<u32> start; // group g's indices are items[start[g], start[g + 1])
  std::vector<u32> items;

  template <typename F>
  void build(u32 count, F&& key_of) {
    slot.reserve(count);
    std::vector<u32> group(count);
    std::vector<u32> size;
    for (u32 j = 0; j < count; ++j) {
      const auto [it, added] = slot.try_emplace(key_of(j), static_cast<u32>(size.size()));
      if (added) {
        size.push_back(0);
      }
      group[j] = it->second;
      ++size[it->second];
    }
    start.assign(size.size() + 1, 0);
    for (size_t g = 0; g < size.size(); ++g) {
      start[g + 1] = start[g] + size[g];
    }
    items.resize(count);
    std::vector<u32> fill(start.begin(), start.end() - 1);
    for (u32 j = 0; j < count; ++j) {
      items[fill[group[j]]++] = j;
    }
  }
  // The key's indices, in order; empty when no index has it.
  std::span<const u32> find(const K& key) const noexcept {
    const auto it = slot.find(key);
    if (it == slot.end()) {
      return {};
    }
    return {items.data() + start[it->second], start[it->second + 1] - start[it->second]};
  }
};

struct Still {
  DrawKey key;
  u64 posHash;
  bool operator==(const Still& rhs) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const Still& s) {
    return H::combine(std::move(h), s.key, s.posHash);
  }
};

ShapeKey shape(const DrawKey& k) noexcept { return {k.fmt, k.prim, k.vtxCount, k.vtxSize}; }

// Whether two draws sample the same textures with the same vertex colours.
bool same_look(const DrawRecord& a, const DrawRecord& b) noexcept {
  return a.texHash == b.texHash && a.clrHash == b.clrHash;
}

// pairCamera: per view, the camera's move from the previous tick to this one (this view after
// the inverse of the previous tick's view at the same place in the order, as prepare_world
// pairs them), worked relative to this view's camera to keep the world map's large
// coordinates out of the product. Empty when the ticks' views don't pair.
std::vector<std::optional<Affine>> camera_moves() noexcept {
  std::vector<std::optional<Affine>> moves;
  if (sTunables.pairCamera == 0.f || sViews.empty() || sViews.size() != sPrevViews.size()) {
    return moves;
  }
  moves.resize(sViews.size());
  for (size_t v = 0; v < sViews.size(); ++v) {
    std::array<double, 3> anchor{};
    Affine back;
    if (view_position(sViews[v], anchor) && invert(shift_view(sPrevViews[v], anchor), back)) {
      moves[v] = compose(shift_view(sViews[v], anchor), back);
    }
  }
  return moves;
}

// The nearest pairs first (match, match_draws): each of this tick's records or draws left
// offers its few nearest of the previous tick's, and the offers are taken nearest first.
struct Offer {
  float d;
  float look; // records with the same matrices (one model's materials) pair by their colours
  u32 cur;
  u32 prev;
  bool otherTextures = false; // ... after those with the same textures
};
struct Offers {
  static constexpr u32 Max = 4;
  std::array<Offer, Max> list;
  u32 count = 0;
  bool before(const Offer& a, const Offer& b) const noexcept {
    return a.d < b.d || (a.d == b.d && (a.otherTextures < b.otherTextures ||
                                        (a.otherTextures == b.otherTextures && a.look < b.look)));
  }
  void keep(const Offer& offer) noexcept {
    if (count == Max && !before(offer, list[count - 1])) {
      return;
    }
    u32 at = count < Max ? count++ : count - 1;
    while (at > 0 && before(offer, list[at - 1])) {
      list[at] = list[at - 1];
      --at;
    }
    list[at] = offer;
  }
};

bool sCameraApart = false;                // aurora_replay_camera_apart

// The previous tick's item that is this tick's `item`, 0 none.
u32 previous_item(u32 item) noexcept {
  return item != 0 && item <= sItemPairs.size() ? sItemPairs[item - 1] : 0;
}

// Whether the items the caller named let two draws pair: both in no item, or the previous one
// in the item that this one's was, and in the same part of it. Screen-space draws (no view) have rules of their own, by
// glyph and place (match_draws), which items do not add to.
//
// While the camera is kept apart, neither may two draws of different tasks. Its step can turn
// the view right round, and a character just come into view then has no draws in the previous
// tick: its strips took what was left of another's of the same shapes (skies-eternal session
// 35's live battle, slow time, tick 17461, the view turned 136 degrees: an enemy's body hung in
// pieces about Enrique's and flew to its place over the ticks that followed).
bool items_agree(const DrawRecord& prev, const DrawRecord& cur) noexcept {
  if (sCameraApart && prev.view >= 0 && cur.view >= 0 && prev.task != cur.task) {
    return false;
  }
  if (!sItemsOn || (prev.view < 0 && cur.view < 0)) {
    return true;
  }
  return cur.item == 0 ? prev.item == 0
                       : prev.item != 0 && prev.item == previous_item(cur.item) && prev.part == cur.part;
}

// The same for records. Many draws share a record (every strip the CPU put in view space with
// one material): one shared across items belongs to none, and pairs as if there were no items.
bool items_agree(const Record& prev, const Record& cur) noexcept {
  if (!sItemsOn || prev.item == SharedItem || cur.item == SharedItem || (prev.view < 0 && cur.view < 0)) {
    return true;
  }
  return cur.item == 0 ? prev.item == 0 : prev.item != 0 && prev.item == previous_item(cur.item);
}

// Whether a record is one item's of the scene, which pairs it by what it is.
bool items_own(const Record& r) noexcept { return sItemsOn && r.item != 0 && r.item != SharedItem; }

// How an item moved in the view since the previous tick: its matrix after the inverse of its
// previous one. None when either was not given.
std::optional<Affine> item_move(u32 item, u32 was) noexcept {
  Affine back;
  if (item >= sItemMatrices.size() || was >= sPrevItemMatrices.size() || !sItemMatrices[item] ||
      !sPrevItemMatrices[was] || !invert(*sPrevItemMatrices[was], back)) {
    return std::nullopt;
  }
  return compose(*sItemMatrices[item], back);
}

// Pairs the draws of one part of an item (indices into sDraws) with those of the same part of
// the item it was (into sPrevDraws), both in the order made, and appends the pairs to out. A
// part is drawn whole or not at all, so its draws are the same ones in the same order: draw for
// draw. Not by where they are: a ship's propeller has four blades alike in everything else, and
// turns more than half way to the next in a tick, so each blade's nearest is the one behind it
// (skies-eternal session 35, ticks 10401 and 10404, where that turned it backwards).
//
// Only when the counts or the shapes differ (one model at several places of the item, some of
// them out of sight, or an item whose caller names no parts) does place decide: with the item's
// own move taken out (`move`), a draw is where it was, but for what the model's animation moved.
// The two lists are aligned so that the draws move least, where leaving one out on each side
// costs about the draws' spacing, and draws whose keys differ (scrolling texture coordinates,
// another texture) half that.
void align_part(std::span<const u32> cur, std::span<const u32> prev, const std::optional<Affine>& move,
                std::vector<std::pair<u32, u32>>& out) noexcept {
  const size_t n = cur.size();
  const size_t m = prev.size();
  constexpr float Never = std::numeric_limits<float>::infinity();
  std::vector<std::array<float, 3>> was(m);
  for (size_t b = 0; b < m; ++b) {
    const auto& p = sPrevDraws[prev[b]];
    if (move && p.identity && p.posCount == 3) {
      transform_point(*move, p.centroid, was[b].data());
    } else {
      was[b] = {p.centroid[0], p.centroid[1], p.centroid[2]};
    }
  }
  const auto apart = [](const float* a, const float* b) {
    const float d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  };
  const auto far = [&](size_t a, size_t b) { return apart(sDraws[cur[a]].centroid, was[b].data()); };
  const auto alike = [&](size_t a, size_t b) {
    return shape(sDraws[cur[a]].key) == shape(sPrevDraws[prev[b]].key);
  };
  const auto same = [&](size_t a, size_t b) {
    const auto& c = sDraws[cur[a]];
    const auto& p = sPrevDraws[prev[b]];
    return c.key == p.key && c.texHash == p.texHash;
  };
  if (n == m) {
    bool each = true;
    for (size_t k = 0; k < n && each; ++k) {
      each = alike(k, k);
    }
    if (each) {
      for (size_t k = 0; k < n; ++k) {
        out.emplace_back(cur[k], prev[k]);
      }
      return;
    }
  }
  // A part of more draws than this (none seen) is left to the passes that pair draws by what
  // they look like, within the item.
  constexpr size_t Most = 1024;
  if (n == 0 || m == 0 || n > Most || m > Most) {
    return;
  }
  float gap = 1e-3f;
  if (m > 1) {
    std::vector<float> spacing(m - 1);
    for (size_t b = 0; b + 1 < m; ++b) {
      spacing[b] = apart(was[b].data(), was[b + 1].data());
    }
    std::nth_element(spacing.begin(), spacing.begin() + spacing.size() / 2, spacing.end());
    gap = std::max(gap, spacing[spacing.size() / 2]);
  }
  std::vector<float> best((n + 1) * (m + 1)); // the least cost of cur[a..] with prev[b..]
  std::vector<u8> step(best.size());          // 0 pairs them, 1 leaves out cur[a], 2 prev[b]
  const auto at = [m](size_t a, size_t b) { return a * (m + 1) + b; };
  for (size_t a = n + 1; a-- > 0;) {
    for (size_t b = m + 1; b-- > 0;) {
      if (a == n || b == m) {
        best[at(a, b)] = gap * static_cast<float>((n - a) + (m - b));
        continue;
      }
      const float pair = alike(a, b) ? best[at(a + 1, b + 1)] + far(a, b) + (same(a, b) ? 0.f : 0.5f * gap) : Never;
      const float skipCur = best[at(a + 1, b)] + gap;
      const float skipPrev = best[at(a, b + 1)] + gap;
      const bool cheaper = skipCur <= skipPrev;
      const float skip = cheaper ? skipCur : skipPrev;
      best[at(a, b)] = std::min(pair, skip);
      step[at(a, b)] = pair <= skip ? 0 : cheaper ? 1 : 2;
    }
  }
  for (size_t a = 0, b = 0; a < n && b < m;) {
    switch (step[at(a, b)]) {
    case 0:
      out.emplace_back(cur[a++], prev[b++]);
      break;
    case 1:
      ++a;
      break;
    default:
      ++b;
      break;
    }
  }
}

// Pairs the draws of an item with those of the item it was, part by part (aurora_replay_part).
// An item leaves out the parts out of sight, so its draws can be as many in both ticks and not
// the same ones: the light beams of a glowing shipwreck, alike in everything but place, come
// into sight as the ship nears it (skies-eternal session 35, ticks 11962 to 11968), and counted
// off through the whole item every beam after a new one took another's place.
void align_item(std::span<const u32> cur, std::span<const u32> prev, const std::optional<Affine>& move,
                std::vector<std::pair<u32, u32>>& out) {
  struct Part {
    std::vector<u32> cur;
    std::vector<u32> prev;
  };
  // In the order the caller made them: draws of one order keep the order drawn.
  std::vector<u32> now(cur.begin(), cur.end());
  std::vector<u32> before(prev.begin(), prev.end());
  std::stable_sort(now.begin(), now.end(), [](u32 a, u32 b) { return sDraws[a].order < sDraws[b].order; });
  std::stable_sort(before.begin(), before.end(),
                   [](u32 a, u32 b) { return sPrevDraws[a].order < sPrevDraws[b].order; });
  absl::flat_hash_map<u64, u32> index;
  std::vector<Part> parts;
  for (const u32 i : now) {
    const auto [it, added] = index.try_emplace(sDraws[i].part, static_cast<u32>(parts.size()));
    if (added) {
      parts.emplace_back();
    }
    parts[it->second].cur.push_back(i);
  }
  for (const u32 j : before) {
    if (const auto it = index.find(sPrevDraws[j].part); it != index.end()) {
      parts[it->second].prev.push_back(j);
    }
  }
  for (const auto& part : parts) {
    if (!part.prev.empty()) {
      align_part(part.cur, part.prev, move, out);
    }
  }
}

// Pairs this tick's position draws with the previous tick's. The CPU draws a mesh's strips
// in the same order every tick, and many strips look alike (same shape, same texture
// coordinates: a wall's panels), sitting closer together than they move in a tick, so
// nearness alone pairs them wrongly. The two ticks' draws are aligned as a diff aligns two
// texts: draws whose key appears once in each tick are anchors, and pairs grow forward and
// backward from them while the keys agree; then again allowing other texture coordinates
// (meshes whose coordinates scroll); what is left pairs with the nearest unpaired draw of the
// same shape, preferring the same coordinates, nearest pairs first.
// A few threads that take a pass's independent pieces of work along with the thread that runs
// the pass (the game's, at a tick's close), in chunks claimed in turn. On the deck of Alfonso's
// ship (tick 7000) pairing took a third of the game thread on an Odin 2 Portal (11 ms a tick),
// the snap windows' fits and the pairs' fits a third of that. AURORA_REPLAY_THREADS sets how
// many (0: none, every pass on the one thread; by default the cores less one, at most 3).
class Workers {
public:
  ~Workers() {
    {
      std::lock_guard lock(mMutex);
      mStop = true;
    }
    mWake.notify_all();
    for (auto& t : mThreads) {
      t.join();
    }
  }
  // How many threads take part in a run besides the caller.
  size_t threads() {
    start();
    return mThreads.size();
  }
  // fn(begin, end) over [0, count) in chunks of grain, each chunk once.
  void run(size_t count, size_t grain, const std::function<void(size_t, size_t)>& fn) {
    start();
    if (mThreads.empty() || count <= grain) {
      for (size_t b = 0; b < count; b += grain) {
        fn(b, std::min(count, b + grain));
      }
      return;
    }
    {
      std::lock_guard lock(mMutex);
      mJob = &fn;
      mCount = count;
      mGrain = grain;
      mNext.store(0, std::memory_order_relaxed);
      mActive = mThreads.size();
      ++mGeneration;
    }
    mWake.notify_all();
    work();
    std::unique_lock lock(mMutex);
    mDone.wait(lock, [this] { return mActive == 0; });
    mJob = nullptr;
  }

private:
  void start() {
    if (mStarted) {
      return;
    }
    mStarted = true;
    size_t threads = std::min<size_t>(3, std::max<unsigned>(std::thread::hardware_concurrency(), 1) - 1);
    if (const char* e = std::getenv("AURORA_REPLAY_THREADS")) {
      threads = std::min<size_t>(static_cast<size_t>(std::strtoul(e, nullptr, 10)), 16);
    }
    for (size_t i = 0; i < threads; ++i) {
      mThreads.emplace_back([this] { loop(); });
    }
  }
  void work() {
    for (;;) {
      const size_t b = mNext.fetch_add(mGrain, std::memory_order_relaxed);
      if (b >= mCount) {
        return;
      }
      (*mJob)(b, std::min(mCount, b + mGrain));
    }
  }
  void loop() {
    u64 seen = 0;
    std::unique_lock lock(mMutex);
    for (;;) {
      mWake.wait(lock, [&] { return mStop || mGeneration != seen; });
      if (mStop) {
        return;
      }
      seen = mGeneration;
      lock.unlock();
      work();
      lock.lock();
      if (--mActive == 0) {
        mDone.notify_one();
      }
    }
  }
  bool mStarted = false;
  std::vector<std::thread> mThreads;
  std::mutex mMutex;
  std::condition_variable mWake;
  std::condition_variable mDone;
  const std::function<void(size_t, size_t)>* mJob = nullptr;
  size_t mCount = 0;
  size_t mGrain = 1;
  std::atomic<size_t> mNext{0};
  size_t mActive = 0;
  u64 mGeneration = 0;
  bool mStop = false;
};
Workers sWorkers;

// The draws of each name in a tick, in the order of their parts; empty for a name with a part said twice.
absl::flat_hash_map<u64, std::vector<u32>> named_draws(const std::vector<DrawRecord>& draws) {
  absl::flat_hash_map<u64, std::vector<u32>> named;
  for (size_t i = 0; i < draws.size(); ++i) {
    if (draws[i].name != 0) {
      named[draws[i].name].push_back(static_cast<u32>(i));
    }
  }
  for (auto& [name, list] : named) {
    std::sort(list.begin(), list.end(), [&](u32 a, u32 b) { return draws[a].namePart < draws[b].namePart; });
    if (std::adjacent_find(list.begin(), list.end(),
                           [&](u32 a, u32 b) { return draws[a].namePart == draws[b].namePart; }) != list.end()) {
      list.clear();
    }
  }
  return named;
}

// A surface drawn a row at a time (match_draws): draws next to each other in the order, alike in
// everything, each of whose first edge is the last one's second, vertex for vertex.
struct Sheet {
  u32 first = 0;
  u32 rows = 0;
};

std::vector<Sheet> find_sheets(const std::vector<DrawRecord>& draws, const std::vector<float>& positions) {
  constexpr u32 FewestRows = 3;
  constexpr u32 FewestVertices = 8; // a quad's edge is two points, which a model's strips share too
  const auto next_row = [&](const DrawRecord& a, const DrawRecord& b) {
    const u32 count = a.key.vtxCount;
    if (count < FewestVertices || !(a.key == b.key) || a.view < 0 || a.view != b.view || a.posCount != 3 ||
        b.posCount != 3 || a.texHash != b.texHash || a.radius <= 0.f || b.radius <= 0.f || a.posHash == b.posHash) {
      return false;
    }
    // The vertices go to and fro between a row's two edges, so the next row's edge is this one's one
    // vertex on, or one back when they start on the other edge; or the same from its far end, when it
    // is drawn the other way (the bent picture's first row).
    const float* p = &positions[a.first];
    const float* q = &positions[b.first];
    const auto same = [&](u32 v, u32 w) { return std::memcmp(p + v * 3, q + w * 3, sizeof(float) * 3) == 0; };
    std::array<u32, 5> shared{};
    for (u32 v = 0; v < count; ++v) {
      shared[0] += v + 1 < count && same(v + 1, v);
      shared[1] += v + 1 < count && same(v, v + 1);
      shared[2] += same(v, count - 1 - v);
      shared[3] += v + 1 < count && same(v, count - 2 - v);
      shared[4] += v > 0 && same(v, count - v);
    }
    return *std::max_element(shared.begin(), shared.end()) >= (count - 1) / 2;
  };
  std::vector<Sheet> found;
  for (u32 i = 0; i < draws.size();) {
    u32 end = i + 1;
    while (end < draws.size() && next_row(draws[end - 1], draws[end])) {
      ++end;
    }
    if (end - i >= FewestRows) {
      found.push_back({i, end - i});
    }
    i = end;
  }
  return found;
}

// The item that carries this one in its pose, 0 none.
u32 item_carrier(u32 item) noexcept {
  for (const auto& pose : sItemPoses) {
    if (pose.item == item && pose.with != 0) {
      return pose.with;
    }
  }
  return 0;
}

// An item of which some draws went too far from their last places to be blended and others did not: the limit grows
// with the distance from the camera, so it can fall in the middle of one body.
struct SplitItem {
  u32 item = 0;
  size_t near = 0;                      // its pairs that are near enough
  std::vector<std::pair<u32, u32>> far; // ... and those that only went too far: now, before
  u32 with = 0;                         // the item that carries it, 0 none
  float over = 0.f;                     // how many times over the limit the furthest of them went
};

// Each such item is blended whole or not at all: a bird enemy leaping out of the picture was drawn with 67 of its 169
// strips half way and the rest where the tick has them, torn in two (skies-eternal, zone 2 of the late game, tick
// 2738), and a hand whose 36 of 443 pieces swung furthest lost those (session 37, tick 31926). The caller says it is
// the same thing, so a few that are near enough do: only one put somewhere else has next to none (itemWhole).
//
// What hangs on a hand goes further than the hand. Vyse swings two swords in Pirates' Wrath (the late game's moves with
// 0,1,2,3, tick 35688): he was blended, 45 of his 419 draws over the limit, and so was one sword; of the other's 32
// draws 30 went up to 1.44 times too far, and it waited at the tick's place while his hand was half way. The caller
// says that it keeps its place on him, so it goes where he goes, within a bound (itemCarried); one that is put away
// does not keep it. He has to be blended nearly whole: strips of his that turned round are held at the tick, and it may
// hang on them.
void settle_split_items(const std::vector<SplitItem>& items, std::vector<s32>& pair) {
  if (items.empty()) {
    return;
  }
  absl::flat_hash_map<u32, std::vector<u32>> draws;
  for (const auto& split : items) {
    draws[split.item];
  }
  for (u32 i = 0; i < sDraws.size(); ++i) {
    if (const auto it = draws.find(sDraws[i].item); it != draws.end() && sDraws[i].view >= 0) {
      it->second.push_back(i);
    }
  }
  // Whether nearly all of an item's draws are blended, as far as is settled.
  const auto whole = [&pair](u32 item) {
    u32 count = 0;
    u32 paired = 0;
    for (u32 i = 0; i < sDraws.size(); ++i) {
      if (sDraws[i].item == item && sDraws[i].view >= 0) {
        ++count;
        paired += pair[i] >= 0;
      }
    }
    return paired != 0 && static_cast<float>(paired) >= (1.f - sTunables.itemWhole) * static_cast<float>(count);
  };
  const auto settle = [&](const SplitItem& split, bool together) {
    const auto& own = draws.find(split.item)->second;
    if (!together) {
      if (split.near == 0) {
        return; // none was paired, and what is left of it may still pair below
      }
      for (const u32 i : own) {
        pair[i] = -1;
      }
      return;
    }
    absl::flat_hash_set<s32> wanted;
    for (const auto& [i, j] : split.far) {
      wanted.insert(static_cast<s32>(j));
    }
    for (const u32 i : own) {
      if (wanted.contains(pair[i])) {
        pair[i] = -1; // another of its draws took it meanwhile
      }
    }
    for (const auto& [i, j] : split.far) {
      pair[i] = static_cast<s32>(j);
    }
  };
  // Those that go by what carries them wait until that is settled itself, whatever the order of the items.
  std::vector<const SplitItem*> waiting;
  for (const auto& split : items) {
    if (static_cast<float>(split.near) >= sTunables.itemWhole * static_cast<float>(split.near + split.far.size())) {
      settle(split, true);
    } else if (split.with != 0 && split.over <= sTunables.itemCarried) {
      waiting.push_back(&split);
    } else {
      settle(split, false);
    }
  }
  while (!waiting.empty()) {
    const auto ready = std::stable_partition(waiting.begin(), waiting.end(), [&](const SplitItem* split) {
      return std::any_of(waiting.begin(), waiting.end(),
                         [&](const SplitItem* other) { return other->item == split->with; });
    });
    if (ready == waiting.end()) {
      for (const auto* split : waiting) {
        settle(*split, false); // each carried by another of them
      }
      break;
    }
    for (auto it = ready; it != waiting.end(); ++it) {
      settle(**it, whole((*it)->with));
    }
    waiting.erase(ready, waiting.end());
  }
}

// Gives a draw a last tick in which it stood where it stands now: its own places, taken back by the camera's move. It
// is drawn as the tick has it, from the half-way camera. The index of that draw among the last tick's.
s32 stood_still(const DrawRecord& r, const Affine& back) {
  DrawRecord p = r;
  p.match = -1;
  p.madeUp = true;
  p.first = static_cast<u32>(sPrevPositions.size());
  p.raw = static_cast<u32>(sPrevRaw.size());
  p.inWorld = p.world = false;
  p.posHash = 0;
  transform_point(back, r.centroid, p.centroid);
  sPrevPositions.resize(p.first + size_t(3) * r.key.vtxCount);
  for (u32 v = 0; v < r.key.vtxCount; ++v) {
    transform_point(back, &sPositions[r.first + v * 3], &sPrevPositions[p.first + v * 3]);
  }
  const size_t bytes = static_cast<size_t>(r.key.vtxCount) * r.key.vtxSize;
  if (r.raw + bytes <= sRaw.size()) {
    sPrevRaw.insert(sPrevRaw.end(), sRaw.begin() + r.raw, sRaw.begin() + static_cast<ptrdiff_t>(r.raw + bytes));
  }
  sPrevDraws.push_back(p);
  return static_cast<s32>(sPrevDraws.size() - 1);
}

// The inverse of each view's camera move, where a draw can be given a last tick by it (stood_still).
std::vector<std::optional<Affine>> camera_back(const std::vector<std::optional<Affine>>& moves) {
  std::vector<std::optional<Affine>> back(moves.size());
  for (size_t v = 0; v < moves.size() && !sCameraApart && sTunables.camera == 0.f; ++v) {
    if (Affine inverse; moves[v] && invert(*moves[v], inverse)) {
      back[v] = inverse;
    }
  }
  return back;
}

// An item's paired draws that have no pose half way: how many, how many of them turned round, and by view how far they
// went in the world between them (of those whose view's camera move is known).
struct TurnedItem {
  struct Went {
    s32 view;
    u32 draws;
    std::array<float, 3> sum;
  };
  u32 count = 0;
  u32 snaps = 0;
  std::vector<Went> went;
};
using TurnedItems = absl::flat_hash_map<u32, TurnedItem>;

// Whether enough of an item turned round for all of it to be held as the tick has it. The windows that find a turn
// (snapturn) know nothing of bodies. As Drachma's guard began (the late game's moves with 0,1,2,3, tick 26416; no pose
// half way, his motion being new) they held 72 of his 338 strips, his metal arm's among them, and the rest of the arm
// was half way. Blended whole such an arm is squashed flat (Vyse in the crow's nest, 114 of 369, ja-battle tick 6957).
// A few strips are no body that turns: 87 of a stage's 2,183 did (ja-battle).
bool held_whole(const TurnedItems& turned, u32 item) noexcept {
  const auto it = turned.find(item);
  return it != turned.end() && it->second.snaps != 0 &&
         static_cast<float>(it->second.snaps) >= sTunables.snapItem * static_cast<float>(it->second.count);
}

// The item whose turning round holds this one: itself, or the one that carries it, which it goes with (Vyse turns round
// to strike, ja-battle tick 9317: by its own draws his sword went 11 units and he 1.3, and it left his hand). Null when
// it is not held.
const TurnedItem* held_as(const TurnedItems& turned, u32 item) noexcept {
  if (const auto by = sCarriedBy.find(item); by != sCarriedBy.end() && held_whole(turned, by->second)) {
    item = by->second;
  } else if (!held_whole(turned, item)) {
    return nullptr;
  }
  return &turned.at(item);
}

// The camera's move taken back, for a draw in `view` of what is held: from where it stood, were it in the tick's shape
// all along. Aika's boomerang turns more than snapturn in a tick and flies 7 of its own 7 units in it (session 35 with
// the autopilot, ticks 12441 to 12455): held where it was, it went by jerks.
Affine back_with(const TurnedItem& item, s32 view, const Affine& back) noexcept {
  const auto it = std::find_if(item.went.begin(), item.went.end(), [view](const auto& w) { return w.view == view; });
  if (sTunables.snapMove == 0.f || it == item.went.end()) {
    return back;
  }
  const float k = -1.f / static_cast<float>(it->draws);
  const Affine step{Vec4<float>{1.f, 0.f, 0.f, k * it->sum[0]}, Vec4<float>{0.f, 1.f, 0.f, k * it->sum[1]},
                    Vec4<float>{0.f, 0.f, 1.f, k * it->sum[2]}};
  return compose(back, step);
}

// An item that is new this tick has nothing to be blended from and is drawn from the tick's camera, and what stood in
// the world already from one half way. While the camera swings hard the two do not fit: thirteen pieces of Crystales
// began as it turned 18 degrees round the Frost Worm (the late game's moves with 0,1,2,3, tick 19255), and a disc of
// them on the floor lay over its head. So the item is given a last tick: its draws and matrix sets as they are, taken
// back by the camera's move, and what follows blends it as a thing that stood still.
//
// Only what is surely new: not an item with a previous one, nor one of which a draw looks like a draw of an item that
// is gone (a thing under another number). Nor what may belong to the lens and not to the world: a draw in no view,
// one whose matrix is not known to be its own, or a flash (draws that face the camera and cover half the picture). An
// item goes whole or not at all.
//
// Nor what comes at something that flies along with the camera: a cannon's flash on a ship under way, seen from beside
// it, was left behind by half a tick's sailing and stood off the muzzle (the battle with Blackbeard, ticks 5468 and
// 5711; the French one, tick 3735, where the camera follows more loosely and the ship goes 1.3 before it of its 3.3).
void carry_new_items(std::vector<s32>& pair, const std::vector<std::optional<Affine>>& moves) {
  if (sTunables.newCamera == 0.f || !sItemsOn) {
    return;
  }
  const auto back = camera_back(moves);
  const auto known = [&back](s32 view) {
    return view >= 0 && static_cast<size_t>(view) < back.size() && back[view].has_value();
  };
  absl::flat_hash_map<u32, std::vector<u32>> items; // the new ones, and their draws
  absl::flat_hash_set<u32> left;                    // those that stay as they are
  absl::flat_hash_set<u32> goesOn;                  // the previous items that are there in this tick
  for (u32 i = 0; i < sDraws.size(); ++i) {
    const auto& r = sDraws[i];
    if (r.item == 0) {
      continue;
    }
    if (const u32 was = previous_item(r.item); was != 0) {
      goesOn.insert(was);
      continue;
    }
    items[r.item].push_back(i);
    if (pair[i] >= 0 || r.pose >= 0 || !known(r.view) || (r.identity && r.posCount != 3)) {
      left.insert(r.item);
    }
  }
  if (items.empty()) {
    return;
  }
  absl::flat_hash_map<std::pair<DrawKey, u64>, std::vector<u32>> gone;
  for (u32 j = 0; j < sPrevDraws.size(); ++j) {
    if (const auto& p = sPrevDraws[j]; p.view >= 0 && !p.madeUp && !goesOn.contains(p.item)) {
      gone[{p.key, p.texHash}].push_back(j);
    }
  }
  // Whether a draw is one that is gone, under another number. A spell that sends out ring after ring starts one as
  // another ends (Panika, the monsters of zone 2, tick 31495): those are two.
  const auto was_there = [&](const DrawRecord& r) {
    const auto it = gone.find({r.key, r.texHash});
    if (it == gone.end()) {
      return false;
    }
    if (sTunables.newPlace == 0.f || !known(r.view)) {
      return true;
    }
    float at[3];
    transform_point(*back[r.view], r.centroid, at);
    const auto apart = [](const float* a, const float* b) {
      const float dx = a[0] - b[0];
      const float dy = a[1] - b[1];
      const float dz = a[2] - b[2];
      return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    return std::any_of(it->second.begin(), it->second.end(), [&](u32 j) {
      const auto& p = sPrevDraws[j];
      const float most = std::max(r.radius, p.radius);
      // In the world, or before the lens, where what is fixed to it hardly moves.
      const bool near = apart(at, p.centroid) <= sTunables.newPlace * most ||
                        apart(r.centroid, p.centroid) <= 0.1f * sTunables.newPlace * most;
      return p.view != r.view || (near && most <= 2.f * std::min(r.radius, p.radius));
    });
  };
  for (const auto& [item, own] : items) {
    std::vector<char> flash;
    for (const u32 i : own) {
      const auto& r = sDraws[i];
      if (was_there(r)) {
        left.insert(item);
        break;
      }
      if (!r.identity || r.nearPlane <= 0.f || left.contains(item)) {
        continue;
      }
      const float* at = &sPositions[r.first];
      float lo = at[2];
      float hi = at[2];
      for (u32 v = 1; v < r.key.vtxCount; ++v) {
        lo = std::min(lo, at[v * 3 + 2]);
        hi = std::max(hi, at[v * 3 + 2]);
      }
      if (hi - lo > 0.1f * r.radius) {
        continue;
      }
      const auto cover = lens_cover(r, at);
      flash.resize(cover.size(), 0);
      for (size_t k = 0; k < cover.size(); ++k) {
        flash[k] = flash[k] != 0 || cover[k] != 0;
      }
    }
    if (std::count(flash.begin(), flash.end(), char{1}) * 2 > static_cast<ptrdiff_t>(flash.size())) {
      left.insert(item);
    }
  }
  // A matrix set of the item's own that is not the identity is taken back; positions under the identity go
  // themselves. A partner that match() found for one is a set several things shared (items_agree has no other for a new
  // item): it says nothing of this one, and is let go. It kept the disc of Panika where the tick has it (zone 2, tick
  // 39163), and Vyse without the sword he came into view with (tick 49879).
  const auto placed = [](const Record& r) {
    return std::memcmp(&main_matrix(r), IdentityMatrix, sizeof(IdentityMatrix)) != 0;
  };
  for (const auto& r : sCurrent) {
    if (items_own(r) && previous_item(r.item) == 0 && (r.pose >= 0 || (placed(r) && !known(r.view)))) {
      left.insert(r.item);
    }
  }
  // The solid draws around the middle of an item that were there, the closest-fitting and those up to four times its
  // size: whether most of them stood nearly still before the camera while it, and they, moved through the world.
  const auto aboard = [&](const std::vector<u32>& own) {
    if (sTunables.newAboard == 0.f) {
      return false;
    }
    float at[3]{};
    for (const u32 i : own) {
      for (int c = 0; c < 3; ++c) {
        at[c] += sDraws[i].centroid[c] / static_cast<float>(own.size());
      }
    }
    const auto apart = [](const float* a, const float* b) {
      return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
    };
    std::vector<u32> around;
    float closest = std::numeric_limits<float>::max();
    for (u32 i = 0; i < sDraws.size(); ++i) {
      const auto& r = sDraws[i];
      if (r.solid && r.identity && r.posCount == 3 && pair[i] >= 0 && r.view == sDraws[own.front()].view &&
          !sPrevDraws[pair[i]].madeUp && sPrevDraws[pair[i]].view == r.view && apart(r.centroid, at) <= r.radius) {
        around.push_back(i);
        closest = std::min(closest, r.radius);
      }
    }
    size_t counted = 0;
    size_t along = 0;
    for (const u32 i : around) {
      const auto& r = sDraws[i];
      if (r.radius > 4.f * closest) {
        continue;
      }
      const auto& p = sPrevDraws[pair[i]];
      float still[3];
      transform_point(*back[r.view], r.centroid, still);
      ++counted;
      along += apart(r.centroid, p.centroid) < sTunables.newAboard * apart(still, p.centroid);
    }
    return along * 2 > counted;
  };
  for (const auto& [item, own] : items) {
    if (!left.contains(item) && aboard(own)) {
      left.insert(item);
    }
  }
  std::vector<u32> carried;
  for (const auto& [item, own] : items) {
    if (left.contains(item)) {
      continue;
    }
    carried.push_back(item);
    for (const u32 i : own) {
      const auto& r = sDraws[i];
      if (r.identity) {
        pair[i] = stood_still(r, *back[r.view]);
      }
    }
  }
  const size_t records = sCurrent.size();
  for (size_t i = 0; i < records; ++i) {
    auto& r = sCurrent[i];
    if (!items_own(r) || previous_item(r.item) != 0 || left.contains(r.item)) {
      continue;
    }
    r.match = -1;
    if (!placed(r) || !known(r.view)) {
      continue;
    }
    Record p = r;
    for (u32 k = 0; k < MaxPnMtx; ++k) {
      p.m.pos[k] = compose(*back[r.view], r.m.pos[k]);
      p.m.nrm[k] = compose(*back[r.view], r.m.nrm[k], true);
      if (i < sTurns.size()) {
        sTurns[i][k] = prepare_turn(p.m.pos[k], r.m.pos[k]);
        sTurns[i][MaxPnMtx + k] = prepare_turn(p.m.nrm[k], r.m.nrm[k]);
      }
    }
    r.match = static_cast<s32>(sPrevious.size());
    sPrevious.push_back(p);
  }
  if ((sTunables.debug != 0.f || sTunables.cutLog != 0.f) && !carried.empty()) {
    std::sort(carried.begin(), carried.end());
    std::string named;
    for (const u32 item : carried) {
      const auto& own = items[item];
      const auto& at = sDraws[own.front()].centroid;
      named += fmt::format("; item {} task {:x}, {} draws, the first at {:.1f},{:.1f},{:.1f}", item,
                           sDraws[own.front()].task, own.size(), at[0], at[1], at[2]);
    }
    Log.info("newcamera: {} of {} new items drawn from the half-way camera{}", carried.size(), items.size(), named);
  }
}

// The last tick's quad `j` with its corners at others of that tick's (a draw and its corner, each), where they were and in
// their colours: a draw it did not make.
DrawRecord made_up_quad(u32 j, const std::array<std::pair<u32, u32>, 4>& corners) {
  DrawRecord quad = sPrevDraws[j];
  quad.madeUp = true;
  const bool worlds = sPrevWorldPositions.size() == sPrevPositions.size();
  const size_t size = quad.key.vtxSize;
  const bool raws = size != 0 && std::all_of(corners.begin(), corners.end(), [&](const auto& corner) {
    return sPrevDraws[corner.first].raw + (corner.second + 1) * size <= sPrevRaw.size();
  });
  quad.first = static_cast<u32>(sPrevPositions.size());
  if (raws) {
    quad.raw = static_cast<u32>(sPrevRaw.size());
  }
  for (const auto& [draw, v] : corners) {
    const size_t from = sPrevDraws[draw].first + size_t(v) * 3;
    for (size_t c = 0; c < 3; ++c) {
      sPrevPositions.push_back(float{sPrevPositions[from + c]});
      if (worlds) {
        sPrevWorldPositions.push_back(float{sPrevWorldPositions[from + c]});
      }
    }
    for (size_t b = 0; raws && b < size; ++b) {
      sPrevRaw.push_back(u8{sPrevRaw[sPrevDraws[draw].raw + v * size + b]});
    }
  }
  quad.radius = 0.f;
  std::fill(std::begin(quad.centroid), std::end(quad.centroid), 0.f);
  const float* at = &sPrevPositions[quad.first];
  for (u32 v = 0; v < 4; ++v) {
    for (u32 c = 0; c < 3; ++c) {
      quad.centroid[c] += at[v * 3 + c] / 4.f;
    }
  }
  for (u32 v = 0; v < 4; ++v) {
    const float dx = at[v * 3] - quad.centroid[0];
    const float dy = at[v * 3 + 1] - quad.centroid[1];
    const float dz = at[v * 3 + 2] - quad.centroid[2];
    quad.radius = std::max(quad.radius, std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  quad.posHash = fnv(0xCBF29CE484222325ull, at, 12 * sizeof(float));
  return quad;
}

// The last piece of the row of quads that goes on from piece `i`: each next one, of the same task and shape, starts at
// the edge the one before ends at. `fold` gives a rear corner the front one it lies behind, and a front one itself.
u32 row_end(const std::vector<DrawRecord>& draws, const std::vector<float>& positions, u32 i,
            const std::array<u32, 4>& fold) {
  const auto follows = [&](const DrawRecord& a, const DrawRecord& b) {
    if (b.task != a.task || b.madeUp || b.posCount != a.posCount || !(b.key == a.key) || b.stages != a.stages ||
        b.additive != a.additive) {
      return false;
    }
    for (u32 v = 0; v < 4; ++v) {
      const float* end = &positions[a.first + v * 3];
      if (fold[v] != v && !std::equal(end, end + 3, &positions[b.first + fold[v] * 3])) {
        return false;
      }
    }
    return true;
  };
  std::vector<u32> row{i};
  while (true) {
    u32 next = row.back();
    for (u32 k = 0; k < draws.size(); ++k) {
      if (std::find(row.begin(), row.end(), k) == row.end() && follows(draws[row.back()], draws[k])) {
        next = k;
        break;
      }
    }
    if (next == row.back()) {
      return next;
    }
    row.push_back(next);
  }
}

// The new pieces of a row that quads join at the front (a blade's trail: AURORA_REPLAY_ITEM_GROWS, _PART_SLIDES), each
// paired with the previous tick's front piece folded onto its front edge. They come out of the place the row began at
// then, and the pieces behind them have moved on from the same edge, so the row stays whole between the ticks. The
// folded quads are draws of the previous tick's that it did not make, added after its own.
void grow_new_pieces(std::vector<s32>& pair) {
  struct Row {
    s32 front = -1;         // this tick's piece that was the front one
    std::vector<u32> fresh; // ... and those that came in before it
  };
  absl::flat_hash_map<u32, Row> rows; // by the previous tick's front piece
  if (sItemsOn && !sItemGrows.empty()) {
    absl::flat_hash_map<u32, s32> only; // the one draw of each previous item a row grows from, -1 for several
    for (const u32 item : sItemGrows) {
      if (item != 0) {
        only.try_emplace(item, -2);
      }
    }
    for (u32 j = 0; j < sPrevDraws.size() && !only.empty(); ++j) {
      if (const auto it = only.find(sPrevDraws[j].item); it != only.end()) {
        it->second = it->second == -2 ? static_cast<s32>(j) : -1;
      }
    }
    for (u32 i = 0; i < sDraws.size(); ++i) {
      const u32 item = sDraws[i].item;
      const u32 from = item != 0 && item <= sItemGrows.size() ? sItemGrows[item - 1] : 0;
      if (from != 0 && pair[i] < 0 && only[from] >= 0) {
        rows[static_cast<u32>(only[from])].fresh.push_back(i);
      }
    }
  }
  if (sTunables.byName != 0.f) {
    for (const auto& [name, list] : named_draws(sDraws)) {
      std::vector<u32> fresh;
      for (const u32 i : list) {
        if (!sDraws[i].slides || sDraws[i].item != 0) {
          continue;
        }
        if (pair[i] >= 0) {
          if (!fresh.empty() && sPrevDraws[pair[i]].name == name) {
            rows[static_cast<u32>(pair[i])].fresh = std::move(fresh);
          }
          break;
        }
        fresh.push_back(i);
      }
    }
  }
  if (rows.empty()) {
    return;
  }
  for (u32 i = 0; i < sDraws.size(); ++i) {
    if (const auto it = pair[i] >= 0 ? rows.find(static_cast<u32>(pair[i])) : rows.end(); it != rows.end()) {
      it->second.front = static_cast<s32>(i);
    }
  }
  for (const auto& [j, row] : rows) {
    if (row.front < 0) {
      continue; // it was turned away from its last place: the row is drawn as the tick has it
    }
    const auto& front = sDraws[row.front];
    const auto same = [&](const DrawRecord& a, u32 v, const DrawRecord& b, u32 w) {
      return std::equal(&sPositions[a.first + v * 3], &sPositions[a.first + v * 3] + 3, &sPositions[b.first + w * 3]);
    };
    // The front piece shares its front edge with the last of the new ones: which of a piece's corners that edge is,
    // and which lies behind which, is read from the two.
    std::array<u32, 4> fold{};
    bool found = false;
    for (const u32 i : row.fresh) {
      const auto& r = sDraws[i];
      if (found || r.key.vtxCount != 4 || front.key.vtxCount != 4 || r.posCount != 3) {
        continue;
      }
      std::array<s32, 4> to{-1, -1, -1, -1};
      u32 shared = 0;
      for (u32 v = 0; v < 4; ++v) {
        for (u32 w = 0; w < 4; ++w) {
          if (same(r, v, front, w) && to[v] < 0) {
            to[v] = static_cast<s32>(w);
            to[w] = static_cast<s32>(w);
            ++shared;
          }
        }
      }
      if (shared == 2 && std::find(to.begin(), to.end(), -1) == to.end()) {
        std::copy(to.begin(), to.end(), fold.begin());
        found = true;
      }
    }
    if (!found) {
      continue;
    }
    const DrawRecord folded = made_up_quad(j, {{{j, fold[0]}, {j, fold[1]}, {j, fold[2]}, {j, fold[3]}}});
    const s32 index = static_cast<s32>(sPrevDraws.size());
    sPrevDraws.push_back(folded);
    for (const u32 i : row.fresh) {
      const auto& r = sDraws[i];
      if (r.key.vtxCount == 4 && r.posCount == 3 && r.key.vtxSize == folded.key.vtxSize && r.key.fmt == folded.key.fmt &&
          r.key.prim == folded.key.prim && r.stages == folded.stages && r.additive == folded.additive) {
        pair[i] = index;
      }
    }
    // The other end: as many pieces as came in have left it. The last that stayed reaches back to where the row ended
    // then, or every picture between ticks cuts the tip off square (Aika's boomerang, `sirens` tick 10873).
    const u32 rear = row_end(sDraws, sPositions, static_cast<u32>(row.front), fold);
    const u32 was = pair[rear] >= 0 ? static_cast<u32>(pair[rear]) : 0;
    const u32 tip = pair[rear] >= 0 ? row_end(sPrevDraws, sPrevPositions, was, fold) : was;
    if (tip != was) {
      std::array<std::pair<u32, u32>, 4> corners;
      for (u32 v = 0; v < 4; ++v) {
        corners[v] = {fold[v] == v ? was : tip, v};
      }
      pair[rear] = static_cast<s32>(sPrevDraws.size());
      sPrevDraws.push_back(made_up_quad(was, corners));
    }
  }
}

void match_draws(u32& matched, u32& rejected, const std::vector<std::optional<Affine>>& moves) noexcept {
  const size_t n = sDraws.size();
  const size_t m = sPrevDraws.size();
  std::vector<s32> pair(n, -1);
  std::vector<bool> used(m, false);
  u32 stillPaired = 0;
  for (auto& r : sDraws) {
    r.match = -1;
  }
  const auto take = [&](size_t i, size_t j) {
    pair[i] = static_cast<s32>(j);
    used[j] = true;
  };
  // Screen-space draws (drawn in no view: the HUD, menus, text) are glyphs and boxes alike in
  // shape, sitting closer together than any 3D pair may move. Paired as shapes, a counter's
  // changed digit took the old digit's coordinates half way to its own (the SP counter's 16 to
  // 17 drew half a 6 beside half a 7, session 35's live battle, tick 12884) and a number that
  // lost a digit drew the rest over their neighbours' places (HP 2315 to 447, tick 13140). One
  // pairs only with the same glyph (texture coordinates and textures) that moved a little: a
  // sliding window's text still slides, and anything else is drawn as the tick has it.
  //
  // And any pair is of one material: the same number of TEV stages and the same blending. A
  // character's five-stage strip paired with an additive spark quad of the same shape drew a
  // dark red shard half way from the spark to the strip (session 35's live battle, tick 13138).
  const auto may_pair = [](const DrawRecord& p, const DrawRecord& r) noexcept {
    if (!items_agree(p, r)) {
      return false;
    }
    if (sTunables.sameMaterial != 0.f && (p.stages != r.stages || p.additive != r.additive)) {
      return false;
    }
    if (sTunables.screenPairs == 0.f || (p.view >= 0 && r.view >= 0)) {
      return true;
    }
    return p.view < 0 && r.view < 0 && p.key.uvHash == r.key.uvHash && p.texHash == r.texHash &&
           draw_distance2(p, r) <= sTunables.screenJump * sTunables.screenJump;
  };
  // Whether a pair is near enough: as drawn (draw_close_enough), or, under a view whose move
  // the previous tick had too, with the camera's move taken out. A battle camera pulling back
  // 20 units in a tick (session 35's random battle, tick 12392) left Aika's strips at 20 to 40
  // units, half her distance as drawn: some paired and the rest were turned away, and between
  // ticks her body was drawn half at its last place and half at this one, in pieces, with a
  // wall's piece across the corner. With the move out each strip stood a unit from its last
  // place. The cut test still counts such a pair as too far (as drawn), so a cut is still a cut.
  const auto moved_out2 = [&moves](const DrawRecord& p, const DrawRecord& r) noexcept {
    if (!p.identity || !r.identity || p.posCount != 3 || r.posCount != 3 || r.view < 0 || p.view != r.view ||
        static_cast<size_t>(r.view) >= moves.size() || !moves[r.view]) {
      return std::numeric_limits<float>::max();
    }
    float at[3];
    transform_point(*moves[r.view], p.centroid, at);
    const float dx = at[0] - r.centroid[0];
    const float dy = at[1] - r.centroid[1];
    const float dz = at[2] - r.centroid[2];
    return dx * dx + dy * dy + dz * dz;
  };
  const auto close = [&moved_out2](const DrawRecord& p, const DrawRecord& r, bool grown = false) noexcept {
    if (draw_close_enough(p, r, grown)) {
      return true;
    }
    if (sTunables.farCamera == 0.f) {
      return false;
    }
    const float out2 = moved_out2(p, r);
    if (out2 == std::numeric_limits<float>::max()) {
      return false;
    }
    const auto length = [](const float* c) { return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]); };
    const float limit = sTunables.jumpAbs + sTunables.jumpRel * std::max(length(p.centroid), length(r.centroid));
    const float big = std::max(p.radius, r.radius);
    return out2 <= limit * limit && (grown || big < 1e-6f || std::min(p.radius, r.radius) >= 0.5f * big);
  };
  // How many times further than close lets it a pair went.
  const auto times_too_far = [&moved_out2](const DrawRecord& p, const DrawRecord& r) noexcept {
    const auto length = [](const float* c) { return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]); };
    const float limit = sTunables.jumpAbs + sTunables.jumpRel * std::max(length(p.centroid), length(r.centroid));
    const float jump2 =
        sTunables.farCamera != 0.f ? std::min(draw_distance2(p, r), moved_out2(p, r)) : draw_distance2(p, r);
    return limit > 0.f ? std::sqrt(jump2) / limit : std::numeric_limits<float>::max();
  };
  // Whether an item grew whole: its draws line up one for one with those it had, each the same shape, none got smaller
  // and none grew more than itemGrow times. A spell's shell of 35 strips half as large again a tick on, the strips by
  // its pole more than twice (skies-eternal, Aura of Denial, moves 0,1,4,5, tick 24212): those were turned away as other
  // shapes and drawn at their full size half way, and a few paired with the next ring in and shrank, a dark band across
  // the picture. An effect that starts over gets smaller, and is not one that grew.
  const auto item_grew = [&may_pair](std::span<const std::pair<u32, u32>> pairs, size_t now, size_t before) {
    if (sTunables.itemGrow == 0.f || pairs.size() != now || pairs.size() != before) {
      return false;
    }
    return std::all_of(pairs.begin(), pairs.end(), [&may_pair](const std::pair<u32, u32>& pair) {
      const auto& r = sDraws[pair.first];
      const auto& p = sPrevDraws[pair.second];
      return r.key == p.key && may_pair(p, r) && r.radius >= 0.99f * p.radius && r.radius <= sTunables.itemGrow * p.radius;
    });
  };
  // Before anything is guessed: the draws of an item, with those of the item it was in the
  // previous tick (aurora_replay_item_pairs). What is left of such an item, and no other draw,
  // may still pair with what is left of its previous one below.
  std::vector<char> byItem(n, 0);
  u32 drawsInItem = 0;
  u32 drawsByItem = 0;
  u32 drawsItemFar = 0;
  std::vector<SplitItem> splitItems;
  TurnedItems turnedItems;
  if (sItemsOn) {
    IndexGroups<u32> now;
    IndexGroups<u32> before;
    now.build(static_cast<u32>(n), [](u32 i) { return sDraws[i].view >= 0 ? sDraws[i].item : 0; });
    before.build(static_cast<u32>(m), [](u32 j) { return sPrevDraws[j].view >= 0 ? sPrevDraws[j].item : 0; });
    std::vector<std::pair<u32, u32>> found;
    struct Aligned {
      u32 item;
      size_t end; // where its pairs end in found
      bool grew;  // item_grew
    };
    std::vector<Aligned> ends;
    for (const auto& [item, group] : now.slot) {
      if (item == 0) {
        continue;
      }
      const auto cur = now.find(item);
      drawsInItem += static_cast<u32>(cur.size());
      if (const u32 was = previous_item(item); was != 0) {
        const size_t first = found.size();
        const auto had = before.find(was);
        align_item(cur, had, item_move(item, was), found);
        ends.push_back({item, found.size(), item_grew(std::span(found).subspan(first), cur.size(), had.size())});
      }
    }
    size_t at = 0;
    for (const auto& [item, end, grew] : ends) {
      SplitItem split{item, 0, {}, item_carrier(item)};
      for (; at < end; ++at) {
        const auto [i, j] = found[at];
        const auto& p = sPrevDraws[j];
        const auto& r = sDraws[i];
        if (used[j] || !may_pair(p, r)) {
          continue;
        }
        if (!close(p, r, grew)) {
          ++drawsItemFar;
          // One that changed its size is no longer the same shape: it says nothing of how far the item went.
          const float big = std::max(p.radius, r.radius);
          if (grew || big < 1e-6f || std::min(p.radius, r.radius) >= 0.5f * big) {
            split.far.emplace_back(i, j);
            split.over = std::max(split.over, times_too_far(p, r));
          }
          continue;
        }
        take(i, j);
        byItem[i] = 1;
        ++drawsByItem;
        ++split.near;
        stillPaired += p.key == r.key && p.posHash == r.posHash;
      }
      if (sTunables.itemWhole != 0.f && !split.far.empty() &&
          (split.near != 0 || (split.with != 0 && sTunables.itemCarried != 0.f))) {
        splitItems.push_back(std::move(split));
      }
    }
  }
  sStats.drawsInItem = drawsInItem;
  sStats.drawsByItem = drawsByItem;
  sStats.drawsItemFar = drawsItemFar;
  // First, draws that did not move: the same shape, coordinates and positions in both
  // ticks. Text and HUD quads are alike in everything else (each glyph a texture of its own,
  // drawn with the same coordinates), so a letter typed in the middle would otherwise shift
  // every later letter's pair by one.
  {
    IndexGroups<Still> still;
    still.build(static_cast<u32>(m), [](u32 j) { return Still{sPrevDraws[j].key, sPrevDraws[j].posHash}; });
    for (size_t i = 0; i < n; ++i) {
      if (pair[i] >= 0) {
        continue;
      }
      const auto group = still.find(Still{sDraws[i].key, sDraws[i].posHash});
      if (group.empty()) {
        continue;
      }
      // Of those, one with the same textures and vertex colours first: layers drawn at one
      // place (a fountain's jet, session 30, ticks 5131 and 5132) differ only in those.
      s32 first = -1;
      for (const u32 j : group) {
        if (used[j] || !items_agree(sPrevDraws[j], sDraws[i])) {
          continue;
        }
        if (same_look(sPrevDraws[j], sDraws[i])) {
          first = static_cast<s32>(j);
          break;
        }
        if (first < 0) {
          first = static_cast<s32>(j);
        }
      }
      if (first >= 0) {
        take(i, static_cast<size_t>(first));
        ++stillPaired;
      }
    }
  }
  // Then draws that stood still in the world while the camera moved: drawn in view space
  // (the CPU transform) under a view the previous tick had too, whose every vertex is where
  // the previous tick's draw of the same key would be after the camera's move. Scenery is
  // most of them, and it pairs exactly whatever the order. Left to the runs, a stretch of
  // alike quads (one wall-top slab repeated along a wall, Nasrad's upper plaza, session 30,
  // tick 4762) lined up one or two slabs off where the camera's turn culled some ahead of
  // them, each slab drawn half way to its neighbour in the picture between ticks.
  u32 worldStill = 0;
  std::vector<s32> stillPair(n, -1); // what the world-still pairing took, for camera_screw
  if (sTunables.stillWorld != 0.f && !moves.empty()) {
    const auto usable = [&moves](const DrawRecord& d) {
      return d.identity && d.posCount == 3 && d.view >= 0 && static_cast<size_t>(d.view) < moves.size() &&
             moves[d.view].has_value();
    };
    // Each key's previous draws by their centre's x after the camera's move.
    struct Moved {
      float x;
      u32 j;
      std::array<float, 3> at;
      s32 view;
    };
    absl::flat_hash_map<DrawKey, std::vector<Moved>> byKey;
    for (u32 j = 0; j < m; ++j) {
      const auto& p = sPrevDraws[j];
      if (used[j] || !usable(p)) {
        continue;
      }
      Moved mv{0.f, j, {}, p.view};
      transform_point(*moves[p.view], p.centroid, mv.at.data());
      mv.x = mv.at[0];
      if (!std::isfinite(mv.x)) {
        continue; // it has no place in the order (a NaN breaks the sort)
      }
      byKey[p.key].push_back(mv);
    }
    // The same, in that order, as arrays of each field, with a batch's worth of entries after
    // the last that no window takes (x past any, view -2). A window of x can hold dozens of a
    // repeated piece (about 60 a lookup on the bridge of Alfonso's ship), most at another y or
    // z: tested eight at a time without a branch, they are told apart side by side.
    constexpr size_t batch = 8;
    struct Places {
      std::vector<float> x, y, z;
      std::vector<s32> view;
      std::vector<u32> j;
    };
    absl::flat_hash_map<DrawKey, Places> places;
    places.reserve(byKey.size());
    for (auto& [key, list] : byKey) {
      std::sort(list.begin(), list.end(), [](const Moved& a, const Moved& b) { return a.x < b.x; });
      auto& to = places[key];
      const size_t count = list.size() + batch;
      to.x.resize(count, INFINITY);
      to.y.resize(count, 0.f);
      to.z.resize(count, 0.f);
      to.view.resize(count, -2);
      to.j.resize(count, 0);
      for (size_t k = 0; k < list.size(); ++k) {
        to.x[k] = list[k].x;
        to.y[k] = list[k].at[1];
        to.z[k] = list[k].at[2];
        to.view[k] = list[k].view;
        to.j[k] = list[k].j;
      }
    }
    ptrdiff_t lastOffset = 0; // this draw's index less its match's, for the last pair taken
    // Each candidate within tol, then the best: the same textures and colours first, then
    // the least error; among near ties (copies of one draw at one place: a fountain's jet
    // sheets drawn twice, session 30, tick 5132, whose crossed pairs thinned the jet in the
    // picture between ticks) the one in the draw order the last pair here kept.
    struct Candidate {
      bool other;
      float err;
      u32 j;
    };
    const auto tol_of = [](const DrawRecord& r) {
      const float length =
          std::sqrt(r.centroid[0] * r.centroid[0] + r.centroid[1] * r.centroid[1] + r.centroid[2] * r.centroid[2]);
      // Rounding: the view matrices and the CPU transform are floats. Alike pieces stand
      // apart by about their own size, far beyond this.
      return sTunables.stillWorldTol * (r.radius + 0.1f * length) + 1e-3f;
    };
    // In x order: the window ends at the first x past it; a candidate at another y, z or view,
    // (or taken, when skipTaken) is passed over before its record is read; the first cap that
    // fit are found.
    const auto scan = [&](size_t i, const Places& at, bool skipTaken, Candidate* found, size_t cap) {
      const auto& r = sDraws[i];
      const float tol = tol_of(r);
      const float xhi = r.centroid[0] + tol;
      if (!std::isfinite(xhi)) {
        return size_t{0}; // a draw without an end: the window would have none either, and run past the arrays
      }
      const size_t real = at.x.size() - batch;
      size_t k = static_cast<size_t>(
          std::lower_bound(at.x.begin(), at.x.begin() + static_cast<ptrdiff_t>(real), r.centroid[0] - tol) - at.x.begin());
      size_t count = 0;
      const float cy = r.centroid[1];
      const float cz = r.centroid[2];
      const s32 rv = r.view;
      bool open = true;
      while (open && count < cap) {
        u32 inside = 0;
        u32 near = 0;
        for (size_t b = 0; b < batch; ++b) {
          inside |= static_cast<u32>(at.x[k + b] <= xhi) << b;
          near |= static_cast<u32>(!(std::abs(at.y[k + b] - cy) > tol) & !(std::abs(at.z[k + b] - cz) > tol) &
                                   (at.view[k + b] == rv))
                  << b;
        }
        // Past the first x outside the window, nothing is taken.
        const u32 end = ~inside & ((1u << batch) - 1);
        if (end != 0) {
          open = false;
          near &= (1u << std::countr_zero(end)) - 1;
        }
        for (; near != 0 && count < cap; near &= near - 1) {
          const u32 j = at.j[k + static_cast<size_t>(std::countr_zero(near))];
          if (skipTaken && used[j]) {
            continue;
          }
          const auto& p = sPrevDraws[j];
          float err = 0.f;
          for (u32 v = 0; v < r.key.vtxCount && err <= tol; ++v) {
            float moved[3];
            transform_point(*moves[r.view], &sPrevPositions[p.first + v * 3], moved);
            for (int c = 0; c < 3; ++c) {
              err = std::max(err, std::abs(moved[c] - sPositions[r.first + v * 3 + c]));
            }
          }
          if (err <= tol && items_agree(p, r)) {
            found[count++] = Candidate{!same_look(p, r), err, j};
          }
        }
        k += batch;
      }
      return count;
    };
    // Each draw's candidates, taken or not, found on the workers in chunks of draws: the
    // places taken change only as the loop below takes them, so each draw there takes the
    // first eight of its list not taken, which are the eight the scan would have found. A draw
    // with more than Listed candidates is scanned again there.
    constexpr size_t Listed = 24;
    constexpr size_t ListGrain = 256;
    struct Listing {
      std::vector<Candidate> candidates;
      std::vector<u32> start; // by draw in the chunk
      std::vector<u8> count;  // ... Listed + 1: more
    };
    std::vector<Listing> listings((n + ListGrain - 1) / ListGrain);
    sWorkers.run(n, ListGrain, [&](size_t begin, size_t end) {
      auto& listing = listings[begin / ListGrain];
      listing.start.assign(end - begin, 0);
      listing.count.assign(end - begin, 0);
      std::array<Candidate, Listed + 1> found;
      for (size_t i = begin; i < end; ++i) {
        const auto& r = sDraws[i];
        if (pair[i] >= 0 || !usable(r)) {
          continue;
        }
        const auto it = places.find(r.key);
        if (it == places.end()) {
          continue;
        }
        const size_t count = scan(i, it->second, false, found.data(), found.size());
        listing.start[i - begin] = static_cast<u32>(listing.candidates.size());
        listing.count[i - begin] = static_cast<u8>(count);
        if (count <= Listed) {
          listing.candidates.insert(listing.candidates.end(), found.begin(), found.begin() + static_cast<ptrdiff_t>(count));
        }
      }
    });
    for (size_t i = 0; i < n; ++i) {
      const auto& r = sDraws[i];
      if (pair[i] >= 0 || !usable(r)) {
        continue;
      }
      const auto it = places.find(r.key);
      if (it == places.end()) {
        continue;
      }
      const float tol = tol_of(r);
      std::array<Candidate, 8> found;
      size_t count = 0;
      const auto& listing = listings[i / ListGrain];
      const size_t listed = listing.count[i % ListGrain];
      if (listed > Listed) {
        count = scan(i, it->second, true, found.data(), found.size());
      } else {
        const Candidate* list = listing.candidates.data() + listing.start[i % ListGrain];
        for (size_t c = 0; c < listed && count < found.size(); ++c) {
          if (!used[list[c].j]) {
            found[count++] = list[c];
          }
        }
      }
      s32 best = -1;
      if (count != 0) {
        bool other = true;
        float least = tol;
        for (size_t c = 0; c < count; ++c) {
          if (found[c].other < other || (found[c].other == other && found[c].err <= least)) {
            other = found[c].other;
            least = found[c].err;
          }
        }
        ptrdiff_t nearest = 0;
        for (size_t c = 0; c < count; ++c) {
          if (found[c].other != other || found[c].err > least + 0.25f * tol) {
            continue;
          }
          const ptrdiff_t off = std::abs(static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(found[c].j) - lastOffset);
          if (best < 0 || off < nearest) {
            best = static_cast<s32>(found[c].j);
            nearest = off;
          }
        }
      }
      if (best >= 0) {
        take(i, static_cast<size_t>(best));
        stillPair[i] = best;
        lastOffset = static_cast<ptrdiff_t>(i) - best;
        ++worldStill;
      }
    }
  }
  sStats.drawsWorldStill = worldStill;
  // Then surfaces drawn a row at a time, each whole. The rows are alike in everything but place,
  // and where the surface bends or slides by more than a row's height in a tick, a row's nearest
  // is another row: the picture a battle starts with bent toward the camera (24 rows, 20 units
  // apart, moving 100 to 220 a tick; the opening, ticks 8857 to 8862) paired each row with one up
  // to four away and left the outer ones without, and between ticks they lay across each other
  // with black between. Their order tells them apart. So a sheet pairs row by row with the
  // previous tick's of the same key, place among those and number of rows; if a row is neither near
  // enough for any pair nor within its own size of its last place, none is blended, since rows drawn
  // apart are a torn surface.
  // Only where their order is the clear answer: a sheet some of whose rows are paired otherwise
  // already, or that fits better with every row some rows on (a grid that steps along under the
  // camera, a wheel of alike wedges that turned by more than half of one), is left to the runs. In
  // the battle's bent picture the order fits best on every tick, if by 2% at its fastest.
  std::vector<char> inSheet(n, 0); // 1 paired, 2 drawn as the tick has it
  if (sTunables.sheets != 0.f) {
    absl::flat_hash_map<DrawKey, std::array<std::vector<Sheet>, 2>> byKey; // before, now
    const auto now = find_sheets(sDraws, sPositions);
    if (!now.empty()) {
      for (const auto& s : find_sheets(sPrevDraws, sPrevPositions)) {
        byKey[sPrevDraws[s.first].key][0].push_back(s);
      }
      for (const auto& s : now) {
        byKey[sDraws[s.first].key][1].push_back(s);
      }
    }
    for (const auto& [key, sheets] : byKey) {
      if (sheets[0].size() != sheets[1].size()) {
        continue;
      }
      for (size_t k = 0; k < sheets[1].size(); ++k) {
        const auto& p = sheets[0][k];
        const auto& r = sheets[1][k];
        if (p.rows != r.rows) {
          continue;
        }
        const auto moved2 = [&](u32 before, u32 at) {
          const auto& a = sPrevDraws[p.first + before];
          const auto& b = sDraws[r.first + at];
          return std::min(draw_distance2(a, b), moved_out2(a, b));
        };
        bool free = true;
        bool near = true;
        for (u32 row = 0; row < r.rows; ++row) {
          const auto& a = sPrevDraws[p.first + row];
          const auto& b = sDraws[r.first + row];
          const s32 taken = pair[r.first + row];
          free = free && may_pair(a, b) &&
                 (taken < 0 ? !used[p.first + row] : taken == static_cast<s32>(p.first + row));
          const float big = std::max(a.radius, b.radius);
          near = near && (close(a, b) ||
                          (moved2(row, row) <= big * big && std::min(a.radius, b.radius) >= 0.5f * big));
        }
        // The rows' moves with each row's partner `shift` rows on, over the rows that have one,
        // against the same rows' own. Where any shift fits better the order does not say which row
        // is which: a wheel that turned by about a wedge, a grid that slid by about a row.
        double best = std::numeric_limits<double>::infinity();
        const s32 rows = static_cast<s32>(r.rows);
        for (s32 shift = 2 - rows; shift <= rows - 2 && free; ++shift) {
          const s32 from = std::max(0, -shift);
          const s32 to = rows - std::max(0, shift);
          if (shift == 0) {
            continue;
          }
          double own = 0.0;
          double other = 0.0;
          for (s32 row = from; row < to; ++row) {
            own += moved2(static_cast<u32>(row), static_cast<u32>(row));
            other += moved2(static_cast<u32>(row + shift), static_cast<u32>(row));
          }
          best = std::min(best, own > 0.0 ? other / own : std::numeric_limits<double>::infinity());
        }
        const bool shifted = best < 1.0;
        if (sTunables.debug != 0.f) {
          Log.info("  a surface of {} rows from {} (prev {}): {} (a shift's fit {:.2f} of its own)", r.rows, r.first,
                   p.first, !free ? "left to the runs" : shifted ? "shifted, left to the runs" : near ? "paired" : "moved too far",
                   best);
        }
        if (!free || shifted) {
          continue;
        }
        for (u32 row = 0; row < r.rows; ++row) {
          if (pair[r.first + row] < 0) {
            take(r.first + row, p.first + row);
          }
          inSheet[r.first + row] = near ? 1 : 2;
        }
      }
    }
  }
  // Anchors: keys found exactly once in each tick.
  absl::flat_hash_map<DrawKey, std::pair<s32, s32>> counts; // key -> (index or -2 if repeated) in cur, prev
  for (size_t i = 0; i < n; ++i) {
    auto [it, inserted] = counts.try_emplace(sDraws[i].key, static_cast<s32>(i), -1);
    if (!inserted) {
      it->second.first = -2;
    }
  }
  for (size_t j = 0; j < m; ++j) {
    const auto it = counts.find(sPrevDraws[j].key);
    if (it != counts.end()) {
      it->second.second = it->second.second == -1 ? static_cast<s32>(j) : -2;
    }
  }
  for (const auto& [key, at] : counts) {
    if (at.first >= 0 && at.second >= 0 && pair[at.first] < 0 && !used[at.second] &&
        close(sPrevDraws[at.second], sDraws[at.first]) &&
        may_pair(sPrevDraws[at.second], sDraws[at.first])) {
      take(static_cast<size_t>(at.first), static_cast<size_t>(at.second));
    }
  }
  // Grow runs from every pair, forward and backward, while the draws agree. A run of at least
  // ResyncRun pairs that meets draws new in one tick or gone from the other (a few draws
  // inserted ahead of a character's) picks up again past them: the nearest skip, up to
  // ResyncSkip draws in either tick, after which ResyncRun draws in a row agree. Without it a
  // character drawn after an insertion got no pairs from the runs at all, and the nearest of
  // its shape left most of its strips paired with others of the model's (Vyse shredded in the
  // in-between pictures, session 30, tick 5034).
  constexpr size_t ResyncRun = 4;
  constexpr size_t ResyncSkip = 32;
  const auto grow = [&](bool sameUv) {
    const auto agrees = [&](size_t i, size_t j) {
      const auto& a = sDraws[i];
      const auto& b = sPrevDraws[j];
      return pair[i] < 0 && !used[j] && shape(a.key) == shape(b.key) && (!sameUv || a.key.uvHash == b.key.uvHash) &&
             close(b, a) && may_pair(b, a);
    };
    // Forward (step 1) or backward (step -1) from a, b: whether ResyncRun draws in a row agree,
    // not all alike. In a strip of alike quads (the title logo's light ribbons, 1.3 units apart,
    // changing length every other tick) every skip agrees, and the one taken lined quads up with
    // others 16 units off: there a run does not pick up again.
    const auto agree_run = [&](ptrdiff_t a, ptrdiff_t b, ptrdiff_t step) {
      bool mixed = false;
      for (size_t k = 0; k < ResyncRun; ++k, a += step, b += step) {
        if (a < 0 || b < 0 || a >= static_cast<ptrdiff_t>(n) || b >= static_cast<ptrdiff_t>(m) ||
            !agrees(static_cast<size_t>(a), static_cast<size_t>(b))) {
          return false;
        }
        mixed = mixed || (k > 0 && !(sDraws[a].key == sDraws[a - step].key));
      }
      return mixed;
    };
    // How far a pair moved, with the camera's move taken out; only for draws in view space
    // under a view the previous tick had too.
    const auto motion = [&moves](size_t i, size_t j, std::array<float, 3>& out) noexcept {
      const auto& r = sDraws[i];
      const auto& p = sPrevDraws[j];
      if (!p.identity || !r.identity || p.posCount != 3 || r.posCount != 3 || r.view < 0 || p.view != r.view ||
          static_cast<size_t>(r.view) >= moves.size() || !moves[r.view]) {
        return false;
      }
      float at[3];
      transform_point(*moves[r.view], p.centroid, at);
      for (int c = 0; c < 3; ++c) {
        out[c] = r.centroid[c] - at[c];
      }
      return true;
    };
    const auto apart = [](const std::array<float, 3>& x, const std::array<float, 3>& y) noexcept {
      return std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]));
    };
    // A run of alike draws (one key repeated: a cabin's faces) that meets a draw new in one tick
    // agrees with the order one draw off and goes on through it, each pair a face with its
    // neighbour (a ship's cabin drawn as a skewed panel, Nasrad, session 30, tick 6107: the
    // faces paired 11 to 16 units apart while the ship moved 3). Where a pair moved further
    // from the run's last pair's motion than runMotion of its size, and a skip of one or two
    // draws in either tick gives two pairs in a row that move with the run, the run skips.
    // Returns the skip's first pair, or a, b to go on as found.
    const auto realign = [&](ptrdiff_t a, ptrdiff_t b, ptrdiff_t step) -> std::pair<ptrdiff_t, ptrdiff_t> {
      const ptrdiff_t la = a - step;
      const ptrdiff_t lb = b - step;
      std::array<float, 3> run{};
      std::array<float, 3> here{};
      if (sTunables.runMotion == 0.f || la < 0 || lb < 0 || la >= static_cast<ptrdiff_t>(n) ||
          lb >= static_cast<ptrdiff_t>(m) || pair[la] != lb || !motion(la, lb, run) || !motion(a, b, here)) {
        return {a, b};
      }
      // Half its size, or for a draw of next to none (a spark, a line) a fortieth of its distance,
      // so rounding does not count as a miss.
      const auto& ra = sDraws[a];
      const float far = std::sqrt(ra.centroid[0] * ra.centroid[0] + ra.centroid[1] * ra.centroid[1] +
                                  ra.centroid[2] * ra.centroid[2]);
      const float limit = sTunables.runMotion * std::max({ra.radius, sPrevDraws[b].radius, 0.05f * far});
      const float off = apart(here, run);
      if (off <= limit) {
        return {a, b};
      }
      const float within = std::min(limit, 0.25f * off);
      const auto fits = [&](ptrdiff_t i, ptrdiff_t j) {
        std::array<float, 3> mv{};
        return i >= 0 && j >= 0 && i < static_cast<ptrdiff_t>(n) && j < static_cast<ptrdiff_t>(m) &&
               agrees(static_cast<size_t>(i), static_cast<size_t>(j)) && motion(i, j, mv) && apart(mv, run) <= within;
      };
      static constexpr std::array<std::array<ptrdiff_t, 2>, 4> skips{{{1, 0}, {0, 1}, {2, 0}, {0, 2}}};
      for (const auto& [da, db] : skips) {
        const ptrdiff_t na = a + step * da;
        const ptrdiff_t nb = b + step * db;
        if (fits(na, nb) && fits(na + step, nb + step)) {
          if (sTunables.debug != 0.f) {
            Log.info("  run realigned at draw {} from #{}: to {} from #{}, moved {:.2f} off the run's motion", a, b, na,
                     nb, off);
          }
          return {na, nb};
        }
      }
      return {a, b};
    };
    // Extends the run through a, b (the first pair past its end) in the direction of step.
    const auto extend = [&](ptrdiff_t a, ptrdiff_t b, ptrdiff_t step, size_t length) {
      while (true) {
        while (a >= 0 && b >= 0 && a < static_cast<ptrdiff_t>(n) && b < static_cast<ptrdiff_t>(m) &&
               agrees(static_cast<size_t>(a), static_cast<size_t>(b))) {
          if (const auto [na, nb] = realign(a, b, step); na != a || nb != b) {
            a = na;
            b = nb;
            continue;
          }
          take(static_cast<size_t>(a), static_cast<size_t>(b));
          a += step;
          b += step;
          ++length;
        }
        // At either end, or against another run: nothing to pick up.
        if (length < ResyncRun || sTunables.resync == 0.f || a < 0 || b < 0 || a >= static_cast<ptrdiff_t>(n) ||
            b >= static_cast<ptrdiff_t>(m) || pair[a] >= 0 || used[b]) {
          return;
        }
        // A run picks up again among draws of its own kind: world draws, or screen draws.
        const bool screen = sDraws[a - step].view < 0;
        bool found = false;
        for (size_t skip = 1; skip <= ResyncSkip && !found; ++skip) {
          for (size_t da = 0; da <= skip && !found; ++da) {
            const ptrdiff_t na = a + step * static_cast<ptrdiff_t>(da);
            const ptrdiff_t nb = b + step * static_cast<ptrdiff_t>(skip - da);
            if (na >= 0 && na < static_cast<ptrdiff_t>(n) && (sDraws[na].view < 0) == screen &&
                agree_run(na, nb, step)) {
              a = na;
              b = nb;
              found = true;
            }
          }
        }
        if (!found) {
          return;
        }
        length = 0;
      }
    };
    // A run is as long as the pairs in a row it ends, whichever pass took them. The still passes
    // take most scenery first, and a run grown from one of their pairs counted from one never
    // reached ResyncRun: past the draws just come into view it stopped, and the nearest pairs
    // paired the rest by their centres. A save point's rings, alike and drawn at one centre at
    // two sizes, each took the other's (Port Britain, roaming, tick 862: the anchor drawn lower
    // and to the left in the picture between ticks, its ground glow gone and a ring across it).
    const auto in_a_row = [&](size_t i, ptrdiff_t step, size_t length) -> size_t {
      if (sTunables.runFromStill == 0.f) {
        return 1;
      }
      // World draws only: a still menu's pairs counted toward a run carried it on into a
      // sliding window's ruled lines, alike quads a line apart, each paired with the next
      // (the title's "Loading completed." window, 5428 to 5431).
      const ptrdiff_t before = static_cast<ptrdiff_t>(i) - step;
      if (length != 0 && sDraws[i].view >= 0 && before >= 0 && before < static_cast<ptrdiff_t>(n) &&
          pair[before] >= 0 && pair[before] + step == pair[i]) {
        return length + 1;
      }
      return 1;
    };
    size_t length = 0;
    for (size_t i = 0; i < n; ++i) {
      if (pair[i] < 0) {
        length = 0;
        continue;
      }
      length = in_a_row(i, 1, length);
      extend(static_cast<ptrdiff_t>(i) + 1, pair[i] + 1, 1, length);
    }
    length = 0;
    for (size_t i = n; i-- > 0;) {
      if (pair[i] < 0) {
        length = 0;
        continue;
      }
      length = in_a_row(i, -1, length);
      extend(static_cast<ptrdiff_t>(i) - 1, pair[i] - 1, -1, length);
    }
  };
  grow(true);
  grow(false);
  // The rest: the nearest unpaired draw of the same shape, the same coordinates first.
  absl::flat_hash_map<ShapeKey, std::vector<u32>> byShape;
  for (u32 j = 0; j < m; ++j) {
    if (!used[j]) {
      byShape[shape(sPrevDraws[j].key)].push_back(j);
    }
  }
  // As match() weighs records: as drawn, or with the camera's move taken out (where the previous
  // one would be now had it stood still in the world), whichever is nearer, for a draw whose
  // positions are in view space (drawn with the identity) under a view the previous tick had
  // too. As drawn, the copies of one model (a plaza's benches, their seats and backs) sit closer
  // together than a turning camera sweeps them in a tick, so the nearest was a neighbour's
  // strip and the pictures between ticks folded each back flat onto another (session 30,
  // Nasrad, tick 5090); standing still is exact for them. What the camera follows stays put on
  // screen, and as drawn is right for it. Whether a pair is close enough (and so whether the
  // tick is a cut) is still judged as drawn.
  const auto near2 = [&moves](const DrawRecord& p, const DrawRecord& r) noexcept {
    const float as = draw_distance2(p, r);
    if (!p.identity || !r.identity || p.posCount != 3 || r.posCount != 3 || r.view < 0 || p.view != r.view ||
        static_cast<size_t>(r.view) >= moves.size() || !moves[r.view]) {
      return as;
    }
    float at[3];
    transform_point(*moves[r.view], p.centroid, at);
    const float dx = at[0] - r.centroid[0];
    const float dy = at[1] - r.centroid[1];
    const float dz = at[2] - r.centroid[2];
    return std::min(as, dx * dx + dy * dy + dz * dz);
  };
  // Whether a pair the nearest found is near enough once the camera's move is known (worldJump).
  const auto near_enough = [&moves, &near2](const DrawRecord& p, const DrawRecord& r) noexcept {
    if (sTunables.worldJump == 0.f || !p.identity || !r.identity || p.posCount != 3 || r.posCount != 3 ||
        r.view < 0 || p.view != r.view || static_cast<size_t>(r.view) >= moves.size() || !moves[r.view]) {
      return true;
    }
    const float far = std::sqrt(r.centroid[0] * r.centroid[0] + r.centroid[1] * r.centroid[1] +
                                r.centroid[2] * r.centroid[2]);
    const float limit = std::max(sTunables.worldJump * far, sTunables.worldJumpRadius * std::max(p.radius, r.radius));
    return near2(p, r) <= limit * limit;
  };
  // Nearest pairs first, across all the draws left: taken in draw order, a draw new this tick
  // (just come into view) took the previous draw its neighbour needed, and the neighbour the
  // next nearest. Each draw offers its few nearest, the same coordinates' list before any's;
  // what this leaves goes through the loop below, in draw order, as before.
  if (sTunables.pairOrder == 0.f) {
    std::vector<Offer> sameOffers;
    std::vector<Offer> anyOffers;
    for (size_t i = 0; i < n; ++i) {
      if (pair[i] >= 0) {
        continue;
      }
      const auto& r = sDraws[i];
      const auto it = byShape.find(shape(r.key));
      if (it == byShape.end()) {
        continue;
      }
      Offers same;
      Offers any;
      u32 looked = 0;
      for (const u32 idx : it->second) {
        if (used[idx]) {
          continue;
        }
        if (++looked > static_cast<u32>(sTunables.nearestMax)) {
          break;
        }
        if (!may_pair(sPrevDraws[idx], r)) {
          continue;
        }
        const Offer offer{near2(sPrevDraws[idx], r), 0.f, static_cast<u32>(i), idx};
        if (sPrevDraws[idx].key.uvHash == r.key.uvHash) {
          same.keep(offer);
        }
        any.keep(offer);
      }
      sameOffers.insert(sameOffers.end(), same.list.begin(), same.list.begin() + same.count);
      anyOffers.insert(anyOffers.end(), any.list.begin(), any.list.begin() + any.count);
    }
    for (auto* offers : {&sameOffers, &anyOffers}) {
      std::stable_sort(offers->begin(), offers->end(), [](const Offer& x, const Offer& y) { return x.d < y.d; });
      for (const auto& o : *offers) {
        if (pair[o.cur] < 0 && !used[o.prev] && close(sPrevDraws[o.prev], sDraws[o.cur]) &&
            near_enough(sPrevDraws[o.prev], sDraws[o.cur])) {
          take(o.cur, o.prev);
        }
      }
    }
  }
  u32 drawsRejected = 0;
  for (size_t i = 0; i < n; ++i) {
    if (pair[i] >= 0) {
      continue;
    }
    const auto& r = sDraws[i];
    const auto it = byShape.find(shape(r.key));
    if (it == byShape.end()) {
      continue;
    }
    float bestSame = std::numeric_limits<float>::max();
    float bestAny = std::numeric_limits<float>::max();
    s32 same = -1;
    s32 any = -1;
    u32 looked = 0;
    for (const u32 idx : it->second) {
      if (used[idx]) {
        continue;
      }
      if (++looked > static_cast<u32>(sTunables.nearestMax)) {
        break;
      }
      if (!may_pair(sPrevDraws[idx], r)) {
        continue;
      }
      const float d = sTunables.pairOrder == 0.f ? near2(sPrevDraws[idx], r) : draw_distance2(sPrevDraws[idx], r);
      if (sPrevDraws[idx].key.uvHash == r.key.uvHash && d < bestSame) {
        bestSame = d;
        same = static_cast<s32>(idx);
      }
      if (d < bestAny) {
        bestAny = d;
        any = static_cast<s32>(idx);
      }
    }
    const s32 best = same >= 0 && close(sPrevDraws[same], r) ? same : any;
    if (best < 0) {
      continue;
    }
    used[best] = true;
    if (!close(sPrevDraws[best], r)) {
      ++drawsRejected;
      continue;
    }
    if (!near_enough(sPrevDraws[best], r)) {
      used[best] = false;
      continue;
    }
    pair[i] = best;
  }
  // A screen-space draw that moved keeps its pair only when a neighbour in the draw order moved
  // with it (a window's text sliding together) or its glyph is the only one of its kind in
  // both ticks (a cursor). A number whose digits changed pairs a digit with the same digit
  // a place or two along (HP 1953 to 325: the 3 and the 5 slid across their neighbours, session
  // 35, tick 13140); those are drawn as the tick has them.
  // A model that turned round in a tick: each of its strips paired with itself, but the strips
  // swapped sides, and drawn half way each lies near the turning axis, the model squashed flat
  // in the picture between ticks (Vyse turning to face the camera on the Grand Fortress
  // walkway, session 31, tick 4403: his strips moved 6 to 8 units across a body 4 wide, and
  // only a sleeve showed). Over each window of draws in the order, with the camera's move
  // taken out, the best rotation of the previous centres onto the current ones (Horn's method,
  // as fit_rigid) is found; a turn of more than snapTurn degrees that explains the move (what
  // it leaves is under half the window's spread) is a model turned round, and the window's
  // draws are drawn as the tick has them. Animation alone (a far soldier's swing, session 31,
  // tick 897) moves its strips as far against their spread but fits no such turn.
  const std::vector<s32> beforeTurns = pair;
  if (sTunables.snapTurn != 0.f) {
    constexpr ptrdiff_t half = 12;
    std::vector<std::array<float, 3>> before(n);
    std::vector<char> rigidOk(n, 0);
    for (size_t i = 0; i < n; ++i) {
      const auto& r = sDraws[i];
      if (pair[i] < 0 || r.view < 0 || !r.identity || r.posCount != 3) {
        continue;
      }
      const auto& p = sPrevDraws[pair[i]];
      if (!p.identity || p.posCount != 3 || p.view != r.view) {
        continue;
      }
      float at[3] = {p.centroid[0], p.centroid[1], p.centroid[2]};
      if (static_cast<size_t>(r.view) < moves.size() && moves[r.view]) {
        transform_point(*moves[r.view], p.centroid, at);
      }
      before[i] = {at[0], at[1], at[2]};
      rigidOk[i] = 1;
    }
    const double minAngle = sTunables.snapTurn * 3.14159265358979 / 180.0;
    std::vector<char> snap(n, 0);
    // A window that turned: its turn and its centres before and now (as fitted), the middle of
    // the draws it explains and how far from that middle they lie now. A draw's move is the
    // turn's when the turn puts it within half its move (or a fiftieth of a unit) of where it is.
    struct Turned {
      M3 rot;
      std::array<double, 3> ca;
      std::array<double, 3> cb;
      double reach;
      s32 view = -1;
      ptrdiff_t at = 0;
      std::vector<size_t> members;
      std::array<double, 3> mid{};
      double from_centre(const float* at) const {
        const double d[3] = {at[0] - mid[0], at[1] - mid[1], at[2] - mid[2]};
        return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      }
      bool explains(const float* was, const float* at) const {
        const float a[3] = {static_cast<float>(was[0] - ca[0]), static_cast<float>(was[1] - ca[1]),
                            static_cast<float>(was[2] - ca[2])};
        float ra[3];
        apply(rot, a, ra);
        double err = 0.0;
        double moved = 0.0;
        for (int c = 0; c < 3; ++c) {
          const double e = ra[c] + cb[c] - at[c];
          const double m = at[c] - was[c];
          err += e * e;
          moved += m * m;
        }
        return std::sqrt(err) <= std::max(0.5 * std::sqrt(moved), 0.02);
      }
    };
    std::vector<Turned> turns;
    // Each window's fit reads only the centres and which draws may turn; the windows that
    // turned are found in chunks on the workers, then taken in draw order as one loop took them.
    struct Found {
      Turned t;
      std::vector<ptrdiff_t> members;
      int count;
      double angle;
      double residual;
      double spread;
    };
    constexpr size_t WindowGrain = 256;
    std::vector<std::vector<Found>> foundByChunk((n + WindowGrain - 1) / WindowGrain);
    const auto window = [&](ptrdiff_t i, std::vector<Found>& out) {
      if (!rigidOk[i]) {
        return;
      }
      const ptrdiff_t lo = std::max<ptrdiff_t>(0, i - half);
      const ptrdiff_t hi = std::min<ptrdiff_t>(static_cast<ptrdiff_t>(n) - 1, i + half);
      const auto in = [&](ptrdiff_t k) { return rigidOk[k] && sDraws[k].view == sDraws[i].view; };
      double ca[3] = {};
      double cb[3] = {};
      int count = 0;
      bool still = true;
      for (ptrdiff_t k = lo; k <= hi; ++k) {
        if (in(k)) {
          for (int c = 0; c < 3; ++c) {
            ca[c] += before[k][c];
            cb[c] += sDraws[k].centroid[c];
          }
          still = still && std::memcmp(before[k].data(), sDraws[k].centroid, sizeof(before[k])) == 0;
          ++count;
        }
      }
      if (count < 6) {
        return;
      }
      // A window whose centres are all where they were, bit for bit, fits the identity exactly
      // (as in fit_rigid): no turn, so no eigenvector.
      if (still && minAngle > 0.0) {
        return;
      }
      for (int c = 0; c < 3; ++c) {
        ca[c] /= count;
        cb[c] /= count;
      }
      // The spread, the move and the scatter first: they turn down most windows (below) before
      // the cross covariance is summed. Each sum takes its terms in the same order either way.
      double spread = 0.0;
      double moved = 0.0;
      double scatter[6] = {};
      for (ptrdiff_t k = lo; k <= hi; ++k) {
        if (in(k)) {
          double a[3];
          double b[3];
          for (int c = 0; c < 3; ++c) {
            a[c] = before[k][c] - ca[c];
            b[c] = sDraws[k].centroid[c] - cb[c];
            spread += b[c] * b[c];
            moved += (a[c] - b[c]) * (a[c] - b[c]);
          }
          scatter[0] += a[0] * a[0], scatter[1] += a[1] * a[1], scatter[2] += a[2] * a[2];
          scatter[3] += a[0] * a[1], scatter[4] += a[0] * a[2], scatter[5] += a[1] * a[2];
        }
      }
      // Moves under a few thousandths of the distance from the camera are rounding.
      const double far2 = cb[0] * cb[0] + cb[1] * cb[1] + cb[2] * cb[2];
      if (spread / count <= 1e-5 * far2) {
        return;
      }
      // A turn surely under snapTurn (nearly every window: snapTurn is 100 degrees) is turned
      // down without the eigenvector: by the move against the scatter (nine windows in ten in
      // the opening's busiest stretch), else by the cross covariance.
      if (minAngle > 0.0 && surely_under(moved, scatter, minAngle)) {
        return;
      }
      double sxy[3][3] = {};
      for (ptrdiff_t k = lo; k <= hi; ++k) {
        if (in(k)) {
          double a[3];
          double b[3];
          for (int c = 0; c < 3; ++c) {
            a[c] = before[k][c] - ca[c];
            b[c] = sDraws[k].centroid[c] - cb[c];
          }
          for (int x = 0; x < 3; ++x) {
            for (int y = 0; y < 3; ++y) {
              sxy[x][y] += a[x] * b[y];
            }
          }
        }
      }
      if (minAngle > 0.0 && surely_small_turn(sxy, minAngle)) {
        return;
      }
      const double xx = sxy[0][0], xy = sxy[0][1], xz = sxy[0][2];
      const double yx = sxy[1][0], yy = sxy[1][1], yz = sxy[1][2];
      const double zx = sxy[2][0], zy = sxy[2][1], zz = sxy[2][2];
      const std::array<std::array<double, 4>, 4> nm{{
          {xx + yy + zz, yz - zy, zx - xz, xy - yx},
          {yz - zy, xx - yy - zz, xy + yx, zx + xz},
          {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
          {xy - yx, zx + xz, yz + zy, -xx - yy + zz},
      }};
      std::array<double, 4> q;
      if (!largest_eigenvector(nm, q)) {
        return;
      }
      const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
      if (len <= 0.0) {
        return;
      }
      const double angle = 2.0 * std::acos(std::min(1.0, std::abs(q[0]) / len));
      if (angle < minAngle) {
        return;
      }
      const M3 rot = from_quat({static_cast<float>(q[0] / len), static_cast<float>(q[1] / len),
                                static_cast<float>(q[2] / len), static_cast<float>(q[3] / len)});
      double residual = 0.0;
      for (ptrdiff_t k = lo; k <= hi; ++k) {
        if (in(k)) {
          const float a[3] = {static_cast<float>(before[k][0] - ca[0]), static_cast<float>(before[k][1] - ca[1]),
                              static_cast<float>(before[k][2] - ca[2])};
          float ra[3];
          apply(rot, a, ra);
          for (int c = 0; c < 3; ++c) {
            const double d = ra[c] - (sDraws[k].centroid[c] - cb[c]);
            residual += d * d;
          }
        }
      }
      if (residual > 0.25 * spread) {
        return;
      }
      // Each draw of the window that the turn explains: one that moved with the body, not one
      // of another model the window reaches into (one standing still, its last eight strips in
      // the order just before Aika's arm, session 35, tick 12422).
      Turned t{rot, {ca[0], ca[1], ca[2]}, {cb[0], cb[1], cb[2]}, 0.0};
      std::vector<ptrdiff_t> members;
      for (ptrdiff_t k = lo; k <= hi; ++k) {
        if (in(k) && t.explains(before[k].data(), sDraws[k].centroid)) {
          members.push_back(k);
        }
      }
      if (members.size() < 4) {
        return;
      }
      for (const ptrdiff_t k : members) {
        for (int c = 0; c < 3; ++c) {
          t.mid[c] += sDraws[k].centroid[c] / static_cast<double>(members.size());
        }
      }
      for (const ptrdiff_t k : members) {
        t.reach = std::max(t.reach, t.from_centre(sDraws[k].centroid));
      }
      t.view = sDraws[i].view;
      t.at = i;
      out.push_back(Found{std::move(t), std::move(members), count, angle, residual, spread});
    };
    sWorkers.run(n, WindowGrain, [&](size_t begin, size_t end) {
      auto& out = foundByChunk[begin / WindowGrain];
      for (size_t i = begin; i < end; ++i) {
        window(static_cast<ptrdiff_t>(i), out);
      }
    });
    for (auto& chunk : foundByChunk) {
      for (auto& f : chunk) {
        const ptrdiff_t i = f.t.at;
        for (const ptrdiff_t k : f.members) {
          if (sTunables.debug >= 3.f && !snap[k]) {
            Log.info("  snap draw {} (window at {}, {} draws): turned {:.0f}deg, left {:.2f} of spread {:.2f}", k, i,
                     f.count, f.angle * 180.0 / 3.14159265358979, std::sqrt(f.residual / f.count),
                     std::sqrt(f.spread / f.count));
          }
          snap[k] = 1;
          f.t.members.push_back(static_cast<size_t>(k));
        }
        turns.push_back(std::move(f.t));
      }
    }
    // A model need not be one run in the draw order: a character's strips come in runs by
    // material, a hundred draws and more apart (Aika, session 35, tick 12422: 1124 to 1155,
    // 1244 to 1292, 1332 to 1353), and a window sees only its own. So each draw that lies
    // where a turned window lies now, and whose own move the window's turn explains, snaps
    // with it, and a model that turned round is drawn whole as the tick has it.
    if (sTunables.snapJoin != 0.f && !turns.empty()) {
      u32 joined = 0;
      for (size_t k = 0; k < n; ++k) {
        if (snap[k] || !rigidOk[k]) {
          continue;
        }
        for (auto& t : turns) {
          if (t.view == sDraws[k].view && t.from_centre(sDraws[k].centroid) <= 1.25 * t.reach + 0.05 &&
              t.explains(before[k].data(), sDraws[k].centroid)) {
            if (sTunables.debug >= 3.f) {
              Log.info("  snap draw {} too: it lies in a turned window and turned with it", k);
            }
            snap[k] = 1;
            t.members.push_back(k);
            ++joined;
            break;
          }
        }
      }
      if (sTunables.debug >= 1.f && joined > 0) {
        Log.info("{} draws elsewhere in the order turned with a model that turned round and snap with it", joined);
      }
    }
    // What turned may be a limb and not the model: an arm swung round at the shoulder turns
    // its strips as one body as surely as a model turning round, but the body it hangs from
    // did not turn with it, and the arm drawn as the tick has it parted from the body drawn
    // half way: Aika swinging into her attack (session 35, tick 12422) turned her arm 108
    // degrees, and her forearm hid behind her half-turned body while her hand floated. Where
    // draws that did not turn with a window but moved (not scenery the camera passed) lie
    // round it now, within two and a half times its reach, as many as a quarter of its own,
    // the window is a limb and blends: Aika's body, 67 strips, moved two units 1.6 to 3.4
    // from her arm's centre (reach 1.1).
    if (sTunables.snapJoin != 0.f && !turns.empty()) {
      std::vector<char> keep(n, 0);
      const auto moved = [&before](size_t k) {
        const float* a = before[k].data();
        const float* b = sDraws[k].centroid;
        return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
      };
      for (const auto& t : turns) {
        double move = 0.0;
        for (const size_t k : t.members) {
          move += moved(k) / static_cast<double>(t.members.size());
        }
        size_t stayed = 0;
        for (size_t k = 0; k < n; ++k) {
          if (rigidOk[k] && !snap[k] && sDraws[k].view == t.view &&
              t.from_centre(sDraws[k].centroid) <= 2.5 * t.reach + 0.1 && moved(k) >= 0.25 * move &&
              !t.explains(before[k].data(), sDraws[k].centroid)) {
            ++stayed;
          }
        }
        if (stayed * 4 >= t.members.size()) {
          if (sTunables.debug >= 3.f) {
            Log.info("  window at {} blends: {} draws among its {} stayed", t.at, stayed, t.members.size());
          }
          continue;
        }
        for (const size_t k : t.members) {
          keep[k] = 1;
        }
      }
      snap.swap(keep);
    }
    // A draw with a pose half way (aurora_replay_pose) goes round through it, however far it
    // turns; dropping only some of a character's draws here left cuffs and hair behind.
    const auto posed = [&](size_t i) { return sTunables.poses != 0.f && byItem[i] != 0 && sDraws[i].pose >= 0; };
    if (sTunables.snapItem != 0.f && sItemsOn) {
      for (size_t i = 0; i < n; ++i) {
        if (sDraws[i].item != 0 && sDraws[i].view >= 0 && pair[i] >= 0 && !posed(i)) {
          const auto& r = sDraws[i];
          auto& item = turnedItems[r.item];
          ++item.count;
          item.snaps += snap[i] != 0;
          if (static_cast<size_t>(r.view) < moves.size() && moves[r.view]) {
            float at[3];
            transform_point(*moves[r.view], sPrevDraws[pair[i]].centroid, at);
            auto it = std::find_if(item.went.begin(), item.went.end(), [&](const auto& w) { return w.view == r.view; });
            if (it == item.went.end()) {
              it = item.went.insert(it, {r.view, 0, {}});
            }
            ++it->draws;
            for (int c = 0; c < 3; ++c) {
              it->sum[c] += r.centroid[c] - at[c];
            }
          }
        }
      }
      for (size_t i = 0; i < n; ++i) {
        snap[i] = snap[i] != 0 || (sDraws[i].view >= 0 && held_as(turnedItems, sDraws[i].item) != nullptr);
      }
      // Nor do those of its draws that went too far come back (settle_split_items).
      std::erase_if(splitItems, [&](const SplitItem& split) { return held_as(turnedItems, split.item) != nullptr; });
    }
    u32 snapped = 0;
    for (size_t i = 0; i < n; ++i) {
      if (snap[i] && !posed(i)) {
        pair[i] = -1;
        ++snapped;
      }
    }
    if (sTunables.debug >= 1.f && snapped > 0) {
      Log.info("{} draws of a model that turned round are drawn as the tick has them", snapped);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (inSheet[i] == 2) {
      pair[i] = -1;
    }
  }
  if (sTunables.screenPairs != 0.f) {
    absl::flat_hash_map<std::pair<u64, u64>, std::pair<u32, u32>> glyphs; // (uv, textures): count now, before
    const auto glyph = [](const DrawRecord& d) { return std::pair<u64, u64>{d.key.uvHash, d.texHash}; };
    for (size_t i = 0; i < n; ++i) {
      if (sDraws[i].view < 0) {
        ++glyphs[glyph(sDraws[i])].first;
      }
    }
    for (size_t j = 0; j < m; ++j) {
      if (sPrevDraws[j].view < 0) {
        ++glyphs[glyph(sPrevDraws[j])].second;
      }
    }
    const auto moved = [&](size_t i, std::array<float, 3>& out) {
      const auto& a = sPrevDraws[pair[i]].centroid;
      const auto& b = sDraws[i].centroid;
      for (int c = 0; c < 3; ++c) {
        out[c] = b[c] - a[c];
      }
    };
    const auto run_shift = [&](size_t i) {
      const auto g = glyph(sDraws[i]);
      const ptrdiff_t d = static_cast<ptrdiff_t>(pair[i]) - static_cast<ptrdiff_t>(i);
      if (d == 0) {
        return false;
      }
      const auto alike_now = [&](ptrdiff_t j) {
        return j >= 0 && j < static_cast<ptrdiff_t>(n) && sDraws[j].view < 0 && glyph(sDraws[j]) == g;
      };
      const auto alike_before = [&](ptrdiff_t j) {
        return j >= 0 && j < static_cast<ptrdiff_t>(m) && sPrevDraws[j].view < 0 && glyph(sPrevDraws[j]) == g;
      };
      ptrdiff_t a = static_cast<ptrdiff_t>(i);
      ptrdiff_t b = a;
      while (alike_now(a - 1)) {
        --a;
      }
      while (alike_now(b + 1)) {
        ++b;
      }
      // One tile is no run: its ends agree with any partner (a slot name's letters each took
      // another letter, title tick 4875). The order's shift shows beside the run too, in the
      // draw before it or after it paired the same number of places on.
      const auto shifted = [&](ptrdiff_t j) {
        return j >= 0 && j < static_cast<ptrdiff_t>(n) && pair[j] >= 0 && pair[j] == j + d;
      };
      if (b == a || alike_before(a + d - 1) || alike_before(b + d + 1) || !(shifted(a - 1) || shifted(b + 1))) {
        return false;
      }
      // Nothing shifted where both ticks drew as many draws and the last one had the same run at the same
      // place, between the same two draws: the window slid past its own tiles instead (the crew list sliding in
      // 83 units a tick, each column of tiles paired 11 to 13 units off with the next one's last place, black
      // between them: Change Crew, tick 2560). A list already scrolling is told by its motion (steady, below).
      bool samePlace = n == m;
      for (ptrdiff_t j = a - 1; j <= b + 1 && samePlace; ++j) {
        const bool now = j >= 0 && j < static_cast<ptrdiff_t>(n) && sDraws[j].view < 0;
        const bool before = j >= 0 && j < static_cast<ptrdiff_t>(m) && sPrevDraws[j].view < 0;
        samePlace = now == before && (!now || glyph(sDraws[j]) == glyph(sPrevDraws[j]));
      }
      if (samePlace) {
        return false;
      }
      std::array<float, 3> d0;
      moved(i, d0);
      for (ptrdiff_t j = a; j <= b; ++j) {
        if (pair[j] != j + d || !alike_before(j + d)) {
          return false;
        }
        std::array<float, 3> e;
        moved(static_cast<size_t>(j), e);
        if (std::abs(e[0] - d0[0]) > 0.5f || std::abs(e[1] - d0[1]) > 0.5f || std::abs(e[2] - d0[2]) > 0.5f) {
          return false;
        }
      }
      return true;
    };
    absl::flat_hash_map<std::pair<u64, u64>, std::vector<u32>> unusedBefore;
    {
      std::vector<bool> taken(m, false);
      for (size_t i = 0; i < n; ++i) {
        if (pair[i] >= 0) {
          taken[pair[i]] = true;
        }
      }
      for (u32 j = 0; j < m; ++j) {
        if (!taken[j] && sPrevDraws[j].view < 0) {
          unusedBefore[glyph(sPrevDraws[j])].push_back(j);
        }
      }
    }
    const float strayReach2 = 16.f * sTunables.screenJump * sTunables.screenJump;
    // A draw that moved as its partner moved the tick before (within a unit) is carried on by
    // its motion, not aliased: the save list scrolls 18 units a tick, and when a slot leaves at
    // the bottom the order loses that slot (74 draws, title tick 5226); every piece pairs 74
    // places on, and the rules below, finding the next slot's like piece at its place in the
    // order, dropped the slot's end pieces and labels while its tiles slid ("#0 6"). A row that
    // aliases has no such history: its pairs are new each tick, or drawn as the tick had them.
    const auto steady = [&](size_t i) {
      const auto j = static_cast<size_t>(pair[i]);
      if (j >= sPrevScreenMoves.size() || std::isnan(sPrevScreenMoves[j][0])) {
        return false;
      }
      std::array<float, 3> d;
      moved(i, d);
      const auto& e = sPrevScreenMoves[j];
      return std::abs(d[0]) + std::abs(d[1]) > 0.5f && std::abs(d[0] - e[0]) <= 1.f && std::abs(d[1] - e[1]) <= 1.f;
    };
    std::vector<s32> keep = pair;
    for (size_t i = 0; i < n; ++i) {
      const auto& r = sDraws[i];
      if (pair[i] < 0 || r.view >= 0 || sPrevDraws[pair[i]].posHash == r.posHash) {
        continue;
      }
      const auto count = glyphs[glyph(r)];
      if (count.first == 1 && count.second == 1) {
        continue;
      }
      // A run of alike tiles that moved as one while the order shifted under it (a draw fewer
      // before it this tick) pairs each tile one place along, every tile of the run with every
      // tile of the previous tick's run, the runs' ends agreeing and every tile moved the same:
      // the save list scrolling 18 units a tick, title tick 5222, its slot boxes one place on in
      // the order. The rules below would read the tile at the same place as the box's true
      // partner and tear the box, its first tile moving and the rest drawn where the tick has
      // them.
      if (run_shift(i) || steady(i)) {
        continue;
      }
      // A window of repeated tiles that slid further in a tick than the tiles are apart pairs
      // each tile with another tile that ended up near it, the whole row moved the wrong way in
      // step while its end pieces (each one of a kind, too far to pair) are drawn where the tick
      // has them: the title's load box closing, tick 5433, and the save slot bar, 5419; the
      // "completed" window's corners, 5428. The previous tick's draw at the same place in the
      // order is the same glyph and too far to pair: the move is ambiguous, and the tile is
      // drawn as the tick has it.
      if (static_cast<size_t>(pair[i]) != i && i < m) {
        const auto& q = sPrevDraws[i];
        if (q.view < 0 && glyph(q) == glyph(r) &&
            draw_distance2(q, r) > sTunables.screenJump * sTunables.screenJump) {
          keep[i] = -1;
          if (sTunables.debug >= 3.f) {
            Log.info("  screen draw {} from #{}: same place, drawn as the tick has it", i, pair[i]);
          }
          continue;
        }
      }
      // Its neighbours in the draw order tell the same: a piece near it that the previous tick
      // had a glyph like but that paired with nothing moved too far to pair, and the tiles of
      // the box it belongs to are aliased the same way. A save slot bar sliding 50 units a
      // tick (title, tick 4856, the previous tick's draws 282 places earlier in the order)
      // paired its 32-unit body tiles 14 units one way and its 64-unit edge tiles 18 the
      // other, while its end pieces were drawn where the tick has them. The stray must have
      // a previous draw of its glyph that nothing took, within four jumps of it: a slot box new
      // at the top of a scrolling list (title, tick 5223) is no stray, every previous tile of
      // its look having paired, and counting it dropped the portraits beside it in the order
      // while their faces (one of a kind) slid, a face half way inside a frame where the tick
      // has it.
      bool strayNear = false;
      for (ptrdiff_t k = static_cast<ptrdiff_t>(i) - 8; k <= static_cast<ptrdiff_t>(i) + 8 && !strayNear; ++k) {
        if (k < 0 || k >= static_cast<ptrdiff_t>(n) || k == static_cast<ptrdiff_t>(i) || pair[k] >= 0 ||
            sDraws[k].view >= 0) {
          continue;
        }
        const auto it = unusedBefore.find(glyph(sDraws[k]));
        if (it == unusedBefore.end()) {
          continue;
        }
        for (const u32 j : it->second) {
          strayNear = strayNear || draw_distance2(sPrevDraws[j], sDraws[k]) <= strayReach2;
        }
      }
      if (strayNear) {
        keep[i] = -1;
        if (sTunables.debug >= 3.f) {
          Log.info("  screen draw {} from #{}: stray near, drawn as the tick has it", i, pair[i]);
        }
        continue;
      }
      std::array<float, 3> d;
      moved(i, d);
      bool together = false;
      for (const ptrdiff_t step : {-1, 1}) {
        const ptrdiff_t k = static_cast<ptrdiff_t>(i) + step;
        if (k < 0 || k >= static_cast<ptrdiff_t>(n) || pair[k] < 0 || sDraws[k].view >= 0 ||
            pair[k] != pair[i] + step) {
          continue;
        }
        std::array<float, 3> e;
        moved(static_cast<size_t>(k), e);
        together = together || (std::abs(e[0] - d[0]) <= 0.5f && std::abs(e[1] - d[1]) <= 0.5f &&
                                 std::abs(e[2] - d[2]) <= 0.5f);
      }
      if (!together) {
        keep[i] = -1;
        if (sTunables.debug >= 3.f) {
          Log.info("  screen draw {} from #{}: alone, drawn as the tick has it", i, pair[i]);
        }
      }
    }
    // Pieces drawn on top of each other (a portrait's face, frame and shadow) move as one: when
    // one is drawn where the tick has it, so are the others at its place beside it in the order,
    // or the picture between ticks shows a face half way inside a frame that has arrived.
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t i = 0; i < n; ++i) {
        if (pair[i] < 0 || keep[i] >= 0 || sDraws[i].view >= 0) {
          continue;
        }
        for (size_t k = i >= 2 ? i - 2 : 0; k <= i + 2 && k < n; ++k) {
          if (k != i && keep[k] >= 0 && sDraws[k].view < 0 &&
              draw_distance2(sDraws[k], sDraws[i]) <= 4.f * 4.f &&
              sPrevDraws[keep[k]].posHash != sDraws[k].posHash) {
            keep[k] = -1;
            changed = true;
          }
        }
      }
    }
    pair = std::move(keep);
  }
  sScreenMoves.assign(n, {std::nanf(""), std::nanf("")});
  for (size_t i = 0; i < n; ++i) {
    if (pair[i] >= 0 && sDraws[i].view < 0 && sPrevDraws[pair[i]].view < 0) {
      const auto& a = sPrevDraws[pair[i]].centroid;
      const auto& b = sDraws[i].centroid;
      sScreenMoves[i] = {b[0] - a[0], b[1] - a[1]};
    }
  }
  // Alike draws at one place that sample other textures (a fountain's jet: sheets of one
  // shape and place, each layer its own texture, Nasrad, session 30, tick 5131) tie on every
  // distance, and the order of the passes above can pair each with the other layer's: the
  // picture between ticks then bent each sheet half way to the other's shape. Two pairs whose
  // textures crossed (one A to B, the other B to A) swap partners when that costs no distance.
  u32 texSwapped = 0;
  if (sTunables.texSwap != 0.f) {
    absl::flat_hash_map<std::pair<u64, u64>, std::vector<u32>> crossed; // (previous, this) textures
    for (u32 i = 0; i < n; ++i) {
      if (pair[i] >= 0 && !byItem[i] && sPrevDraws[pair[i]].texHash != sDraws[i].texHash) {
        crossed[{sPrevDraws[pair[i]].texHash, sDraws[i].texHash}].push_back(i);
      }
    }
    const auto cost = [&near2](size_t j, size_t i) { return near2(sPrevDraws[j], sDraws[i]); };
    for (u32 i = 0; i < n; ++i) {
      if (pair[i] < 0 || byItem[i] || sPrevDraws[pair[i]].texHash == sDraws[i].texHash) {
        continue;
      }
      const auto j = static_cast<size_t>(pair[i]);
      const auto it = crossed.find({sDraws[i].texHash, sPrevDraws[j].texHash});
      if (it == crossed.end()) {
        continue;
      }
      const auto& ri = sDraws[i];
      s32 best = -1;
      float bestCost = 0.f;
      for (const u32 k : it->second) {
        if (pair[k] < 0 || shape(sDraws[k].key) != shape(ri.key)) {
          continue;
        }
        const auto l = static_cast<size_t>(pair[k]);
        // Still crossed: l samples this draw's textures, and j k's.
        if (sPrevDraws[l].texHash != ri.texHash || sPrevDraws[j].texHash != sDraws[k].texHash) {
          continue;
        }
        const float now = cost(j, i) + cost(l, k);
        const float swapped = cost(l, i) + cost(j, k);
        const float slack = 1e-4f * (ri.radius * ri.radius + sDraws[k].radius * sDraws[k].radius) + 1e-6f;
        if (swapped <= now + slack && close(sPrevDraws[l], ri) && may_pair(sPrevDraws[l], ri) &&
            may_pair(sPrevDraws[j], sDraws[k]) &&
            close(sPrevDraws[j], sDraws[k]) && (best < 0 || swapped - now < bestCost)) {
          best = static_cast<s32>(k);
          bestCost = swapped - now;
        }
      }
      if (best >= 0) {
        const s32 l = pair[best];
        pair[best] = static_cast<s32>(j);
        pair[i] = l;
        ++texSwapped;
      }
    }
  }
  if (sTunables.debug != 0.f && texSwapped != 0) {
    Log.info("  {} pairs of draws swapped partners for their textures", texSwapped);
  }
  // Last, the draws the game says are a piece of one thing (aurora_replay_name): each pairs with the same
  // piece of that thing in the previous tick, or, when the thing was not there, with nothing. No order and
  // no distance tells alike pieces apart: puffs, rings and lights come and go in the middle of a list, pass
  // each other in depth, and the wedges of a glow that spins each lie nearer their neighbour's last place
  // than their own (session 37, ticks 43698 and 43745). A thing whose pieces are not the ones it had, or
  // whose name was said twice, keeps the pairs found above, as every draw with no name does; none of those
  // passes sees a name, so naming one thing changes no other's pair.
  const std::vector<s32> unnamed = pair; // what the cut test judges by
  settle_split_items(splitItems, pair);
  if (sItemsOn && sTunables.itemTwins != 0.f) {
    absl::flat_hash_map<u32, u32> found; // by item: how many of its draws have a partner
    for (size_t i = 0; i < n; ++i) {
      found[sDraws[i].item] += pair[i] >= 0;
    }
    const auto on_view = [](const DrawRecord& r) {
      return r.item != 0 && r.view >= 0 && r.identity && r.posCount == 3;
    };
    std::vector<u32> left;
    for (u32 i = 0; i < n; ++i) {
      if (pair[i] < 0 && !sDraws[i].additive && on_view(sDraws[i]) && found[sDraws[i].item] != 0) {
        left.push_back(i);
      }
    }
    if (!left.empty()) {
      IndexGroups<Still> paired;
      paired.build(static_cast<u32>(n), [](u32 i) { return Still{sDraws[i].key, sDraws[i].posHash}; });
      absl::flat_hash_set<s32> shared;        // the last tick's draws two of this one's go from
      std::vector<std::pair<u32, s32>> twins; // given at the end: a twin is of a draw with a partner of its own
      for (const u32 i : left) {
        for (const u32 k : paired.find(Still{sDraws[i].key, sDraws[i].posHash})) {
          if (pair[k] >= 0 && on_view(sDraws[k]) && sDraws[k].item == sDraws[i].item &&
              sDraws[k].view == sDraws[i].view && may_pair(sPrevDraws[pair[k]], sDraws[i]) &&
              shared.insert(pair[k]).second) {
            twins.emplace_back(i, pair[k]);
            break;
          }
        }
      }
      for (const auto& [i, j] : twins) {
        pair[i] = j;
      }
    }
  }
  if (sTunables.byName != 0.f) {
    const auto now = named_draws(sDraws);
    if (!now.empty()) {
      const auto before = named_draws(sPrevDraws);
      for (const auto& [name, every] : now) {
        const auto was = before.find(name);
        const bool slides = std::any_of(every.begin(), every.end(), [](u32 i) { return sDraws[i].slides; });
        if (every.empty() || (was != before.end() && (was->second.empty() || (!slides && was->second.size() != every.size())))) {
          continue; // said twice, or now or then
        }
        if (sItemsOn && sDraws[every.front()].item != 0) {
          continue; // the caller's scene has said which thing it is; crossed=1 counts where the two differ
        }
        if (was == before.end()) {
          for (const u32 i : every) {
            pair[i] = -1;
          }
          continue;
        }
        std::vector<u32> then = was->second;
        std::vector<u32> list = every;
        if (slides) {
          // A row that pieces join and leave: those that were there, by their numbers. The rest are new.
          list.clear();
          then.clear();
          for (size_t k = 0, l = 0; k < every.size(); ++k) {
            const u32 part = sDraws[every[k]].namePart;
            while (l < was->second.size() && sPrevDraws[was->second[l]].namePart < part) {
              ++l;
            }
            if (l < was->second.size() && sPrevDraws[was->second[l]].namePart == part) {
              list.push_back(every[k]);
              then.push_back(was->second[l]);
            } else {
              pair[every[k]] = -1;
            }
          }
        }
        const auto same_piece = [&](size_t k) {
          const auto& p = sPrevDraws[then[k]];
          const auto& r = sDraws[list[k]];
          return p.namePart == r.namePart && shape(p.key) == shape(r.key) && p.stages == r.stages && p.additive == r.additive;
        };
        bool same = true;
        for (size_t k = 0; k < list.size() && same; ++k) {
          same = same_piece(k);
        }
        if (!same) {
          continue;
        }
        // Whole or not at all, by most of its pieces: one left where the tick has it would hang apart from the
        // rest. Against it count a piece too far from its last place, and one whose own pair was found to have
        // turned round.
        size_t good = 0;
        for (size_t k = 0; k < list.size(); ++k) {
          const u32 i = list[k];
          const bool turned = beforeTurns[i] == static_cast<s32>(then[k]) && unnamed[i] < 0;
          good += !turned && close(sPrevDraws[then[k]], sDraws[i]);
        }
        for (size_t k = 0; k < list.size(); ++k) {
          pair[list[k]] = good * 2 >= list.size() ? static_cast<s32>(then[k]) : -1;
        }
      }
    }
  }
  if (sTunables.crossed != 0.f) {
    u32 named = 0;
    u32 wrong = 0;
    const auto now = named_draws(sDraws);
    const auto before = named_draws(sPrevDraws);
    for (const auto& [name, list] : now) {
      const auto was = before.find(name);
      if (was != before.end() && was->second.size() != list.size()) {
        continue; // said twice then, or its pieces changed: paired as unnamed draws are
      }
      named += static_cast<u32>(list.size());
      for (const u32 i : list) {
        wrong += pair[i] >= 0 && (sPrevDraws[pair[i]].name != name || sPrevDraws[pair[i]].namePart != sDraws[i].namePart);
      }
    }
    Log.info("named draws: {} of {} paired with another thing's", wrong, named);
    // A caller with a scene knows most of its things by their items, and few by name. A line of their own: they are
    // many, and paired by the item, so none being wrong says little. How many found their item's own draw says whether
    // the scene still tells them apart.
    if (sItemsOn) {
      u32 inItem = 0;
      u32 byItem = 0;
      u32 crossed = 0;
      for (size_t i = 0; i < n; ++i) {
        const auto& r = sDraws[i];
        if (r.item == 0 || r.view < 0) {
          continue;
        }
        ++inItem;
        if (pair[i] >= 0) {
          const bool agree = items_agree(sPrevDraws[pair[i]], r);
          byItem += agree;
          crossed += !agree;
        }
      }
      Log.info("item draws: {} of {} paired with another item's, {} with their own", crossed, inItem, byItem);
    }
  }
  grow_new_pieces(pair);
  u32 drawsMatched = 0;
  u32 drawsRigid = 0;
  u32 uvCounts[5] = {};
  u32 stepAdditive = 0;
  // Light laid over the whole picture (a flash) is one quad on the same corners each time. When a second begins while
  // the first still fades, the picture half way had the first half faded and the second in full, brighter than either
  // tick (Rain of Swords, moves 0,1,4,5, tick 30956: 110, then 73 and 57 more, and 148 between). So where the number
  // of them on one place changes, those that are there in both ticks are drawn as the tick has them.
  if (sTunables.overlays != 0.f) {
    const auto overlay = [](const DrawRecord& d) { return d.additive && d.view < 0 && d.nearPlane == 0.f && d.clrCount != 0; };
    absl::flat_hash_map<u64, s32> more; // by place: how many more there are than the tick before
    for (const auto& d : sDraws) {
      if (overlay(d)) {
        ++more[d.posHash];
      }
    }
    if (!more.empty()) {
      for (const auto& d : sPrevDraws) {
        if (const auto it = overlay(d) ? more.find(d.posHash) : more.end(); it != more.end()) {
          --it->second;
        }
      }
      for (size_t i = 0; i < n; ++i) {
        const auto& r = sDraws[i];
        if (pair[i] >= 0 && overlay(r) && more[r.posHash] != 0 && sPrevDraws[pair[i]].posHash == r.posHash) {
          pair[i] = -1;
        }
      }
    }
  }
  // A body that is held goes with the half-way camera, as what it stands on does.
  if (!turnedItems.empty()) {
    const auto back = camera_back(moves);
    for (size_t i = 0; i < n; ++i) {
      const auto& r = sDraws[i];
      if (pair[i] >= 0 || r.pose >= 0 || !r.identity || r.posCount != 3 || r.view < 0 ||
          static_cast<size_t>(r.view) >= back.size() || !back[r.view]) {
        continue;
      }
      if (const TurnedItem* held = held_as(turnedItems, r.item); held != nullptr) {
        pair[i] = stood_still(r, back_with(*held, r.view, *back[r.view]));
      }
    }
  }
  carry_new_items(pair, moves);
  // Each pair's fits write only its own record, so they are found in chunks on the workers;
  // each view's camera screw first (camera_screw would work it out at its first use).
  std::vector<CameraScrew> screws(moves.size());
  for (size_t v = 0; v < moves.size(); ++v) {
    if (moves[v]) {
      screws[v] = screw_of(*moves[v]);
    }
  }
  struct FitCounts {
    u32 matched = 0;
    u32 rigid = 0;
    u32 uv[5] = {};
    u32 stepAdditive = 0;
  };
  constexpr size_t FitGrain = 256;
  std::vector<FitCounts> fitCounts((n + FitGrain - 1) / FitGrain);
  sWorkers.run(n, FitGrain, [&](size_t begin, size_t end) {
    auto& counts = fitCounts[begin / FitGrain];
    for (size_t i = begin; i < end; ++i) {
      auto& r = sDraws[i];
      r.match = pair[i];
      counts.matched += pair[i] >= 0;
      r.lens = LensClear;
      if (pair[i] >= 0) {
        r.lens = lens_hold(r, sPrevDraws[pair[i]]);
        if (r.lens == LensClear) {
          r.lens = puff_hold(r, sPrevDraws[pair[i]], sTunables.lensPuff);
        }
        fit_rigid(r, sPrevDraws[pair[i]]);
        if (r.view >= 0 && static_cast<size_t>(r.view) < moves.size() && moves[r.view]) {
          camera_screw(r, sPrevDraws[pair[i]], *moves[r.view], screws[r.view], stillPair[i] == pair[i]);
        }
        counts.rigid += r.rigid;
        r.uvMode = uv_mode(r, sPrevDraws[pair[i]]);
        ++counts.uv[r.uvMode];
        counts.stepAdditive += (r.uvMode == UvStepped || r.uvMode == UvSwapped) && r.additive;
      } else {
        r.rigid = false;
        r.uvMode = UvSame;
      }
    }
  });
  for (const auto& counts : fitCounts) {
    drawsMatched += counts.matched;
    drawsRigid += counts.rigid;
    for (int k = 0; k < 5; ++k) {
      uvCounts[k] += counts.uv[k];
    }
    stepAdditive += counts.stepAdditive;
  }
  sStats.drawsRigid = drawsRigid;
  sStats.drawsUvMoved = uvCounts[UvMoved];
  sStats.drawsUvStepped = uvCounts[UvStepped];
  sStats.drawsTexSwapped = uvCounts[UvSwapped];
  sStats.drawsStepAdditive = stepAdditive;
  if (sTunables.debug != 0.f) {
    u32 shown = 0;
    for (size_t i = 0; i < n && shown < 12; ++i) {
      const auto& r = sDraws[i];
      if (r.match < 0 || r.uvMode == UvSame) {
        continue;
      }
      const auto& p = sPrevDraws[r.match];
      ++shown;
      Log.info("  uv draw {} (prev {}): mode {} fmt {} prim {:#x} n {} uvs {} stages {} additive {} tex {} -> {} "
               "centre {:.2f},{:.2f},{:.2f} r {:.3f} still {}",
               i, r.match, r.uvMode, r.key.fmt, r.key.prim, r.key.vtxCount, r.uvCount, r.stages, r.additive, p.tex0,
               r.tex0, r.centroid[0], r.centroid[1], r.centroid[2], r.radius, r.posHash == p.posHash);
    }
  }
  if (sTunables.debug >= 3.f) {
    // debug=3: every draw and its partner, to compare pairings.
    for (size_t i = 0; i < n; ++i) {
      const auto& r = sDraws[i];
      const auto* p = r.match >= 0 ? &sPrevDraws[r.match] : nullptr;
      // The largest move of a vertex less the centre's: a pair whose vertices moved much
      // further than its centre is drawn twisted between ticks.
      float vmax = 0.f;
      if (p != nullptr && p->posCount == r.posCount) {
        const float dc[3] = {r.centroid[0] - p->centroid[0], r.centroid[1] - p->centroid[1],
                             r.centroid[2] - p->centroid[2]};
        for (u32 v = 0; v < r.key.vtxCount; ++v) {
          float d2 = 0.f;
          for (u32 c = 0; c < r.posCount; ++c) {
            const float d = sPositions[r.first + v * 3 + c] - sPrevPositions[p->first + v * 3 + c] - dc[c];
            d2 += d * d;
          }
          vmax = std::max(vmax, std::sqrt(d2));
        }
      }
      Log.info("  draw {}: n {} uv {:x} view {} at {:.1f},{:.1f},{:.1f} from #{} at {:.1f},{:.1f},{:.1f} uv {:x} r {:.1f} "
               "vmax {:.2f} id {} item {} from {} (was {})", i, r.key.vtxCount, r.key.uvHash & 0xFFFFFF, r.view, r.centroid[0], r.centroid[1],
               r.centroid[2], r.match, p ? p->centroid[0] : 0.f, p ? p->centroid[1] : 0.f, p ? p->centroid[2] : 0.f,
               p ? p->key.uvHash & 0xFFFFFF : 0, r.radius, vmax, r.identity, r.item, p ? p->item : 0, previous_item(r.item));
    }
  }
  sStillPaired = stillPaired;
  sStats.draws = static_cast<u32>(n);
  // Pairs near only with the camera's move out count as too far for the cut test, as before.
  // Not while the camera is kept apart: its move is not the scene's, however far it went.
  // It goes by the pairs found without names: a cut is a cut whether or not the game names things.
  // A surface's rows that moved far together say nothing of the camera, either way.
  u32 farAsDrawn = 0;
  drawsMatched = 0;
  for (size_t i = 0; i < n; ++i) {
    drawsMatched += unnamed[i] >= 0;
    if (!sCameraApart && unnamed[i] >= 0 && !draw_close_enough(sPrevDraws[unnamed[i]], sDraws[i])) {
      if (inSheet[i] != 0) {
        --drawsMatched;
        continue;
      }
      ++farAsDrawn;
    }
  }
  drawsMatched -= farAsDrawn;
  drawsRejected += farAsDrawn;
  sStats.drawsMatched = drawsMatched;
  sStats.drawsRejected = drawsRejected;
  // Draws that did not move say nothing about a cut (the HUD stays put across one): the cut
  // test counts the others.
  matched += drawsMatched - stillPaired;
  rejected += drawsRejected;
}

// camera=1 or aurora_replay_camera_apart, when the tick closes: its records' matrices and its
// position draws' positions under a view taken into world space (by the inverse of their view),
// for its own pictures and the next tick's; and the pairs that both have world versions, while the two ticks'
// views pair (as many in each, in order), blend there: their turns and rigid fits are worked
// out again from the world versions.
void prepare_world() noexcept {
  sWorldRecords.clear();
  sWorldPositions.clear();
  if ((sTunables.camera == 0.f && !sCameraApart) || sRelViews.empty()) {
    return;
  }
  const bool paired = sViews.size() == sPrevViews.size() && sPrevHasAnchor;
  // The previous tick's world data was kept relative to its own anchor: move it to this one's.
  float shift[3] = {};
  for (int c = 0; c < 3; ++c) {
    shift[c] = static_cast<float>(sPrevAnchor[c] - sAnchor[c]);
  }
  if (paired) {
    for (auto& w : sPrevWorldRecords) {
      if (!w.valid) {
        continue;
      }
      for (auto& m : w.pos) {
        m.m0.m[3] += shift[0];
        m.m1.m[3] += shift[1];
        m.m2.m[3] += shift[2];
      }
    }
    if (sPrevWorldPositions.size() == sPrevPositions.size()) {
      for (const auto& d : sPrevDraws) {
        if (!d.inWorld) {
          continue;
        }
        for (u32 v = 0; v < d.key.vtxCount; ++v) {
          for (int c = 0; c < 3; ++c) {
            sPrevWorldPositions[d.first + v * 3 + c] += shift[c];
          }
        }
      }
    }
  }
  // Records: only those whose positions are the model's own (indexed arrays). A draw with its
  // positions in the stream was moved by the CPU, already under the view: its positions carry
  // its motion, and its matrix (the identity, mostly) is not where it is.
  sWorldRecords.resize(sCurrent.size());
  for (size_t i = 0; i < sCurrent.size(); ++i) {
    auto& r = sCurrent[i];
    r.world = false;
    if (r.view < 0 || !sRelInvertible[r.view] || r.key.posDesc == GX_DIRECT) {
      continue;
    }
    auto& w = sWorldRecords[i];
    w.valid = true;
    for (u32 k = 0; k < MaxPnMtx; ++k) {
      w.pos[k] = compose(sRelInverses[r.view], r.m.pos[k]);
      w.nrm[k] = compose(sRelInverses[r.view], r.m.nrm[k], true);
    }
    if (paired && r.match >= 0 && static_cast<size_t>(r.match) < sPrevWorldRecords.size() &&
        sPrevWorldRecords[r.match].valid) {
      const auto& p = sPrevWorldRecords[r.match];
      r.world = true;
      for (u32 k = 0; k < MaxPnMtx; ++k) {
        sTurns[i][k] = prepare_turn(p.pos[k], w.pos[k]);
        sTurns[i][MaxPnMtx + k] = prepare_turn(p.nrm[k], w.nrm[k]);
      }
    }
  }
  // Position draws: those drawn with the identity, whose positions are in view space.
  sWorldPositions = sPositions;
  for (auto& d : sDraws) {
    d.inWorld = false;
    d.world = false;
    if (d.view < 0 || !sRelInvertible[d.view] || d.posCount != 3 || !d.identity) {
      continue;
    }
    for (u32 v = 0; v < d.key.vtxCount; ++v) {
      transform_point(sRelInverses[d.view], &sPositions[d.first + v * 3], &sWorldPositions[d.first + v * 3]);
    }
    d.inWorld = true;
  }
  if (!paired || sPrevWorldPositions.size() != sPrevPositions.size()) {
    return;
  }
  // The rigid fits again, from the world positions: swap them in where fit_rigid reads.
  std::swap(sPositions, sWorldPositions);
  std::swap(sPrevPositions, sPrevWorldPositions);
  for (auto& d : sDraws) {
    if (d.inWorld && d.match >= 0 && sPrevDraws[d.match].inWorld) {
      d.world = true;
      fit_rigid(d, sPrevDraws[d.match]);
    }
  }
  std::swap(sPositions, sWorldPositions);
  std::swap(sPrevPositions, sPrevWorldPositions);
}

// Whether a draw's vertices have this tick's own turn in its pose although the draw turned a good way
// since the last tick: the caller held it, as nothing said which way round it went (a node whose keys
// are half a turn apart). `then` is null for a draw without a pair, whose turn is not known.
bool turn_held(const float* then, const float* half, const float* now, u32 n) noexcept {
  float ca[3] = {};
  float cm[3] = {};
  float cb[3] = {};
  for (u32 v = 0; v < n * 3; ++v) {
    ca[v % 3] += then != nullptr ? then[v] / static_cast<float>(n) : 0.f;
    cm[v % 3] += half[v] / static_cast<float>(n);
    cb[v % 3] += now[v] / static_cast<float>(n);
  }
  float size = 0.f;
  float strayed = 0.f;
  float turned = 0.f;
  for (u32 v = 0; v < n * 3; ++v) {
    const u32 c = v % 3;
    const float b = now[v] - cb[c];
    const float m = half[v] - cm[c] - b;
    const float a = then != nullptr ? then[v] - ca[c] - b : 0.f;
    size += b * b;
    strayed += m * m;
    turned += a * a;
  }
  // The pose within a fiftieth of the draw's size; the last tick half its size away or more (some 30 degrees).
  return strayed <= 0.0004f * size && (then == nullptr || turned >= 0.25f * size);
}

// Whether the pictures take a draw straight from its pose to the tick, by those two places alone. The
// curve through the last tick's vertices as well would fold a draw over that turned end for end.
bool goes_onward(const DrawRecord& d, const PoseDraw& pose) noexcept {
  return pose.placed && d.posCount == 3 && d.key.vtxCount > 1 && d.key.vtxCount == pose.vtxCount &&
         turn_held(d.match >= 0 ? &sPrevPositions[sPrevDraws[d.match].first] : nullptr, &sPosePositions[pose.first],
                   &sPositions[d.first], d.key.vtxCount);
}

// Takes the draws of posed items that have neither a partner nor a pose with their items: half way they stand where the
// item's own move has them, in the tick's shape. `through`: the items whose draws go through their poses. Aika came
// into the picture as the camera swung (the opening, tick 22124): the last tick drew 175 of her 372 pieces, 183 more
// went through her pose, and the 14 left, two rings and a strap, hung in the air where the tick has them.
u32 go_along(const absl::flat_hash_set<u32>& through) noexcept {
  if (sCameraApart || sTunables.camera != 0.f) {
    return 0;
  }
  absl::flat_hash_map<u32, Affine> back; // by item: where it stood, were it to go on as from half way
  for (const auto& pose : sItemPoses) {
    if (pose.valid && through.contains(pose.item)) {
      back.try_emplace(pose.item, compose(pose.viewed, pose.viewed));
    }
  }
  u32 taken = 0;
  for (auto& d : sDraws) {
    if (d.match >= 0 || d.pose >= 0 || !d.solid || !d.identity || d.posCount != 3 || d.view < 0) {
      continue;
    }
    const auto it = back.find(d.item);
    if (it == back.end()) {
      continue;
    }
    d.match = stood_still(d, it->second);
    d.lens = lens_hold(d, sPrevDraws[d.match]);
    fit_rigid(d, sPrevDraws[d.match]);
    ++taken;
  }
  return taken;
}

// The poses the pictures of this tick go through: where each posed item is half way between the
// ticks (its own place as an item blends, by its matrices in the two), and which draws and
// records keep theirs. Those of an item that is new, or was not placed in both ticks, are
// dropped, and so are those of a pair another item was given.
void prepare_poses() noexcept {
  sStats.posedDraws = 0;
  if (sPoseDraws.empty()) {
    return;
  }
  const bool worlds = !sRelViews.empty() && sPrevHasAnchor && sViews.size() == sPrevViews.size();
  for (auto& pose : sItemPoses) {
    const u32 at = pose.with != 0 ? pose.with : pose.item; // whose place it keeps
    const u32 was = sItemsOn ? previous_item(at) : 0;
    Affine back;
    if (sTunables.poses == 0.f || was == 0 || at >= sItemMatrices.size() || was >= sPrevItemMatrices.size() ||
        !sItemMatrices[at] || !sPrevItemMatrices[was] || !invert(*sItemMatrices[at], back)) {
      continue;
    }
    const Affine& cur = *sItemMatrices[at];
    const Affine& prev = *sPrevItemMatrices[was];
    pose.valid = true;
    pose.viewed = compose(blend_matrix(prev, cur, prepare_turn(prev, cur), 0.5f), back);
    Affine prevView;
    if (worlds && pose.view >= 0 && sRelInvertible[pose.view] &&
        invert(shift_view(sPrevViews[pose.view], sAnchor), prevView)) {
      const Affine a = compose(prevView, prev);
      const Affine b = compose(sRelInverses[pose.view], cur);
      if (invert(b, back)) {
        pose.world = compose(blend_matrix(a, b, prepare_turn(a, b), 0.5f), back);
      }
    }
  }
  const auto keeps = [](s32 pose, bool world, u32 item, u32 was) {
    const ItemPose& p = sItemPoses[sPoseDraws[pose].pose];
    return p.valid && p.item == item && was == previous_item(item) && (!world || p.world.has_value());
  };
  // A draw without a pair keeps a held pose when others of its item go through theirs: it went too
  // far for a pair by turning over. With poseFill it keeps any: the last tick may not have drawn it.
  absl::flat_hash_set<u32> through;
  for (const auto& d : sDraws) {
    if (d.pose >= 0 && d.match >= 0 && d.identity && keeps(d.pose, d.world, d.item, sPrevDraws[d.match].item)) {
      through.insert(d.item);
    }
  }
  const bool fill = sTunables.poseFill != 0.f;
  const u32 along = fill ? go_along(through) : 0;
  u32 alone = 0;
  for (auto& d : sDraws) {
    if (d.pose < 0) {
      continue;
    }
    auto& pose = sPoseDraws[d.pose];
    pose.onward = through.contains(d.item) && goes_onward(d, pose);
    if (fill && !pose.onward && d.match < 0 && through.contains(d.item) && d.identity && pose.placed &&
        d.posCount == 3 && d.key.vtxCount == pose.vtxCount) {
      pose.onward = true;
      ++alone;
    }
    if (d.match < 0 && pose.onward && keeps(d.pose, d.world, d.item, previous_item(d.item))) {
      ++sStats.posedDraws;
      continue;
    }
    if (d.match < 0 || !d.identity || !keeps(d.pose, d.world, d.item, sPrevDraws[d.match].item)) {
      d.pose = -1;
      continue;
    }
    d.rigid = false; // it goes through its pose, not along an arc
    ++sStats.posedDraws;
  }
  if ((sTunables.debug != 0.f || sTunables.cutLog != 0.f) && along + alone != 0) {
    Log.info("posefill: {} draws without a partner go with their items, {} more by their poses", along, alone);
  }
  for (auto& r : sCurrent) {
    if (r.pose >= 0 && (r.match < 0 || !keeps(r.pose, r.world, r.item, sPrevious[r.match].item))) {
      r.pose = -1;
    }
    sStats.posedDraws += r.pose >= 0;
  }
}

// A skinned model's strips share their seam vertices (each strip a draw of its own), and a
// strip that turned as a rigid body turns along its own arc between ticks while the strip
// beside it, bent another way, turns along another or blends straight: half way the shared
// vertices part and the seam opens, a dark or light crack for one picture (Fina's dress and
// arms, session 35's live battle, ticks 12383 and 12388; Vyse's sleeve, Nasrad, session 30,
// ticks 5032 and 5037). A straight blend keeps a vertex two strips share in both ticks in
// one place, so wherever two strips' half-way places for such a vertex differ, the rigid
// ones among them blend straight, until every seam agrees. Strips that turned together (a
// rigid model in several strips) agree and keep the arc.
void settle_seams() noexcept {
  if (sTunables.seams == 0.f) {
    return;
  }
  const bool cameraBlend = sCameraBlend;
  const auto arrays = [cameraBlend](const DrawRecord& d) {
    const bool world = d.world && cameraBlend;
    return std::pair<const std::vector<float>*, const std::vector<float>*>{
        world ? &sPrevWorldPositions : &sPrevPositions, world ? &sWorldPositions : &sPositions};
  };
  // Where a draw puts its vertex v half way, as the blend does; a rigid draw's two turns (the
  // whole and half of it), built once a draw.
  struct Turns {
    M3 full;
    M3 part;
  };
  const auto turns_of = [](const DrawRecord& d) {
    return d.rigid ? Turns{axis_angle(d.axis, d.angle), axis_angle(d.axis, d.angle * 0.5f)} : Turns{};
  };
  const auto half_way = [&arrays](const DrawRecord& d, const Turns& turns, u32 v, float out[3]) {
    const DrawRecord& p = sPrevDraws[d.match];
    const auto [prevPositions, curPositions] = arrays(d);
    const float* a = &(*prevPositions)[p.first + v * 3];
    const float* b = &(*curPositions)[d.first + v * 3];
    if (!d.rigid) {
      for (int c = 0; c < 3; ++c) {
        out[c] = 0.5f * (a[c] + b[c]);
      }
      return;
    }
    const float rel[3] = {a[0] - d.pivot[0], a[1] - d.pivot[1], a[2] - d.pivot[2]};
    float turned[3];
    float partly[3];
    apply(turns.full, rel, turned);
    apply(turns.part, rel, partly);
    for (int c = 0; c < 3; ++c) {
      const float fit = turned[c] + d.pivot[c] + d.slide * d.axis[c];
      out[c] = partly[c] + d.pivot[c] + 0.5f * d.slide * d.axis[c] + 0.5f * (b[c] - fit);
    }
  };
  // Vertices two strips share: within Near of each other in both ticks (each strip is skinned
  // on its own, so a seam's copies agree only to rounding), found through a grid of Near.
  //
  // Vertices with the same place in both ticks and the same half-way place are one Spot, and
  // seams are looked for between spots: two vertices of one spot cannot part, and every vertex
  // of a spot answers alike against another's. Pairing the vertices themselves grows with the
  // square of how many share a place. After session 37's first ship battle (tick 47616 on),
  // thousands of sprites shrunk to nothing stand at one point, 11,434 vertices in one cell at
  // 37 spots: 62 million pairs, 1 GB, and seconds a tick.
  constexpr float Near = 2e-3f;
  const auto cell = [](const float* x) {
    return std::array<s32, 3>{static_cast<s32>(std::floor(x[0] / Near)), static_cast<s32>(std::floor(x[1] / Near)),
                              static_cast<s32>(std::floor(x[2] / Near))};
  };
  struct Spot {
    std::array<float, 3> prev;
    std::array<float, 3> cur;
    std::array<float, 3> turned;   // half way, for its draws that are rigid
    std::array<float, 3> straight; // half way, for those that blend straight
    bool rigid;                    // its draws were rigid to begin with (else turned is straight)
    s32 nextInCell;
    s32 firstMember;
    s32 lastMember;
    std::array<s32, 3> cell; // of Near
  };
  // A draw of a spot (once each, in draw order), with its first vertex there.
  struct Member {
    u32 draw;
    u32 vertex;
    s32 next;
  };
  // Only a rigid draw can part a seam: with none, there is nothing to settle, and the grid of
  // every vertex (a hash map entry for each) is not built.
  const auto seamed = [](const DrawRecord& d) { return d.match >= 0 && d.identity && d.posCount == 3 && d.view >= 0; };
  if (std::none_of(sDraws.begin(), sDraws.end(), [&](const DrawRecord& d) { return seamed(d) && d.rigid; })) {
    return;
  }
  // A seam is two spots within Near of each other now, one of them a rigid draw's: a draw
  // with no vertex near any rigid draw's is in none. When rigid draws are at most half the
  // draws, a draw whose box (where its vertices are now) misses every rigid draw's, widened by
  // a cell either side and a margin for cell() rounding at large coordinates, is left out of
  // the grid. What is left keeps its order, so the seams found and the order they are settled
  // in are the same. (In the opening, a tick of 3,500 draws and 19,000 vertices had 155 rigid
  // draws: past 32 of them, every vertex went in.)
  struct Box {
    std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
    std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};
  };
  const auto box_of = [&arrays](const DrawRecord& d) {
    const float* b = &(*arrays(d).second)[d.first];
    Box box;
    for (u32 v = 0; v < d.key.vtxCount; ++v) {
      for (int c = 0; c < 3; ++c) {
        box.lo[c] = std::min(box.lo[c], b[v * 3 + c]);
        box.hi[c] = std::max(box.hi[c], b[v * 3 + c]);
      }
    }
    return box;
  };
  const auto overlaps = [](const Box& x, const Box& y) {
    return !(x.hi[0] < y.lo[0] || x.lo[0] > y.hi[0] || x.hi[1] < y.lo[1] || x.lo[1] > y.hi[1] ||
             x.hi[2] < y.lo[2] || x.lo[2] > y.hi[2]);
  };
  constexpr size_t FewRigid = 32;
  std::vector<Box> rigidBoxes;
  size_t vertices = 0;
  size_t seamedDraws = 0;
  for (const auto& d : sDraws) {
    if (!seamed(d)) {
      continue;
    }
    vertices += d.key.vtxCount;
    ++seamedDraws;
    if (d.rigid) {
      Box box = box_of(d);
      for (int c = 0; c < 3; ++c) {
        const float margin = 3.f * Near + 1e-6f * std::max(std::abs(box.lo[c]), std::abs(box.hi[c]));
        box.lo[c] -= margin;
        box.hi[c] += margin;
      }
      rigidBoxes.push_back(box);
    }
  }
  const bool filter = rigidBoxes.size() <= FewRigid || rigidBoxes.size() * 2 <= seamedDraws;
  // Past a few rigid boxes, a grid of them: cells about as wide as a typical box, each box in
  // the cells it touches (one touching more than Spread, or not finite, is tried with every
  // draw). Two boxes that overlap share a cell, as floor(x / side) never decreases with x, so a
  // draw meets every box it overlaps; overlaps() then decides as before.
  constexpr s64 Spread = 64;
  double side = 0.0;
  absl::flat_hash_map<std::array<s32, 3>, std::vector<u32>> boxGrid;
  std::vector<u32> everywhere;
  const auto cells_of = [&side](const Box& b, std::array<s32, 3>& lo, std::array<s32, 3>& hi) {
    s64 count = 1;
    for (int c = 0; c < 3; ++c) {
      const double l = std::floor(static_cast<double>(b.lo[c]) / side);
      const double h = std::floor(static_cast<double>(b.hi[c]) / side);
      if (!(l >= -1e9 && h <= 1e9 && l <= h)) {
        return false;
      }
      lo[c] = static_cast<s32>(l);
      hi[c] = static_cast<s32>(h);
      count *= static_cast<s64>(hi[c]) - lo[c] + 1;
      if (count > Spread) {
        return false;
      }
    }
    return true;
  };
  if (filter && rigidBoxes.size() > FewRigid) {
    std::vector<float> widths;
    widths.reserve(rigidBoxes.size());
    for (const auto& b : rigidBoxes) {
      widths.push_back(std::max({b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]}));
    }
    std::nth_element(widths.begin(), widths.begin() + static_cast<ptrdiff_t>(widths.size() / 2), widths.end());
    side = widths[widths.size() / 2];
    if (!(side > 0.0 && std::isfinite(side))) {
      side = 1.0;
    }
    for (u32 k = 0; k < rigidBoxes.size(); ++k) {
      std::array<s32, 3> lo;
      std::array<s32, 3> hi;
      if (!cells_of(rigidBoxes[k], lo, hi)) {
        everywhere.push_back(k);
        continue;
      }
      for (s32 x = lo[0]; x <= hi[0]; ++x) {
        for (s32 y = lo[1]; y <= hi[1]; ++y) {
          for (s32 z = lo[2]; z <= hi[2]; ++z) {
            boxGrid[std::array<s32, 3>{x, y, z}].push_back(k);
          }
        }
      }
    }
  }
  const auto near_rigid = [&](const DrawRecord& d) {
    const Box box = box_of(d);
    const auto hits = [&](u32 k) { return overlaps(box, rigidBoxes[k]); };
    std::array<s32, 3> lo;
    std::array<s32, 3> hi;
    if (rigidBoxes.size() <= FewRigid || !cells_of(box, lo, hi)) {
      return std::any_of(rigidBoxes.begin(), rigidBoxes.end(), [&](const Box& r) { return overlaps(box, r); });
    }
    if (std::any_of(everywhere.begin(), everywhere.end(), hits)) {
      return true;
    }
    for (s32 x = lo[0]; x <= hi[0]; ++x) {
      for (s32 y = lo[1]; y <= hi[1]; ++y) {
        for (s32 z = lo[2]; z <= hi[2]; ++z) {
          const auto it = boxGrid.find(std::array<s32, 3>{x, y, z});
          if (it != boxGrid.end() && std::any_of(it->second.begin(), it->second.end(), hits)) {
            return true;
          }
        }
      }
    }
    return false;
  };
  std::vector<Spot> spots;
  std::vector<Member> members;
  // The grid's cells are two of Near a side (a cell of Near, halved: floor(floor(x / Near) / 2)),
  // so a spot's neighbours within one cell of Near lie in two of its cells each way, eight in
  // all where cells of Near took 27 lookups.
  const auto pair_cell = [](const std::array<s32, 3>& c) { return std::array<s32, 3>{c[0] >> 1, c[1] >> 1, c[2] >> 1}; };
  // The pair cells filled, as bits of a 32 KB array by a hash of the cell: a rigid spot's
  // neighbour cells are mostly empty, and a clear bit answers for one without a lookup in the
  // grid. In the opening's busiest stretch seven lookups in eight find nothing, and the bits
  // answer for 97% of those; the grid's hash map was 7.5% of the game thread on an Odin 2
  // Portal there.
  constexpr u32 FilledBits = 1u << 18;
  static std::vector<u64> filled(FilledBits / 64);
  std::fill(filled.begin(), filled.end(), 0);
  const auto filled_bit = [](const std::array<s32, 3>& c) {
    u64 h = static_cast<u32>(c[0]) * 0x9E3779B97F4A7C15ull ^ static_cast<u32>(c[1]) * 0xC2B2AE3D27D4EB4Full ^
            static_cast<u32>(c[2]) * 0x165667B19E3779F9ull;
    return static_cast<u32>(h >> 46); // the top 18 bits
  };
  // The grid (pair cell -> its newest spot) in shards by the cell's hash, each built on a worker:
  // a shard goes through the vertices in draw order, as the one loop did, and makes its own
  // cells' spots, in the order the loop made them. On the deck of Alfonso's ship (tick 7000)
  // nearly every piece turns, and its 39,000 vertices all went in the grid on one thread.
  constexpr u32 Shards = 4;
  const u32 shardCount = std::bit_floor(static_cast<u32>(std::min<size_t>(Shards, sWorkers.threads() + 1)));
  const auto shard_of = [&filled_bit, shardCount](const std::array<s32, 3>& pc) { return filled_bit(pc) & (shardCount - 1); };
  struct Shard {
    absl::flat_hash_map<std::array<s32, 3>, s32> grid; // pair cell -> its newest spot (the shard's, then all's)
    std::vector<Spot> spots;                            // members are the shard's
    std::vector<u32> madeAt;                            // the place (vertex) each spot was made at
    std::vector<Member> members;
    std::vector<s32> number; // a spot's place in spots
    s32 firstMember = 0;     // where its members go in members
  };
  std::array<Shard, Shards> shards;
  const size_t drawCount = sDraws.size();
  std::vector<u8> inGrid(drawCount);
  sWorkers.run(drawCount, 256, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const auto& d = sDraws[i];
      inGrid[i] = seamed(d) && (!filter || d.rigid || near_rigid(d));
    }
  });
  std::vector<u32> firstPlace(drawCount + 1);
  for (size_t i = 0; i < drawCount; ++i) {
    firstPlace[i + 1] = firstPlace[i] + (inGrid[i] ? sDraws[i].key.vtxCount : 0);
  }
  const u32 places = firstPlace[drawCount];
  // Each vertex's half-way place, cell, shard and spot (the shard's), by its place.
  std::vector<std::array<float, 3>> halfWay(places);
  std::vector<std::array<s32, 3>> nearCell(places);
  std::vector<u8> shardOf(places);
  std::vector<u32> drawOf(places);
  sWorkers.run(drawCount, 64, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      if (!inGrid[i]) {
        continue;
      }
      const auto& d = sDraws[i];
      const auto* curPositions = arrays(d).second;
      const Turns turns = turns_of(d);
      for (u32 v = 0; v < d.key.vtxCount; ++v) {
        const u32 place = firstPlace[i] + v;
        drawOf[place] = static_cast<u32>(i);
        half_way(d, turns, v, halfWay[place].data());
        nearCell[place] = cell(&(*curPositions)[d.first + v * 3]);
        shardOf[place] = static_cast<u8>(shard_of(pair_cell(nearCell[place])));
      }
    }
  });
  sWorkers.run(shardCount, 1, [&](size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
      Shard& shard = shards[k];
      if (!filter) {
        shard.grid.reserve(places / shardCount);
      }
      for (u32 place = 0; place < places; ++place) {
        if (shardOf[place] != k) {
          continue;
        }
        const u32 i = drawOf[place];
        const u32 v = place - firstPlace[i];
        const auto& d = sDraws[i];
        const auto [prevPositions, curPositions] = arrays(d);
        const float* a = &(*prevPositions)[sPrevDraws[d.match].first + v * 3];
        const float* b = &(*curPositions)[d.first + v * 3];
        const std::array<float, 3>& turned = halfWay[place];
        const auto& near = nearCell[place];
        s32& first = shard.grid.try_emplace(pair_cell(near), -1).first->second;
        s32 at = first;
        for (; at >= 0; at = shard.spots[at].nextInCell) {
          const Spot& spot = shard.spots[at];
          if (spot.rigid == d.rigid && std::memcmp(spot.cur.data(), b, sizeof(spot.cur)) == 0 &&
              std::memcmp(spot.prev.data(), a, sizeof(spot.prev)) == 0 && spot.turned == turned) {
            break;
          }
        }
        if (at < 0) {
          at = static_cast<s32>(shard.spots.size());
          shard.spots.push_back({{a[0], a[1], a[2]},
                                 {b[0], b[1], b[2]},
                                 turned,
                                 {0.5f * (a[0] + b[0]), 0.5f * (a[1] + b[1]), 0.5f * (a[2] + b[2])},
                                 d.rigid,
                                 first,
                                 -1,
                                 -1,
                                 near});
          shard.madeAt.push_back(place);
          first = at;
        }
        Spot& spot = shard.spots[at];
        if (spot.lastMember < 0 || shard.members[spot.lastMember].draw != i) {
          const auto member = static_cast<s32>(shard.members.size());
          shard.members.push_back({i, v, -1});
          (spot.lastMember < 0 ? spot.firstMember : shard.members[spot.lastMember].next) = member;
          spot.lastMember = member;
        }
      }
      shard.number.resize(shard.spots.size());
    }
  });
  // The spots numbered as the one loop made them, in the order of the places they were made at
  // (each shard's in order), and their members put after one another, shard by shard.
  {
    std::array<size_t, Shards> next{};
    s32 count = 0;
    for (;;) {
      u32 best = shardCount;
      for (u32 k = 0; k < shardCount; ++k) {
        if (next[k] < shards[k].madeAt.size() &&
            (best == shardCount || shards[k].madeAt[next[k]] < shards[best].madeAt[next[best]])) {
          best = k;
        }
      }
      if (best == shardCount) {
        break;
      }
      shards[best].number[next[best]++] = count++;
    }
    spots.resize(static_cast<size_t>(count));
    s32 memberCount = 0;
    for (auto& shard : shards) {
      shard.firstMember = memberCount;
      memberCount += static_cast<s32>(shard.members.size());
    }
    members.resize(static_cast<size_t>(memberCount));
  }
  sWorkers.run(shardCount, 1, [&](size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
      const Shard& shard = shards[k];
      const auto member = [&shard](s32 m) { return m < 0 ? m : m + shard.firstMember; };
      for (size_t local = 0; local < shard.spots.size(); ++local) {
        Spot spot = shard.spots[local];
        if (spot.nextInCell >= 0) {
          spot.nextInCell = shard.number[spot.nextInCell];
        }
        spot.firstMember = member(spot.firstMember);
        spot.lastMember = member(spot.lastMember);
        spots[shard.number[local]] = spot;
      }
      for (size_t m = 0; m < shard.members.size(); ++m) {
        Member copy = shard.members[m];
        copy.next = member(copy.next);
        members[shard.firstMember + m] = copy;
      }
    }
  });
  for (const auto& spot : spots) {
    const u32 bit = filled_bit(pair_cell(spot.cell));
    filled[bit >> 6] |= 1ull << (bit & 63);
  }
  sWorkers.run(shardCount, 1, [&](size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
      for (auto& [pc, first] : shards[k].grid) {
        first = shards[k].number[first];
      }
    }
  });
  const auto gap = [](const std::array<float, 3>& x, const std::array<float, 3>& y) {
    return std::max({std::abs(x[0] - y[0]), std::abs(x[1] - y[1]), std::abs(x[2] - y[2])});
  };
  // Each two spots that are a seam, once, where one can part from the other: both turned, or
  // one turned and the other straight. Half way a seam's two copies must stay as close as they
  // are in either tick: a straight blend keeps them so, two different turns do not.
  struct Seam {
    u32 a;
    u32 b;
    bool turnedBoth;
    bool turnedA; // a turned, b straight
    bool turnedB; // b turned, a straight
  };
  std::vector<Seam> seams;
  // One spot's seams with their order as cells of Near found them: by the neighbour cell
  // (dx, dy, dz in turn), then newest spot first, as each cell's list runs. Spots are searched
  // on the workers in chunks, and the chunks' seams joined in spot order.
  constexpr size_t SpotGrain = 512;
  std::vector<std::vector<Seam>> seamsByChunk((spots.size() + SpotGrain - 1) / SpotGrain);
  sWorkers.run(spots.size(), SpotGrain, [&](size_t begin, size_t end) {
  auto& chunkSeams = seamsByChunk[begin / SpotGrain];
  std::vector<std::pair<u32, Seam>> found;
  for (u32 a = static_cast<u32>(begin); a < end; ++a) {
    const Spot& p = spots[a];
    if (!p.rigid) {
      continue;
    }
    const auto& at = p.cell;
    found.clear();
    for (s32 cx = (at[0] - 1) >> 1; cx <= (at[0] + 1) >> 1; ++cx) {
      for (s32 cy = (at[1] - 1) >> 1; cy <= (at[1] + 1) >> 1; ++cy) {
        for (s32 cz = (at[2] - 1) >> 1; cz <= (at[2] + 1) >> 1; ++cz) {
          const std::array<s32, 3> pc{cx, cy, cz};
          const u32 bit = filled_bit(pc);
          if (!(filled[bit >> 6] >> (bit & 63) & 1)) {
            continue;
          }
          const auto& grid = shards[shard_of(pc)].grid;
          const auto it = grid.find(pc);
          if (it == grid.end()) {
            continue;
          }
          for (s32 b = it->second; b >= 0; b = spots[b].nextInCell) {
            const Spot& q = spots[b];
            const s32 dx = q.cell[0] - at[0];
            const s32 dy = q.cell[1] - at[1];
            const s32 dz = q.cell[2] - at[2];
            if (dx < -1 || dx > 1 || dy < -1 || dy > 1 || dz < -1 || dz > 1) {
              continue; // in a pair cell searched, but not a cell of Near beside this one
            }
            if ((q.rigid && static_cast<u32>(b) < a) || gap(p.cur, q.cur) > Near || gap(p.prev, q.prev) > Near) {
              continue;
            }
            // Allowed: the copies' own gap in either tick, and a ten-thousandth of the distance
            // (about a tenth of a pixel at 1080 lines). A fixed tolerance (twice Near) let a sail
            // panel 3.5 units from the camera part its seam by 0.004, a pixel and a half at 1080
            // lines (the title intro's flyby, tick 1243).
            const float own = std::max(gap(p.prev, q.prev), gap(p.cur, q.cur));
            const auto parts = [&](const std::array<float, 3>& x, const std::array<float, 3>& y) {
              const float far = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
              return gap(x, y) > own + 1e-4f * far + 1e-6f;
            };
            const Seam seam{a, static_cast<u32>(b), q.rigid && parts(p.turned, q.turned), parts(p.turned, q.straight),
                            q.rigid && parts(p.straight, q.turned)};
            if (seam.turnedBoth || seam.turnedA || seam.turnedB) {
              found.emplace_back(static_cast<u32>((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)), seam);
            }
          }
        }
      }
    }
    std::sort(found.begin(), found.end(), [](const auto& x, const auto& y) {
      return x.first != y.first ? x.first < y.first : x.second.b > y.second.b;
    });
    for (const auto& f : found) {
      chunkSeams.push_back(f.second);
    }
  }
  });
  for (const auto& chunkSeams : seamsByChunk) {
    seams.insert(seams.end(), chunkSeams.begin(), chunkSeams.end());
  }
  u32 straightened = 0;
  const auto straighten = [&](const Member& at, const Member& other) {
    auto& d = sDraws[at.draw];
    if (sTunables.debug >= 3.f) {
      Log.info("  draw {} blended straight (n {}, turned {:.1f}deg, at {:.1f},{:.1f},{:.1f}): its vertex {} and draw "
               "{}'s {} part",
               at.draw, d.key.vtxCount, d.angle * 57.29578f, d.centroid[0], d.centroid[1], d.centroid[2], at.vertex,
               other.draw, other.vertex);
    }
    d.rigid = false;
    ++straightened;
  };
  // The rigid draws of one spot that part from a straight draw of the other (never a draw from
  // itself: a strip may cross its own seam).
  const auto straighten_against = [&](const Spot& turned, const Spot& straight) {
    std::array<const Member*, 2> still{};
    size_t count = 0;
    for (s32 m = straight.firstMember; m >= 0 && count < still.size(); m = members[m].next) {
      if (!sDraws[members[m].draw].rigid) {
        still[count++] = &members[m];
      }
    }
    if (count == 0) {
      return false;
    }
    bool any = false;
    for (s32 m = turned.firstMember; m >= 0; m = members[m].next) {
      const Member& at = members[m];
      if (!sDraws[at.draw].rigid) {
        continue;
      }
      const auto* other = still[0]->draw != at.draw ? still[0] : count > 1 ? still[1] : nullptr;
      if (other != nullptr) {
        straighten(at, *other);
        any = true;
      }
    }
    return any;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto& seam : seams) {
      const Spot& p = spots[seam.a];
      const Spot& q = spots[seam.b];
      if (seam.turnedBoth) {
        // Two by two, both of a pair blend straight; what one spot has left over is held
        // against the other's straight draws below.
        const auto rigid_from = [&members](s32 m) {
          while (m >= 0 && !sDraws[members[m].draw].rigid) {
            m = members[m].next;
          }
          return m;
        };
        s32 j = q.firstMember;
        for (s32 m = p.firstMember; m >= 0; m = members[m].next) {
          const Member& at = members[m];
          if (!sDraws[at.draw].rigid) {
            continue;
          }
          j = rigid_from(j);
          const s32 k = j >= 0 && members[j].draw == at.draw ? rigid_from(members[j].next) : j;
          if (k < 0) {
            continue;
          }
          straighten(at, members[k]);
          straighten(members[k], at);
          changed = true;
        }
      }
      if (seam.turnedA) {
        changed = straighten_against(p, q) || changed;
      }
      if (seam.turnedB) {
        changed = straighten_against(q, p) || changed;
      }
    }
  }
  sStats.drawsRigid -= std::min(sStats.drawsRigid, straightened);
  if (sTunables.debug != 0.f && straightened != 0) {
    Log.info("  {} rigid draws blended straight to keep their seams", straightened);
  }
}

// When the tick closes: its anchor (where the camera of its last view stands) and its views
// as seen from there, with their inverses. Views and world data are worked relative to the
// anchor so that the world map's large coordinates cost no precision: near the camera the
// numbers are small.
void prepare_views() noexcept {
  sRelViews.clear();
  sRelInverses.clear();
  sRelInvertible.clear();
  sHasAnchor = false;
  if (sViews.empty()) {
    return;
  }
  sAnchor = {};
  view_position(sViews.back(), sAnchor);
  sHasAnchor = true;
  for (const auto& view : sViews) {
    sRelViews.push_back(shift_view(view, sAnchor));
    Affine inverse;
    sRelInvertible.push_back(invert(sRelViews.back(), inverse));
    sRelInverses.push_back(inverse);
  }
}

// The records of each name in a tick, by their parts and then in the order they were first drawn with (the parts
// of a thing are sorted by depth, which changes); empty for a name that shared one with something else.
absl::flat_hash_map<u64, std::vector<u32>> named_records(const std::vector<Record>& records,
                                                         const std::vector<u64>& sharedNames) {
  absl::flat_hash_map<u64, std::vector<u32>> named;
  for (size_t i = 0; i < records.size(); ++i) {
    if (records[i].name != 0) {
      named[records[i].name].push_back(static_cast<u32>(i));
    }
  }
  for (auto& [name, list] : named) {
    std::stable_sort(list.begin(), list.end(), [&](u32 a, u32 b) { return records[a].namePart < records[b].namePart; });
  }
  for (const u64 name : sharedNames) {
    named[name].clear();
  }
  return named;
}

// A record without a name whose previous one a name has since claimed takes the nearest left of its key that nothing
// took and no name owns, whatever its textures (the name proved them no guide), or none. Drachma's Tackle (tick
// 39054): the orb in his hand, whose matrices several things share, had taken those of a sprite 19 units above it,
// and half way hung beside his head although every sprite round it was put right by its name.
// What the scene says is one item's keeps its item's pair.
template <typename NearEnough>
void rematch_unnamed(std::vector<bool>& taken, const NearEnough& nearEnough) {
  std::vector<u32> lost;
  const auto claimed = taken;
  for (size_t i = 0; i < sCurrent.size(); ++i) {
    const auto& r = sCurrent[i];
    if (r.match < 0 || (r.name != 0 && claimed[r.match])) {
      continue;
    }
    if (claimed[r.match] && !items_own(r)) {
      lost.push_back(static_cast<u32>(i));
    } else {
      taken[r.match] = true;
    }
  }
  for (const u32 i : lost) {
    auto& r = sCurrent[i];
    r.match = -1;
    float nearest = std::numeric_limits<float>::max();
    for (size_t k = 0; k < sPrevious.size(); ++k) {
      const auto& p = sPrevious[k];
      if (taken[k] || p.name != 0 || !(p.key == r.key) || items_own(p) || !items_agree(p, r)) {
        continue;
      }
      const float d = distance2(p, r);
      if (d < nearest && nearEnough(p, r)) {
        nearest = d;
        r.match = static_cast<s32>(k);
      }
    }
    if (r.match >= 0) {
      taken[r.match] = true;
    }
  }
}

// The records the game says are one thing's (aurora_replay_name) pair with that thing's in the previous tick, one
// for one in order, or, when it was not there, with nothing, as its draws do (match_draws). A record is paired
// apart from the draws made with it, so naming those alone does not hold it: Antonio's fire (the opening, ticks
// 28961 to 28971) is a cloud of flames, each its own matrices, stepping through a flipbook, and textures come
// first (match()), so each flame's matrices blended from those of the flame that had shown its picture a tick
// ago, up to 28 units off at a distance of 60, and half way the flames in front of him stood behind him. A thing
// with other records than it had, one that shared a record with something else in either tick (strips the CPU put
// in view space all draw with the identity), or one that moved too far, keeps the pairs found without names.
// Nothing is counted: the cut test judges by the pairs found without names.
// A record of one item keeps its item's pair, as that item's draws do (match_draws). nearEnough is match()'s: the
// same thing having moved, with the camera's own move taken out while it is kept apart.
template <typename NearEnough>
void match_named_records(const NearEnough& nearEnough) {
  if (sTunables.byName == 0.f || sTunables.setsByName == 0.f) {
    return;
  }
  const auto now = named_records(sCurrent, sSharedNames);
  if (now.empty()) {
    return;
  }
  const auto before = named_records(sPrevious, sPrevSharedNames);
  std::vector<bool> taken(sPrevious.size(), false);
  for (const auto& [name, list] : now) {
    const auto was = before.find(name);
    if (list.empty()) {
      continue;
    }
    if (was == before.end()) {
      for (const u32 i : list) {
        if (!items_own(sCurrent[i])) {
          sCurrent[i].match = -1;
        }
      }
      continue;
    }
    const auto& then = was->second;
    bool same = then.size() == list.size();
    for (size_t k = 0; k < list.size() && same; ++k) {
      const auto& p = sPrevious[then[k]];
      const auto& r = sCurrent[list[k]];
      same = p.key == r.key && p.namePart == r.namePart && nearEnough(p, r);
    }
    if (sTunables.debug >= 3.f && !same) {
      Log.info("  sets of {:x}: {} now, {} before: left to the pairs found without names", name & 0xFFFFFF, list.size(),
               then.size());
    }
    for (size_t k = 0; k < list.size() && same; ++k) {
      if (!items_own(sCurrent[list[k]])) {
        sCurrent[list[k]].match = static_cast<s32>(then[k]);
        taken[then[k]] = true;
      }
    }
  }
  rematch_unnamed(taken, nearEnough);
}

// settle_by_place's pairing for a group too big to weigh every record against every one and sort it all (Quake's fire,
// zone 2 of the late game, tick 52964: 779 puffs before and 717 now, 560,000 pairs, 21 textures): each record offers
// its nearest few of the previous ones still free, the offers are taken nearest first, and those left without one
// offer again. False when the group is not all under one view.
// The records of the scene's items are left out, as in settle_by_place.
template <typename NearEnough>
bool nearest_of_many(const std::vector<u32>& list, std::span<const u32> group,
                     const std::vector<std::optional<Affine>>& moves, const NearEnough& nearEnough,
                     absl::flat_hash_map<u32, u32>& nearest, absl::flat_hash_map<u32, u32>& holder) {
  const s32 view = sCurrent[list[0]].view;
  if (std::any_of(list.begin(), list.end(), [&](u32 i) { return sCurrent[i].view != view; }) ||
      std::any_of(group.begin(), group.end(), [&](u32 i) { return sPrevious[i].view != view; })) {
    return false;
  }
  const bool carried = view >= 0 && static_cast<size_t>(view) < moves.size() && moves[view];
  // The free previous ones, as drawn and with the camera's move taken out (pair_distance2).
  std::vector<u32> prev;
  prev.reserve(group.size());
  std::copy_if(group.begin(), group.end(), std::back_inserter(prev), [](u32 i) { return !items_own(sPrevious[i]); });
  std::array<std::vector<float>, 6> at;
  for (auto& a : at) {
    a.resize(prev.size());
  }
  for (size_t j = 0; j < prev.size(); ++j) {
    const auto f = flat(main_matrix(sPrevious[prev[j]]));
    const float drawn[3] = {f[3], f[7], f[11]};
    float still[3] = {drawn[0], drawn[1], drawn[2]};
    if (carried) {
      transform_point(*moves[view], drawn, still);
    }
    for (int c = 0; c < 3; ++c) {
      at[c][j] = drawn[c];
      at[3 + c][j] = still[c];
    }
  }
  std::vector<u32> left = list;
  std::vector<Offers> found;
  constexpr int Rounds = 16;
  for (int round = 0; round < Rounds && !left.empty() && !prev.empty(); ++round) {
    found.assign(left.size(), {});
    const size_t count = prev.size();
    sWorkers.run(left.size(), 32, [&](size_t begin, size_t end) {
      std::vector<float> d(count);
      for (size_t k = begin; k < end; ++k) {
        const auto& r = sCurrent[left[k]];
        const auto f = flat(main_matrix(r));
        const float x = f[3], y = f[7], z = f[11];
        for (size_t j = 0; j < count; ++j) {
          const float ax = at[0][j] - x, ay = at[1][j] - y, az = at[2][j] - z;
          const float bx = at[3][j] - x, by = at[4][j] - y, bz = at[5][j] - z;
          d[j] = std::min(ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz);
        }
        auto& best = found[k];
        for (size_t j = 0; j < count; ++j) {
          if (best.count == Offers::Max && d[j] > best.list[Offers::Max - 1].d) {
            continue;
          }
          const auto& p = sPrevious[prev[j]];
          best.keep({d[j], look_distance(p.look, r.look), left[k], static_cast<u32>(j), p.textures != r.textures});
        }
      }
    });
    std::vector<Offer> offers;
    for (const auto& f : found) {
      offers.insert(offers.end(), f.list.begin(), f.list.begin() + f.count);
    }
    std::stable_sort(offers.begin(), offers.end(),
                     [](const Offer& a, const Offer& b) { return Offers{}.before(a, b); });
    std::vector<bool> taken(count, false);
    absl::flat_hash_set<u32> again; // lost one it could have had: worth another round
    for (const auto& o : offers) {
      if (nearest.contains(o.cur)) {
        continue;
      }
      if (taken[o.prev]) {
        again.insert(o.cur);
      } else if (nearEnough(sPrevious[prev[o.prev]], sCurrent[o.cur])) {
        nearest[o.cur] = prev[o.prev];
        holder[prev[o.prev]] = o.cur;
        taken[o.prev] = true;
      }
    }
    std::erase_if(left, [&](u32 i) { return nearest.contains(i) || !again.contains(i); });
    size_t kept = 0;
    for (size_t j = 0; j < count; ++j) {
      if (!taken[j]) {
        prev[kept] = prev[j];
        for (auto& a : at) {
          a[kept] = a[j];
        }
        ++kept;
      }
    }
    prev.resize(kept);
    for (auto& a : at) {
      a.resize(kept);
    }
  }
  return true;
}

// Sprites that all show another texture every tick, so that each finds its textures on another: paired by texture
// (match()), they fly across one another. Drachma's Tackle (tick 39054) has 14 round his hand; ten blended from
// others 13 to 22 units off at a distance of 40, and half way the orb in his hand hung beside his head. The records
// of a key are paired again by nearness alone, and where the two pairings part, each knot of records that traded
// partners is judged whole: it takes the nearer pairs when they pair as many, go less than a third as far, and save
// more than a tenth of its distance from the camera. So a quad that is only a little nearer another's place keeps
// its textures' (the title logo). A name would not do here: The Judgement's rings each step into the next one's
// place, and look still; paired each with itself, half way they stand in their own gaps. The records of the scene's
// items are left out: they were paired by what they are.
template <typename Distance2, typename NearEnough>
void settle_by_place(const IndexGroups<Key>& byKey, const Distance2& distance_between, const NearEnough& nearEnough,
                     const std::vector<std::optional<Affine>>& moves) {
  if (sTunables.setsByPlace == 0.f) {
    return;
  }
  const auto from_camera = [](const Record& r) {
    const auto f = flat(main_matrix(r));
    return std::sqrt(f[3] * f[3] + f[7] * f[7] + f[11] * f[11]);
  };
  constexpr float Saved = 0.1f; // of the distance from the camera
  constexpr float Ratio = 3.f;
  absl::flat_hash_map<Key, std::vector<u32>> far; // the records of each key that has one paired far off
  for (const auto& r : sCurrent) {
    if (r.match >= 0 && !items_own(r) &&
        std::sqrt(distance_between(sPrevious[r.match], r)) > Saved * from_camera(r)) {
      far[r.key];
    }
  }
  if (far.empty()) {
    return;
  }
  for (u32 i = 0; i < sCurrent.size(); ++i) {
    if (const auto it = far.find(sCurrent[i].key); it != far.end() && !items_own(sCurrent[i])) {
      it->second.push_back(i);
    }
  }
  for (const auto& [key, list] : far) {
    const auto group = byKey.find(key);
    constexpr size_t MostOffers = 256 * 256; // every record against every one, sorted; past this, the nearest few
    const float most = sTunables.placeMost;
    if (list.size() < 2 || group.size() < 2 ||
        (list.size() * group.size() > MostOffers &&
         (static_cast<float>(list.size()) > most || static_cast<float>(group.size()) > most))) {
      continue;
    }
    absl::flat_hash_map<u32, u32> nearest; // by record, the previous one
    absl::flat_hash_map<u32, u32> holder;  // by previous one, the record
    if (list.size() * group.size() > MostOffers) {
      if (!nearest_of_many(list, group, moves, nearEnough, nearest, holder)) {
        continue;
      }
    } else {
      std::vector<Offer> offers;
      for (const u32 i : list) {
        for (const u32 idx : group) {
          if (items_own(sPrevious[idx]) || !items_agree(sPrevious[idx], sCurrent[i])) {
            continue;
          }
          offers.push_back({distance_between(sPrevious[idx], sCurrent[i]),
                            look_distance(sPrevious[idx].look, sCurrent[i].look), i, idx,
                            sPrevious[idx].textures != sCurrent[i].textures});
        }
      }
      std::stable_sort(offers.begin(), offers.end(),
                       [](const Offer& a, const Offer& b) { return Offers{}.before(a, b); });
      for (const auto& o : offers) {
        if (!nearest.contains(o.cur) && !holder.contains(o.prev) && nearEnough(sPrevious[o.prev], sCurrent[o.cur])) {
          nearest[o.cur] = o.prev;
          holder[o.prev] = o.cur;
        }
      }
    }
    absl::flat_hash_map<u32, u32> held; // the same of the pairs as found
    for (const u32 i : list) {
      if (sCurrent[i].match >= 0) {
        held[static_cast<u32>(sCurrent[i].match)] = i;
      }
    }
    absl::flat_hash_set<u32> seen;
    for (const u32 first : list) {
      if (!seen.insert(first).second) {
        continue;
      }
      std::vector<u32> knot{first};
      for (size_t at = 0; at < knot.size(); ++at) {
        const u32 i = knot[at];
        const auto join = [&](const absl::flat_hash_map<u32, u32>& by, u32 prev) {
          if (const auto it = by.find(prev); it != by.end() && seen.insert(it->second).second) {
            knot.push_back(it->second);
          }
        };
        if (sCurrent[i].match >= 0) {
          join(holder, static_cast<u32>(sCurrent[i].match));
        }
        if (const auto it = nearest.find(i); it != nearest.end()) {
          join(held, it->second);
        }
      }
      size_t asPairs = 0;
      size_t nearPairs = 0;
      float asFound = 0.f;
      float asNear = 0.f;
      float away = 0.f;
      for (const u32 i : knot) {
        const auto& r = sCurrent[i];
        away += from_camera(r);
        if (r.match >= 0) {
          ++asPairs;
          asFound += std::sqrt(distance_between(sPrevious[r.match], r));
        }
        if (const auto it = nearest.find(i); it != nearest.end()) {
          ++nearPairs;
          asNear += std::sqrt(distance_between(sPrevious[it->second], r));
        }
      }
      if (nearPairs < asPairs || asFound <= Ratio * asNear || asFound - asNear <= Saved * away) {
        continue;
      }
      for (const u32 i : knot) {
        const auto it = nearest.find(i);
        sCurrent[i].match = it != nearest.end() ? static_cast<s32>(it->second) : -1;
        // One new in a crowd is left with whatever went, at the crowd's other end, and hung half way between them (the
        // Tackle, tick 39324; Aura of Denial's sparks): it stands where the tick has it.
        if (sTunables.placeFar != 0.f && list.size() * group.size() > MostOffers && it != nearest.end() &&
            std::sqrt(distance_between(sPrevious[it->second], sCurrent[i])) >
                sTunables.placeFar * from_camera(sCurrent[i])) {
          sCurrent[i].match = -1;
        }
      }
      if (sTunables.debug != 0.f) {
        Log.info("  {} sets paired by place, not texture: {:.1f} in all, not {:.1f}", knot.size(), asNear, asFound);
      }
    }
  }
}

// The share of the screen that the edge a-b opens going half way back to where it was (wasA-wasB), 0 when it goes over
// what lies past it instead; `inside` is on its own piece's side. x and y are the projection's scales.
float opened(const float* a, const float* b, const float* wasA, const float* wasB, const float* inside, float x, float y) {
  using Point = std::array<float, 3>;
  const auto half = [](const float* x, const float* y) {
    return Point{0.5f * (x[0] + y[0]), 0.5f * (x[1] + y[1]), 0.5f * (x[2] + y[2])};
  };
  std::vector<Point> shape{{a[0], a[1], a[2]}, {b[0], b[1], b[2]}, half(b, wasB), half(a, wasA)};
  const Point middle = half(a, b);
  const Point middleThen = half(shape[2].data(), shape[3].data());
  float toward = 0.f;
  for (int c = 0; c < 3; ++c) {
    toward += (middleThen[c] - middle[c]) * (inside[c] - middle[c]);
  }
  if (toward <= 0.f) {
    return 0.f;
  }
  // Clipped to what the camera sees.
  const float planes[5][4] = {
      {0.f, 0.f, -1.f, -1.f}, {x, 0.f, -1.f, 0.f}, {-x, 0.f, -1.f, 0.f}, {0.f, y, -1.f, 0.f}, {0.f, -y, -1.f, 0.f}};
  for (const auto& plane : planes) {
    const auto side = [&](const Point& p) { return plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] + plane[3]; };
    std::vector<Point> kept;
    for (size_t i = 0; i < shape.size(); ++i) {
      const Point& p = shape[i];
      const Point& q = shape[(i + 1) % shape.size()];
      const float sp = side(p);
      const float sq = side(q);
      if (sp >= 0.f) {
        kept.push_back(p);
      }
      if ((sp >= 0.f) != (sq >= 0.f)) {
        const float t = sp / (sp - sq);
        kept.push_back({p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t});
      }
    }
    shape = std::move(kept);
    if (shape.size() < 3) {
      return 0.f;
    }
  }
  float twice = 0.f;
  for (size_t i = 0; i < shape.size(); ++i) {
    const Point& p = shape[i];
    const Point& q = shape[(i + 1) % shape.size()];
    twice += (p[0] * q[1] - q[0] * p[1]) / (p[2] * q[2]);
  }
  return std::abs(twice) * 0.5f * x * y * 0.25f; // of a picture 2 by 2
}

// How much of the screen opens between the scene's pieces half way, as a share of it. A piece new in view stands where
// the tick has it; one beside it that stands still in the world, paired, goes half way back with the camera, and where
// that takes it away from the edge they share, what is behind shows: the edge now and half way bound the opening.
// Asked only in a camera swing fast enough to be a cut (cutTurnSwing), so it costs nothing elsewhere.
float opening(const std::vector<std::optional<Affine>>& moves) {
  using Corner = std::array<u32, 4>;
  const auto scenery = [&](const DrawRecord& d) {
    return d.identity && d.posCount == 3 && d.view >= 0 && static_cast<size_t>(d.view) < moves.size() && moves[d.view];
  };
  const auto corner = [](const DrawRecord& d, const float* at) {
    Corner key;
    std::memcpy(key.data(), at, 12);
    key[3] = static_cast<u32>(d.view);
    return key;
  };
  absl::flat_hash_set<Corner> alone;
  for (const auto& d : sDraws) {
    if (d.match < 0 && scenery(d)) {
      for (u32 v = 0; v < d.key.vtxCount; ++v) {
        alone.insert(corner(d, &sPositions[d.first + v * 3]));
      }
    }
  }
  if (alone.empty()) {
    return 0.f;
  }
  std::vector<std::array<float, 2>> scales(moves.size(), {1.f, 1.f}); // each view's projection's
  for (const auto& r : sCurrent) {
    if (r.view >= 0 && static_cast<size_t>(r.view) < scales.size() && r.m.projType == GX_PERSPECTIVE) {
      const auto& row = r.m.proj;
      scales[r.view] = {std::abs(row[0][0]), std::abs(row[1][1])};
    }
  }
  float open = 0.f;
  for (const auto& d : sDraws) {
    if (d.match < 0 || !scenery(d)) {
      continue;
    }
    const float* now = &sPositions[d.first];
    const float* then = &sPrevPositions[sPrevDraws[d.match].first];
    const u32 count = d.key.vtxCount;
    std::vector<bool> shared(count);
    u32 found = 0;
    bool still = true;
    for (u32 v = 0; v < count; ++v) {
      shared[v] = alone.contains(corner(d, now + v * 3));
      found += shared[v];
    }
    for (u32 v = 0; v < count && still && found >= 2; ++v) {
      float carried[3];
      transform_point(*moves[d.view], then + v * 3, carried);
      const float* b = now + v * 3;
      const float off = std::hypot(carried[0] - b[0], carried[1] - b[1], carried[2] - b[2]);
      still = off <= 0.002f * (std::hypot(b[0], b[1], b[2]) + d.radius);
    }
    if (found < 2 || !still) {
      continue;
    }
    // A strip's edges join a vertex to the next two.
    for (u32 v = 0; v < count; ++v) {
      for (u32 w = v + 1; w < std::min(count, v + 3); ++w) {
        if (shared[v] && shared[w]) {
          open += opened(now + v * 3, now + w * 3, then + v * 3, then + w * 3, d.centroid,
                         scales[d.view][0], scales[d.view][1]);
        }
      }
    }
  }
  return open;
}

// Whether a view's camera cut: it turned `turn` degrees this tick and `turnBefore` the last, went `gone` units and
// `goneBefore`; `apart` is asked whether the scene comes apart only when nothing else tells.
template <typename Apart>
bool camera_cut(float turn, float turnBefore, float gone, float goneBefore, const Apart& apart) {
  if (sTunables.cutTurn != 0.f && turn > sTunables.cutTurn &&
      (turn > sTunables.cutTurnRatio * turnBefore || turn > sTunables.cutTurnMax)) {
    return true;
  }
  if (sTunables.cutMove != 0.f && gone > sTunables.cutMove && gone > sTunables.cutMoveRatio * goneBefore) {
    return true;
  }
  return sTunables.cutTurnSwing != 0.f && turn > sTunables.cutTurnSwing && apart();
}

// Takes the partner from a record that several items drew with when none of its draws found one. Such a record pairs
// with whatever stood in its place (items_agree cannot tell whose it is), so its draws, all new this tick and drawn where
// the tick has them, would be seen through a lens half way from the last thing's to theirs: a scene change of 768 tiles,
// each an item of its own, began with a picture shrunk by a fifth (the first battle with Blackbeard, tick 4058). A record
// that only its colours tell from its partner keeps it, and so does one whose draws have no positions in the stream.
// So does one whose lens is that of draws that found theirs, then and now: the camera goes on and only the thing is new,
// and it belongs under the lens of what is round it (a cloud that comes into view as the camera draws back from Fina,
// ja-battle, tick 4262). Only the lens: the partner stood somewhere else, and half way from there the glint of Sacrulen
// began beside the one it is cast on (the late game's moves with 0,1,4,5, tick 9147). So it is given a last tick, itself
// where it is, under the partner's lens.
void drop_shared_partners() noexcept {
  if (!sItemsOn) {
    return;
  }
  std::vector<bool> drawn(sCurrent.size(), false);
  std::vector<bool> paired(sCurrent.size(), false);
  size_t build = 0;
  for (const auto& d : sDraws) {
    while (build < sBuilds.size() && sBuilds[build] <= d.place) {
      ++build;
    }
    if (build == 0) {
      continue; // drawn with the uniform that stood when the tick began
    }
    const u32 record = sBuildRecords[build - 1];
    drawn[record] = true;
    paired[record] = paired[record] || d.match >= 0 || d.pose >= 0;
  }
  const auto same_lens = [](const Record& a, const Record& b) {
    return a.m.projType == b.m.projType && std::memcmp(&a.m.proj, &b.m.proj, sizeof(a.m.proj)) == 0;
  };
  // One record for each lens that goes on: there are a few in a tick, whatever it draws.
  std::vector<size_t> goesOn;
  const auto lens_goes_on = [&](const Record& r) {
    return std::any_of(goesOn.begin(), goesOn.end(), [&](size_t k) {
      return same_lens(sCurrent[k], r) && same_lens(sPrevious[sCurrent[k].match], sPrevious[r.match]);
    });
  };
  for (size_t i = 0; i < sCurrent.size(); ++i) {
    if (sCurrent[i].match >= 0 && paired[i] && !lens_goes_on(sCurrent[i])) {
      goesOn.push_back(i);
    }
  }
  for (size_t i = 0; i < sCurrent.size(); ++i) {
    auto& r = sCurrent[i];
    if (r.match < 0 || !drawn[i] || paired[i] || r.key.posDesc != GX_DIRECT) {
      continue;
    }
    const auto& prev = sPrevious[r.match];
    if ((r.item != SharedItem && prev.item != SharedItem) || std::memcmp(&prev.m, &r.m, sizeof(Matrices)) == 0) {
      continue;
    }
    if (!lens_goes_on(r)) {
      r.match = -1;
      continue;
    }
    if (std::memcmp(&prev.m.pos, &r.m.pos, sizeof(r.m.pos)) == 0 &&
        std::memcmp(&prev.m.nrm, &r.m.nrm, sizeof(r.m.nrm)) == 0) {
      continue; // it stands where the partner did: the lens is all there is to blend
    }
    Record here = r;
    here.m.proj = prev.m.proj;
    here.match = -1;
    if (i < sTurns.size()) {
      for (u32 k = 0; k < MaxPnMtx; ++k) {
        sTurns[i][k] = prepare_turn(r.m.pos[k], r.m.pos[k]);
        sTurns[i][MaxPnMtx + k] = prepare_turn(r.m.nrm[k], r.m.nrm[k]);
      }
    }
    r.match = static_cast<s32>(sPrevious.size());
    sPrevious.push_back(here);
  }
}

// The share of this tick's draws under a view whose item drew nothing in the last one. 0 when there are too few to tell.
float new_share() noexcept {
  if (!sItemsOn) {
    return 0.f;
  }
  const auto of_scene = [](const DrawRecord& d) { return d.view >= 0 && d.item != 0 && !d.madeUp; };
  absl::flat_hash_set<u32> before;
  for (const auto& d : sPrevDraws) {
    if (of_scene(d)) {
      before.insert(d.item);
    }
  }
  u32 drawn = 0;
  u32 fresh = 0;
  for (const auto& d : sDraws) {
    if (of_scene(d)) {
      ++drawn;
      fresh += !before.contains(previous_item(d.item));
    }
  }
  return drawn == 0 || static_cast<float>(drawn) < sTunables.cutMin ? 0.f
                                                                    : static_cast<float>(fresh) / static_cast<float>(drawn);
}

// Whether anything of the place drawn in both ticks stood still in the world while the camera moved: where it is now is less
// than a tenth as far from where the camera's move puts it as from where it was. A posed body and what it carries (they
// have a pose, true or not) say nothing of the place: a fighter can stand on one spot while the scene changes round him.
// Nor does what is new, whose last tick is made up (carry_new_items).
bool any_stood_still(const std::vector<std::optional<Affine>>& moves) noexcept {
  absl::flat_hash_set<u32> bodies;
  for (const auto& pose : sItemPoses) {
    bodies.insert(pose.item);
  }
  const auto of_place = [&bodies](u32 item) {
    return !bodies.contains(item) && (item == 0 || item == SharedItem || previous_item(item) != 0);
  };
  const auto still = [&moves](s32 view, const float* then, const float* now) {
    float at[3];
    transform_point(*moves[view], then, at);
    const float off = std::hypot(now[0] - at[0], now[1] - at[1], now[2] - at[2]);
    return off < 0.1f * std::hypot(now[0] - then[0], now[1] - then[1], now[2] - then[2]);
  };
  const auto moved = [&moves](s32 view) {
    return view >= 0 && static_cast<size_t>(view) < moves.size() && moves[view].has_value();
  };
  for (const auto& d : sDraws) {
    if (d.match >= 0 && d.identity && moved(d.view) && of_place(d.item) && !sPrevDraws[d.match].madeUp &&
        sPrevDraws[d.match].view == d.view && still(d.view, sPrevDraws[d.match].centroid, d.centroid)) {
      return true;
    }
  }
  for (const auto& r : sCurrent) {
    if (r.match >= 0 && moved(r.view) && of_place(r.item) && sPrevious[r.match].view == r.view && r.key.posDesc != GX_DIRECT) {
      const auto a = flat(main_matrix(sPrevious[r.match]));
      const auto b = flat(main_matrix(r));
      const float then[3] = {a[3], a[7], a[11]};
      const float now[3] = {b[3], b[7], b[11]};
      if (still(r.view, then, now)) {
        return true;
      }
    }
  }
  return false;
}

// The share of the last tick's draws under a view whose item draws nothing in this one, for the log beside new_share.
float gone_share() noexcept {
  absl::flat_hash_set<u32> now;
  for (const auto& d : sDraws) {
    if (d.view >= 0 && d.item != 0) {
      now.insert(previous_item(d.item));
    }
  }
  u32 drawn = 0;
  u32 gone = 0;
  for (const auto& d : sPrevDraws) {
    if (d.view >= 0 && d.item != 0 && !d.madeUp) {
      ++drawn;
      gone += !now.contains(d.item);
    }
  }
  return drawn == 0 ? 0.f : static_cast<float>(gone) / static_cast<float>(drawn);
}

// How far the bodies (items with a pose, true or not, but not what they carry) that are drawn in both ticks went in the
// world, the camera's move taken out, each in its own size: from the middle of its draws to the furthest of them. A
// body walks and is thrown by less than its size in a tick; one that goes several is put somewhere else, as a special
// move's scene ends and the fighters stand in their places again (moves0123, tick 17717; moves0145, tick 21816).
struct BodySteps {
  u32 bodies = 0;
  u32 item = 0;      // the one that went furthest, of those past cutNewJumpFar if there are any
  float sizes = 0.f; // how far, in its sizes
  float units = 0.f; // and in the world's units
};
BodySteps body_steps(const std::vector<std::optional<Affine>>& moves) noexcept {
  struct Body {
    float at[3] = {};
    u32 draws = 0;
    float size = 0.f;
  };
  absl::flat_hash_map<u32, Body> now;  // by this tick's item
  absl::flat_hash_map<u32, Body> then; // by the last one's
  absl::flat_hash_map<u32, s32> views;
  for (const auto& pose : sItemPoses) {
    if (pose.with == 0 && previous_item(pose.item) != 0) {
      now.try_emplace(pose.item);
      then.try_emplace(previous_item(pose.item));
    }
  }
  // Only what is drawn in the body's first view: a mirror or a shadow map has a place of its own.
  const auto gather = [](const std::vector<DrawRecord>& draws, absl::flat_hash_map<u32, Body>& bodies,
                         const auto& in_view) {
    for (const bool sizes : {false, true}) {
      for (const auto& d : draws) {
        const auto it = d.identity && d.view >= 0 ? bodies.find(d.item) : bodies.end();
        if (it == bodies.end() || !in_view(d)) {
          continue;
        }
        Body& b = it->second;
        if (sizes) {
          b.size = std::max(
              b.size, std::hypot(d.centroid[0] - b.at[0], d.centroid[1] - b.at[1], d.centroid[2] - b.at[2]) + d.radius);
        } else {
          ++b.draws;
          for (int k = 0; k < 3; ++k) {
            b.at[k] += (d.centroid[k] - b.at[k]) / static_cast<float>(b.draws);
          }
        }
      }
    }
  };
  gather(sDraws, now, [&views](const DrawRecord& d) {
    return views.try_emplace(previous_item(d.item), d.view).first->second == d.view;
  });
  gather(sPrevDraws, then, [&views](const DrawRecord& d) {
    const auto it = views.find(d.item);
    return !d.madeUp && it != views.end() && it->second == d.view;
  });
  BodySteps steps;
  const auto further = [](const BodySteps& a, const BodySteps& b) {
    const bool past[2] = {a.units > sTunables.cutNewJumpFar, b.units > sTunables.cutNewJumpFar};
    return past[0] != past[1] ? past[0] : a.sizes > b.sizes;
  };
  for (const auto& [item, b] : now) {
    const Body& a = then[previous_item(item)];
    const auto view = views.find(previous_item(item));
    if (b.draws == 0 || a.draws == 0 || b.size <= 0.f || view == views.end() ||
        static_cast<size_t>(view->second) >= moves.size() || !moves[view->second]) {
      continue;
    }
    ++steps.bodies;
    float at[3];
    transform_point(*moves[view->second], a.at, at);
    const float units = std::hypot(b.at[0] - at[0], b.at[1] - at[1], b.at[2] - at[2]);
    // The larger size of the two: a body that is part drawn in one tick has its middle elsewhere.
    if (const BodySteps step{steps.bodies, item, units / std::max(a.size, b.size), units}; further(step, steps)) {
      steps = step;
    }
  }
  return steps;
}

bool body_jumps(const BodySteps& went, bool afterNewShot) noexcept {
  const float most =
      afterNewShot && sTunables.cutNewJumpAfter != 0.f ? sTunables.cutNewJumpAfter : sTunables.cutNewJump;
  return sTunables.cutNewJump != 0.f && went.sizes > most && went.units > sTunables.cutNewJumpFar;
}

// Whether a body that jumped was put in its place for another scene, not thrown there: the camera jumps too and
// something is new, or much is new whatever the camera does (a room comes back round a camera that stands: moves0145,
// tick 24364), or the tick before began a new shot, whose fighters take their places a tick late (moves0145, tick
// 20366), a large one by less than its size (the crystal worm, 0.7: moves0145, tick 4623). Shells, flares and flames go
// as far for their size with none of these. A tick that is held for the last reason begins no shot itself, or a
// cannonade after a cut would be held to its end.
bool put_elsewhere(const BodySteps& went, float share, bool cameraJumps, bool afterNewShot) noexcept {
  const float least = sTunables.cutNewPlace != 0.f ? sTunables.cutNewPlace : 0.05f;
  return body_jumps(went, afterNewShot) &&
         (afterNewShot || share > sTunables.cutNewJumpShare || (cameraJumps && share > least));
}

// Whether a view's camera moves enough for a tick whose picture is mostly new to be another shot (cutNew).
bool camera_jumps(float turn, float gone) noexcept { return turn > sTunables.cutNewTurn || gone > sTunables.cutNewMove; }

// Adds a draw with its vertices at `at` to what is nearest the eye at each of the grid's points: how far that is, and
// whether it is the draw's inner side, a back face that its cull mode lets be drawn.
struct LensNearest {
  std::array<float, LensColumns * LensRows> far;
  std::array<bool, LensColumns * LensRows> inner{};
};
void lens_nearest(const DrawRecord& d, const float* at, LensNearest& out) noexcept {
  any_triangle(d.key.prim, d.key.vtxCount, [&](u32 i, u32 j, u32 k) {
    const LensTriangle t{at + i * 3, at + j * 3, at + k * 3};
    // GX's front is clockwise as seen, and every other triangle of a strip is wound the other way.
    const bool front = (t.volume > 0.f) != (d.key.prim == GX_TRIANGLESTRIP && (i & 1) != 0);
    if (d.cull == GX_CULL_ALL || d.cull == (front ? GX_CULL_FRONT : GX_CULL_BACK)) {
      return false;
    }
    t.meets(d, [&](size_t point, float far) {
      if (far < out.far[point]) {
        out.far[point] = far;
        out.inner[point] = !front;
      }
    });
    return false;
  });
}

// How much more of the picture, as a share of it, shows a solid thing from inside on the camera's way from the last tick to
// this one than in either tick, when the camera goes through the thing: some of it comes to the near plane on the way.
// 0 when it goes through nothing. A thing that is at the lens in a tick counts too, by what is more: a guard's shoulder
// touches it in one, and half way his whole inside is the picture (the opening, tick 17708). The places between are taken
// straight, in view space: so near the camera its turn hardly bends them.
float goes_inside() noexcept {
  constexpr int Steps = 8;
  const auto paired = [](const DrawRecord& d) {
    return d.solid && d.match >= 0 && d.view >= 0 && d.identity && d.nearPlane > 0.f && d.posCount == 3 &&
           sPrevDraws[d.match].posCount == 3;
  };
  const auto thing = [](const DrawRecord& d) { return d.item != 0 ? u64{d.item} : d.task | u64{1} << 63; };
  const auto at = [](const DrawRecord& d, float t, std::vector<float>& out) {
    const float* now = &sPositions[d.first];
    const float* then = &sPrevPositions[sPrevDraws[d.match].first];
    out.resize(size_t(3) * d.key.vtxCount);
    for (size_t k = 0; k < out.size(); ++k) {
      out[k] = then[k] + (now[k] - then[k]) * t;
    }
  };
  std::vector<float> places;
  // Whether some of a draw is nearer the eye than `within` at t.
  const auto reaches = [&](const DrawRecord& d, float t, float within) {
    at(d, t, places);
    return any_triangle(d.key.prim, d.key.vtxCount, [&](u32 i, u32 j, u32 k) {
      return eye_to_triangle(&places[size_t(3) * i], &places[size_t(3) * j], &places[size_t(3) * k]) < within;
    });
  };
  // The things with a piece that comes to the near plane on the way.
  absl::flat_hash_set<u64> through;
  for (const auto& d : sDraws) {
    if (!paired(d) || through.contains(thing(d))) {
      continue;
    }
    const auto& p = sPrevDraws[d.match];
    const float dx[3] = {d.centroid[0] - p.centroid[0], d.centroid[1] - p.centroid[1], d.centroid[2] - p.centroid[2]};
    const float d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    const float s =
        d2 > 0.f ? std::clamp(-(p.centroid[0] * dx[0] + p.centroid[1] * dx[1] + p.centroid[2] * dx[2]) / d2, 0.f, 1.f) : 0.f;
    const float nearest = std::hypot(p.centroid[0] + s * dx[0], p.centroid[1] + s * dx[1], p.centroid[2] + s * dx[2]);
    if (nearest > std::max(d.radius, p.radius) + d.nearPlane) {
      continue;
    }
    // Nothing of it goes further from its place half way than half the most a vertex moves.
    const float* now = &sPositions[d.first];
    const float* then = &sPrevPositions[p.first];
    float most = 0.f;
    for (u32 v = 0; v < d.key.vtxCount; ++v) {
      most = std::max(most, std::hypot(now[v * 3] - then[v * 3], now[v * 3 + 1] - then[v * 3 + 1], now[v * 3 + 2] - then[v * 3 + 2]));
    }
    if (!reaches(d, 0.5f, d.nearPlane + 0.5f * most)) {
      continue;
    }
    for (int step = 1; step < Steps; ++step) {
      if (reaches(d, static_cast<float>(step) / Steps, d.nearPlane)) {
        through.insert(thing(d));
        break;
      }
    }
  }
  if (through.empty()) {
    return 0.f;
  }
  float most = 0.f;
  for (const u64 one : through) {
    const auto inside = [&](float t) {
      LensNearest nearest;
      nearest.far.fill(std::numeric_limits<float>::infinity());
      for (const auto& d : sDraws) {
        if (paired(d) && thing(d) == one) {
          at(d, t, places);
          lens_nearest(d, places.data(), nearest);
        }
      }
      return static_cast<float>(std::count(nearest.inner.begin(), nearest.inner.end(), true)) /
             static_cast<float>(nearest.inner.size());
    };
    const float ticks = std::max(inside(0.f), inside(1.f));
    for (const float t : {0.25f, 0.5f, 0.75f}) {
      most = std::max(most, inside(t) - ticks);
    }
  }
  return most;
}

// Pairs this tick's records with the previous tick's, once, when the tick closes.
void match() noexcept {
  const auto moves = camera_moves();
  sItemsOn = sTunables.items != 0.f && sItemTick && sPrevItemTick && *sItemTick == *sPrevItemTick + 1;
  u32 carried = 0;
  // How far a previous record is from this one to pair: as drawn, or with the camera's move
  // taken out (where the previous one would be now had it stood still in the world), when both
  // were drawn under the same view, whichever is nearer. Standing still is right for scenery
  // and for things that drift slower than the camera sweeps them; as drawn is right for what
  // the camera follows (the player's character), which stays put on screen.
  const auto pair_distance2 = [&moves, &carried](const Record& prev, const Record& cur) noexcept {
    const float as = distance2(prev, cur);
    if (cur.view >= 0 && prev.view == cur.view && static_cast<size_t>(cur.view) < moves.size() &&
        moves[cur.view]) {
      const auto fa = flat(main_matrix(prev));
      const auto fb = flat(main_matrix(cur));
      const float t[3] = {fa[3], fa[7], fa[11]};
      float at[3];
      transform_point(*moves[cur.view], t, at);
      ++carried;
      const float dx = at[0] - fb[3];
      const float dy = at[1] - fb[7];
      const float dz = at[2] - fb[11];
      return std::min(as, dx * dx + dy * dy + dz * dz);
    }
    return as;
  };
  // Whether a pair is the same thing having moved: as drawn, or, while the camera is kept apart
  // (it may have turned right round between the two ticks), with its move taken out. So is one of an item with the
  // item's own: the glow before Enrique in Justice Shield is two pieces drawn by their matrices, the camera drew back
  // 20 in a tick from 10 before it (the late game's moves with 0,1,4,5, tick 27565), and they waited at the tick's
  // place, where he himself was half way, and he hid them.
  const auto near_enough = [&moves](const Record& prev, const Record& cur) noexcept {
    if (close_enough(prev, cur)) {
      return true;
    }
    const bool sameThing = sTunables.itemCamera != 0.f && items_own(prev) && items_own(cur) && items_agree(prev, cur);
    if ((!sameThing && (!sCameraApart || cur.key.posDesc == GX_DIRECT)) || cur.view < 0 || prev.view != cur.view ||
        static_cast<size_t>(cur.view) >= moves.size() || !moves[cur.view]) {
      return false;
    }
    Record carriedOver = prev;
    carriedOver.m.pos[std::min<u32>(prev.key.currentPnMtx, MaxPnMtx - 1)] = compose(*moves[cur.view], main_matrix(prev));
    return close_enough(carriedOver, cur);
  };
  IndexGroups<Key> byKey;
  byKey.build(static_cast<u32>(sPrevious.size()), [](u32 i) { return sPrevious[i].key; });
  std::vector<bool> used(sPrevious.size(), false);
  u32 matched = 0;
  u32 rejected = 0;
  for (auto& r : sCurrent) {
    r.match = -1;
  }
  // First the records of one item, with the same record (key and textures, then key alone) of
  // the same part of the item it was in the previous tick, in order, whatever moved near them.
  u32 recordsInItem = 0;
  u32 recordsByItem = 0;
  if (sItemsOn) {
    struct Place {
      u32 item;
      u64 part;
      u64 textures;
      Key key;
      bool operator==(const Place& rhs) const = default;
    };
    const auto place_hash = [](const Place& p) { return absl::HashOf(p.item, p.part, p.textures, p.key); };
    for (const bool textures : {true, false}) {
      absl::flat_hash_map<Place, std::vector<u32>, decltype(place_hash)> before(0, place_hash);
      for (u32 j = 0; j < sPrevious.size(); ++j) {
        const auto& p = sPrevious[j];
        if (!used[j] && p.item != 0 && p.item != SharedItem) {
          before[Place{p.item, p.part, textures ? p.textures : 0, p.key}].push_back(j);
        }
      }
      absl::flat_hash_map<Place, u32, decltype(place_hash)> next(0, place_hash);
      for (auto& r : sCurrent) {
        if (r.item == 0 || r.item == SharedItem) {
          continue;
        }
        recordsInItem += textures;
        const u32 was = previous_item(r.item);
        if (r.match >= 0 || was == 0) {
          continue;
        }
        const Place place{was, r.part, textures ? r.textures : 0, r.key};
        const auto it = before.find(place);
        if (it == before.end()) {
          continue;
        }
        u32& at = next[place];
        if (at >= it->second.size()) {
          continue;
        }
        const u32 j = it->second[at++];
        if (!near_enough(sPrevious[j], r)) {
          continue;
        }
        used[j] = true;
        r.match = static_cast<s32>(j);
        ++matched;
        ++recordsByItem;
      }
    }
  }
  sStats.recordsInItem = recordsInItem;
  sStats.recordsByItem = recordsByItem;
  // The nearest pairs first, over all the records: each record in draw order taking the nearest
  // left let a record new this tick, drawn before the one that moved into its place, take that
  // one's previous record, which then paired with a neighbour (the boot intro's cloud field: a
  // new far row of alike quads drawn first, each row about a tick's move from the next, so every
  // row behind it paired one quad over and was drawn half way to it between ticks). What this
  // leaves goes through the loop below, in draw order, as before.
  // Pairs with the same textures go first: a quad new this tick drawn over another with its
  // key but not its texture took that one's previous record, a little nearer (the boot intro's
  // title logo, tick 1054: a glow quad appearing where the logo stood, which then had no
  // partner).
  if (sTunables.pairOrder == 0.f) {
    std::vector<Offer> sameOffers;
    std::vector<Offer> anyOffers;
    for (u32 i = 0; i < sCurrent.size(); ++i) {
      const auto& r = sCurrent[i];
      if (r.match >= 0) {
        continue;
      }
      const auto group = byKey.find(r.key);
      if (group.empty() || group.size() > static_cast<size_t>(sTunables.nearestMax)) {
        continue;
      }
      Offers same;
      Offers any;
      for (const u32 idx : group) {
        if (used[idx] || !items_agree(sPrevious[idx], r)) {
          continue;
        }
        const Offer offer{pair_distance2(sPrevious[idx], r), look_distance(sPrevious[idx].look, r.look), i, idx,
                          sPrevious[idx].textures != r.textures};
        if (sPrevious[idx].textures == r.textures) {
          same.keep(offer);
        }
        any.keep(offer);
      }
      // A record that two previous ones are equally near to (records drawn with the same
      // matrices: the title logo's letters and their trail) is left to the loop below, which
      // pairs it by its colours in draw order, as before: nearness cannot choose among them.
      if (any.count >= 2 && any.list[1].d == any.list[0].d) {
        continue;
      }
      sameOffers.insert(sameOffers.end(), same.list.begin(), same.list.begin() + same.count);
      anyOffers.insert(anyOffers.end(), any.list.begin(), any.list.begin() + any.count);
    }
    for (auto* offers : {&sameOffers, &anyOffers}) {
      std::stable_sort(offers->begin(), offers->end(), [](const Offer& a, const Offer& b) { return Offers{}.before(a, b); });
      for (const auto& o : *offers) {
        if (sCurrent[o.cur].match < 0 && !used[o.prev] && near_enough(sPrevious[o.prev], sCurrent[o.cur])) {
          used[o.prev] = true;
          sCurrent[o.cur].match = static_cast<s32>(o.prev);
          ++matched;
        }
      }
    }
  }
  absl::flat_hash_map<Key, u32> nextInOrder;
  // Two passes: records that have a previous one with their textures take the nearest of those
  // first; then the rest, any texture. In one pass in draw order, a record new this tick took
  // the previous record its neighbour of the same texture needed.
  for (int pass = 0; pass < 2; ++pass)
  for (auto& r : sCurrent) {
    if (r.match >= 0) {
      continue;
    }
    const auto candidates = byKey.find(r.key);
    if (candidates.empty()) {
      continue;
    }
    s32 best = -1;
    if (candidates.size() > static_cast<size_t>(sTunables.nearestMax)) {
      if (pass == 0) {
        continue;
      }
      auto& next = nextInOrder[r.key];
      while (next < candidates.size() && used[candidates[next]]) {
        ++next;
      }
      if (next < candidates.size() && items_agree(sPrevious[candidates[next]], r)) {
        best = static_cast<s32>(candidates[next]);
      }
    } else {
      // Records with the same matrices (one model's materials, or every strip the CPU put in
      // view space) pair by their textures, then their colours. By colours alone, a material new
      // this tick (Nasrad, session 30, tick 4661) took the previous record of another texture
      // whose fog was another, and every strip drawn under it was fogged black half way.
      Offer bestOffer{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), 0, 0, true};
      for (const u32 idx : candidates) {
        if (used[idx] || !items_agree(sPrevious[idx], r) || (pass == 0 && sPrevious[idx].textures != r.textures)) {
          continue;
        }
        const Offer offer{pair_distance2(sPrevious[idx], r), look_distance(sPrevious[idx].look, r.look), 0, idx,
                          sPrevious[idx].textures != r.textures};
        if (best < 0 || Offers{}.before(offer, bestOffer)) {
          bestOffer = offer;
          best = static_cast<s32>(idx);
        }
      }
    }
    if (best < 0) {
      continue;
    }
    used[best] = true;
    if (!near_enough(sPrevious[best], r)) {
      ++rejected;
      continue;
    }
    r.match = best;
    ++matched;
  }
  settle_by_place(byKey, pair_distance2, near_enough, moves);
  match_named_records(near_enough);
  sTurns.resize(sCurrent.size());
  for (size_t i = 0; i < sCurrent.size(); ++i) {
    const auto& r = sCurrent[i];
    if (r.match < 0) {
      continue;
    }
    const auto& prev = sPrevious[r.match];
    for (u32 k = 0; k < MaxPnMtx; ++k) {
      sTurns[i][k] = prepare_turn(prev.m.pos[k], r.m.pos[k]);
      sTurns[i][MaxPnMtx + k] = prepare_turn(prev.m.nrm[k], r.m.nrm[k]);
    }
  }
  if (sTunables.debug != 0.f) {
    float moved = 0.f;
    float projMoved = 0.f;
    for (const auto& r : sCurrent) {
      if (r.match >= 0) {
        moved += std::sqrt(distance2(sPrevious[r.match], r));
        const auto pa = flat(sPrevious[r.match].m.pos[0]);
        (void)pa;
        float d = 0.f;
        const float* a = reinterpret_cast<const float*>(&sPrevious[r.match].m.proj);
        const float* b = reinterpret_cast<const float*>(&r.m.proj);
        for (int i = 0; i < 16; ++i) d += std::abs(a[i] - b[i]);
        projMoved += d;
      }
    }
    u32 texShown = 0;
    for (size_t i = 0; i < sCurrent.size() && texShown < 10; ++i) {
      const auto& r = sCurrent[i];
      if (r.match < 0) {
        continue;
      }
      const auto& p = sPrevious[r.match];
      const auto texLog = [&](const char* kind, u32 k, const Mat3x4<float>& ma, const Mat3x4<float>& mb) {
        if (std::memcmp(&ma, &mb, sizeof(ma)) == 0 || texShown >= 10) {
          return;
        }
        float fa[12];
        float fb[12];
        std::memcpy(fa, &ma, sizeof(fa));
        std::memcpy(fb, &mb, sizeof(fb));
        float lin = 0.f;
        for (int e : {0, 1, 2, 4, 5, 6}) {
          lin = std::max(lin, std::abs(fb[e] - fa[e]));
        }
        ++texShown;
        Log.info("  rec {} {} {}: translation {:.4f},{:.4f} -> {:.4f},{:.4f}; 2x3 part moved {:.4f} ({:.3f} {:.3f} / {:.3f} {:.3f})",
                 i, kind, k, fa[3], fa[7], fb[3], fb[7], lin, fb[0], fb[1], fb[4], fb[5]);
      };
      for (u32 k = 0; k < MaxTexMtx; ++k) {
        texLog("texmtx", k, p.look.texMtxs[k], r.look.texMtxs[k]);
      }
      for (u32 k = 0; k < MaxPTTexMtx; ++k) {
        texLog("pttexmtx", k, p.look.ptTexMtxs[k], r.look.ptTexMtxs[k]);
      }
    }
    u32 uvChanged = 0, clrChanged = 0, texChanged = 0;
    for (const auto& r : sCurrent) {
      if (r.match >= 0) {
        const auto& p = sPrevious[r.match];
        uvChanged += r.uvData != p.uvData;
        clrChanged += r.clrData != p.clrData;
        texChanged += r.textures != p.textures;
      }
    }
    Log.info("  matched records whose indexed coordinates changed {}, indexed colours {}, textures {}", uvChanged,
             clrChanged, texChanged);
    Log.info("match: {} records, {} previous, {} matched, {} rejected; matched translations moved {:.3f} in all, projections {:.4f}; "
             "{} distances with the camera's move taken out",
             sCurrent.size(), sPrevious.size(), matched, rejected, moved, projMoved, carried);
    static u32 detailTicks = 0;
    if (sTunables.debug >= 2.f && ++detailTicks % static_cast<u32>(sTunables.debug - 1.f) == 0) {
      for (size_t i = 0; i < sCurrent.size(); ++i) {
        const auto& r = sCurrent[i];
        const auto f = flat(main_matrix(r));
        const float dist = std::sqrt(f[3] * f[3] + f[7] * f[7] + f[11] * f[11]);
        float moved1 = -1.f;
        float turn = 0.f;
        if (r.match >= 0) {
          moved1 = std::sqrt(distance2(sPrevious[r.match], r));
          const auto g = flat(main_matrix(sPrevious[r.match]));
          for (int c = 0; c < 3; ++c) {
            const float d = f[c] * g[c] + f[4 + c] * g[4 + c] + f[8 + c] * g[8 + c];
            const float la = std::sqrt(f[c] * f[c] + f[4 + c] * f[4 + c] + f[8 + c] * f[8 + c]);
            const float lb = std::sqrt(g[c] * g[c] + g[4 + c] * g[4 + c] + g[8 + c] * g[8 + c]);
            if (la > 1e-6f && lb > 1e-6f) {
              turn = std::max(turn, std::acos(std::clamp(d / (la * lb), -1.f, 1.f)) * 57.29578f);
            }
          }
        }
        float carriedMove = -1.f;
        float pt[3] = {};
        if (r.match >= 0) {
          const auto g = flat(main_matrix(sPrevious[r.match]));
          pt[0] = g[3], pt[1] = g[7], pt[2] = g[11];
          carriedMove = std::sqrt(pair_distance2(sPrevious[r.match], r));
        }
        std::string looks;
        if (r.match >= 0) {
          const auto& a = sPrevious[r.match].look;
          const auto& b = r.look;
          const auto show = [&looks](const char* what, u32 k, const Vec4<float>& x, const Vec4<float>& y) {
            if (color_distance(x, y) != 0.f) {
              looks += fmt::format(" {}{} {:.3f},{:.3f},{:.3f},{:.3f}->{:.3f},{:.3f},{:.3f},{:.3f}", what, k, x.m[0], x.m[1],
                                   x.m[2], x.m[3], y.m[0], y.m[1], y.m[2], y.m[3]);
            }
          };
          for (u32 k = 0; k < MaxTevRegs; ++k) {
            show("reg", k, a.colorRegs[k], b.colorRegs[k]);
          }
          for (u32 k = 0; k < GX_MAX_KCOLOR; ++k) {
            show("k", k, a.kcolors[k], b.kcolors[k]);
          }
          for (u32 k = 0; k < MaxColorChannels; ++k) {
            show("mat", k, a.mat[k], b.mat[k]);
            show("amb", k, a.amb[k], b.amb[k]);
          }
          show("fog", 0, a.fogColor, b.fogColor);
        }
        Log.info("  rec {}: pos {} desc {} fmt {} prim {} n {} mtx {} proj {} view {} tex {:x}; dist {:.2f} moved {:.3f} "
                 "carried {:.3f} turn {:.2f}deg; at {:.1f},{:.1f},{:.1f} from #{} at {:.1f},{:.1f},{:.1f} tex {:x} name {:x}/{} was {:x}/{}{}",
                 i, r.key.posArray, r.key.posDesc, r.key.fmt, r.key.prim, r.key.vtxCount, r.key.currentPnMtx,
                 static_cast<int>(r.m.projType), r.view, r.textures & 0xFFFFFF, dist, moved1, carriedMove, turn, f[3], f[7],
                 f[11], r.match, pt[0], pt[1], pt[2], r.match >= 0 ? sPrevious[r.match].textures & 0xFFFFFF : 0,
                 r.name & 0xFFFFFF, r.part, r.match >= 0 ? sPrevious[r.match].name & 0xFFFFFF : 0,
                 r.match >= 0 ? sPrevious[r.match].part : 0, looks);
      }
    }
  }
  match_draws(matched, rejected, moves);
  drop_shared_partners();
  prepare_views();
  prepare_world();
  prepare_poses();
  settle_seams();
  sStats.views = static_cast<u32>(sViews.size());
  sStats.tasks = static_cast<u32>(sTaskDraws.size());
  sStats.drawsInTask = sTickDrawsInTask;
  sStats.drawsUnderView = sTickDrawsUnderView;
  const u32 paired = matched + rejected;
  sCut = paired >= static_cast<u32>(sTunables.cutMin) &&
         static_cast<float>(rejected) > sTunables.cutFraction * static_cast<float>(paired);
  {
    std::vector<float> turns(moves.size(), 0.f);
    std::vector<float> gone(moves.size(), 0.f);
    for (size_t v = 0; v < moves.size(); ++v) {
      if (moves[v]) {
        const auto g = flat(*moves[v]);
        turns[v] = std::acos(std::clamp((g[0] + g[5] + g[10] - 1.f) * 0.5f, -1.f, 1.f)) * 57.29578f;
        const float before = v < sPrevTurns.size() ? sPrevTurns[v] : 0.f;
        gone[v] = std::sqrt(g[3] * g[3] + g[7] * g[7] + g[11] * g[11]);
        // A camera kept apart is no cut to its picture, whatever the tick's did.
        sCut = sCut || (!sCameraApart &&
                        camera_cut(turns[v], before, gone[v], v < sPrevMoves.size() ? sPrevMoves[v] : 0.f,
                                   [&] { return opening(moves) > sTunables.cutOpen; }));
      }
    }
    bool newShot = sCut;
    if (sTunables.cutNew != 0.f || sTunables.cutNewJump != 0.f || sTunables.cutLog != 0.f) {
      bool jumps = false;
      std::string steps;
      for (size_t v = 0; v < moves.size(); ++v) {
        if (moves[v]) {
          jumps = jumps || camera_jumps(turns[v], gone[v]);
          if (sTunables.cutLog != 0.f) {
            steps +=
                fmt::format("; view {} turned {:.2f}, went {:.2f} (last {:.2f}, {:.2f})", v, turns[v], gone[v],
                            v < sPrevTurns.size() ? sPrevTurns[v] : 0.f, v < sPrevMoves.size() ? sPrevMoves[v] : 0.f);
          }
        }
      }
      const bool was = sCut;
      const float share = jumps || sTunables.cutNewJump != 0.f || sTunables.cutLog != 0.f ? new_share() : 0.f;
      sCut = sCut || (!sCameraApart && sTunables.cutNew != 0.f && jumps && share > sTunables.cutNew);
      if (!sCut && !sCameraApart && jumps && (sTunables.cutNewPlace != 0.f || sTunables.cutLog != 0.f) &&
          share > (sTunables.cutNewPlace != 0.f ? sTunables.cutNewPlace : 0.05f) && !any_stood_still(moves)) {
        sCut = sTunables.cutNewPlace != 0.f;
        if (sTunables.cutLog != 0.f) {
          Log.info("cut: {:.3f} new, and nothing that goes on stood still", share);
        }
      }
      newShot = sCut;
      if (!sCameraApart && (sTunables.cutNewJump != 0.f || sTunables.cutLog != 0.f)) {
        const BodySteps far = body_steps(moves);
        if (!sCut && put_elsewhere(far, share, jumps, sNewShot)) {
          sCut = true;
          newShot = put_elsewhere(far, share, jumps, false);
        }
        if (sTunables.cutLog != 0.f && far.sizes > 0.5f && far.units > sTunables.cutNewJumpFar) {
          // Whatever the camera did.
          Log.info("body: item {} went {:.2f} of its size, {:.1f} units; {:.3f} new{}{}", far.item, far.sizes,
                   far.units, share, sNewShot ? ", after a cut" : "",
                   was    ? "; in a cut"
                   : sCut ? "; CUT"
                          : "");
        }
        if (sTunables.cutLog != 0.f && jumps && share > 0.05f) {
          Log.info("cut: {:.3f} new, {:.3f} gone; of {} bodies item {} went furthest, {:.2f} of its size, {:.1f} units",
                   share, gone_share(), far.bodies, far.item, far.sizes, far.units);
        }
      }
      if (sTunables.cutLog != 0.f) {
        Log.info("cut: {:.3f} new, {} of {} too far{}{}{}{}", share, rejected, paired, jumps ? ", camera jumps" : "", steps,
                 was ? "; CUT" : "", sCut && !was ? "; CUT by its items" : "");
      }
    }
    sNewShot = newShot;
    if ((sTunables.cutInside != 0.f || sTunables.cutLog != 0.f) && !sCut && !sCameraApart) {
      const float more = goes_inside();
      sCut = sTunables.cutInside != 0.f && more > sTunables.cutInside;
      if (sTunables.cutLog != 0.f && more > 0.f) {
        Log.info("cut: the camera goes through a thing whose inside shows in {:.3f} more of the picture on the way{}", more,
                 sCut ? "; CUT" : "");
      }
    }
    sPrevTurns = std::move(turns);
    sPrevMoves = std::move(gone);
  }
  if (sTunables.debug != 0.f) {
    std::string camera;
    for (size_t v = 0; v < moves.size(); ++v) {
      if (moves[v]) {
        const auto g = flat(*moves[v]);
        const float c = std::clamp((g[0] + g[5] + g[10] - 1.f) * 0.5f, -1.f, 1.f);
        camera += fmt::format(" view {} turned {:.2f}deg moved {:.2f};", v, std::acos(c) * 57.29578f,
                              std::sqrt(g[3] * g[3] + g[7] * g[7] + g[11] * g[11]));
      }
    }
    if (sItemsOn) {
      Log.info("  items: {} position draws in one, {} paired by it, {} of its pairs too far; {} matrix sets of one, {} "
               "paired by it",
               sStats.drawsInItem, sStats.drawsByItem, sStats.drawsItemFar, sStats.recordsInItem, sStats.recordsByItem);
    }
    Log.info("tick: {} position draws, {} paired ({} still in the world), {} too far; {} matrix sets; {} paired in "
             "all, {} too far{};{}",
             sDraws.size(), sStats.drawsMatched, sStats.drawsWorldStill, sStats.drawsRejected, sCurrent.size(), matched,
             rejected, sCut ? "; CUT" : "", camera);
  }
  if (sTunables.debug != 0.f && !sPoseDraws.empty()) {
    Log.info("  poses: {} items, {} draws kept; {} of the tick's draws and matrix sets go through one", sItemPoses.size(),
             sPoseDraws.size(), sStats.posedDraws);
  }
  sStats.records = static_cast<u32>(sCurrent.size());
  sStats.matched = matched - (sStats.drawsMatched - sStillPaired);
  sStats.rejected = rejected - sStats.drawsRejected;
  sStats.cut = sCut;
  sStats.drawsUvUnpaired = sUvUnpaired;
  sStats.bytes = static_cast<u32>(sCapture.size());
}

// A copy of the state as it stands between frames: nothing in it points into a frame's
// buffers.
std::unique_ptr<GXState> snapshot() {
  auto copy = std::make_unique<GXState>(g_gxState);
  for (auto& array : copy->arrays) {
    array.cachedRange = {};
  }
  return copy;
}

void note_texture(const GXTexObj_& obj) noexcept {
  if (obj.has_data()) {
    note_read(obj.data, texture::texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count()));
  }
}

void note_tlut(const GXTlutObj_& tlut) noexcept {
  if (reinterpret_cast<uintptr_t>(tlut.data) >= 0x10000) {
    note_read(tlut.data, texture::tlut_source_size(tlut.numEntries));
  }
}

// What the tick can read without loading it first: the arrays, textures and TLUTs in
// the state it starts from.
void note_start_state() noexcept {
  for (const auto& array : g_gxState.arrays) {
    note_read(array.data, array.size);
  }
  for (const auto& obj : g_gxState.loadedTextures) {
    note_texture(obj);
  }
  for (const auto& tlut : g_gxState.loadedTluts) {
    note_tlut(tlut);
  }
}

void merge_reads() noexcept {
  std::sort(sReads.begin(), sReads.end());
  size_t out = 0;
  for (const auto& range : sReads) {
    if (out != 0 && range.first <= sReads[out - 1].second) {
      sReads[out - 1].second = std::max(sReads[out - 1].second, range.second);
    } else {
      sReads[out++] = range;
    }
  }
  sReads.resize(out);
  forget_reads_seen();
}

// Decodes bytes [offset, end) of the kept stream.
void decode_range(const std::vector<u8>& bytes, size_t offset, size_t end) noexcept {
  while (offset < end && !sFailed) {
    const auto result = fifo::process(bytes.data() + offset, static_cast<u32>(end - offset));
    if (result.bytesProcessed == 0) {
      fail("no progress");
      break;
    }
    offset += result.bytesProcessed; // a draw-done ends a run here and is otherwise ignored
  }
}

// Decodes the kept stream up to `end`, stopping where the game freed a block the stream had
// read (sFreed, in the order freed): the commands before that read the block's copy (source),
// the ones after it what the game put there next.
void decode_to(const std::vector<u8>& bytes, size_t& offset, size_t end) noexcept {
  while (sFreedNext < sFreed.size() && sFreed[sFreedNext].position <= end) {
    const size_t position = std::max<size_t>(sFreed[sFreedNext].position, offset);
    decode_range(bytes, offset, position);
    if (sFailed) {
      return;
    }
    offset = position;
    ++sFreedNext;
  }
  decode_range(bytes, offset, end);
  offset = end;
}

// Decodes the kept stream, running each mark's callback where the first decode met it. The
// views and tasks are commands in the stream (on_view, on_task), met where they were written.
void decode(const std::vector<u8>& bytes) noexcept {
  size_t offset = 0;
  sView = -1;
  sTask = 0;
  sFacing = {};
  sName = 0;
  sPosing = false;
  sFreedNext = 0;
  sStitched.clear();
  for (const auto& mark : sMarks) {
    decode_to(bytes, offset, mark.offset);
    if (sFailed) {
      return;
    }
    mark.callback(sMarkBytes.data() + mark.data, mark.size);
    ++sStats.marksReplayed;
  }
  decode_to(bytes, offset, bytes.size());
}
} // namespace

bool capturing() noexcept { return sCapturing; }

void append(const u8* data, u32 size) noexcept {
  if (sCapturing && size != 0) {
    sCapture.insert(sCapture.end(), data, data + size);
  }
}

bool replaying() noexcept { return sReplaying; }

namespace {
std::atomic<GXAuroraReadHook> sReadHook{nullptr};
} // namespace

void note_read(const void* data, size_t size) noexcept {
  if (const auto hook = sReadHook.load(std::memory_order_acquire); hook != nullptr && data != nullptr && size != 0) {
    hook(data, size);
  }
  if (!sRecording || data == nullptr || size == 0) {
    return;
  }
  const auto begin = reinterpret_cast<uintptr_t>(data);
  const std::pair<uintptr_t, uintptr_t> range{begin, begin + size};
  auto& seen = sReadSeen[((begin >> 4) ^ (begin >> 13) ^ size) & (ReadSeenSize - 1)];
  if (seen != range) {
    seen = range;
    sReads.push_back(range);
  }
}

const void* source(const void* data, size_t size) noexcept {
  if (!sReplaying || sFreedNext >= sFreed.size() || data == nullptr || size == 0) {
    return data;
  }
  const auto begin = reinterpret_cast<uintptr_t>(data);
  const auto end = begin + size;
  const auto overlaps = [begin, end](const AuroraReplayFreed& block) {
    const auto at = reinterpret_cast<uintptr_t>(block.data);
    return at < end && begin < at + block.size;
  };
  size_t first = sFreedNext;
  while (first < sFreed.size() && !overlaps(sFreed[first])) {
    ++first;
  }
  if (first == sFreed.size()) {
    return data;
  }
  // The block freed first is the one the commands here read: one freed later at the same
  // address was allocated after it.
  {
    const auto& block = sFreed[first];
    const auto at = reinterpret_cast<uintptr_t>(block.data);
    if (at <= begin && end <= at + block.size) {
      return static_cast<const u8*>(block.copy) + (begin - at);
    }
  }
  auto& bytes = sStitched.emplace_back(size);
  std::memcpy(bytes.data(), data, size);
  for (size_t i = sFreed.size(); i-- > first;) {
    const auto& block = sFreed[i];
    if (!overlaps(block)) {
      continue;
    }
    const auto at = reinterpret_cast<uintptr_t>(block.data);
    const auto from = std::max(begin, at);
    const auto to = std::min(end, at + block.size);
    std::memcpy(bytes.data() + (from - begin), static_cast<const u8*>(block.copy) + (from - at), to - from);
  }
  return bytes.data();
}

void fail(const char* why) noexcept {
  if (!sFailed) {
    Log.warn("replay stopped: {}", why);
  }
  sFailed = true;
}

bool failed() noexcept { return sFailed; }

void on_view(const float* view) noexcept {
  if (!sRecording && !sReplaying) {
    return;
  }
  s32 index = -1;
  if (view != nullptr) {
    const Affine m = from_flat(view);
    for (size_t i = 0; i < sViews.size() && index < 0; ++i) {
      if (std::memcmp(&sViews[i], &m, sizeof(m)) == 0) {
        index = static_cast<s32>(i);
      }
    }
    if (index < 0 && sRecording) {
      index = static_cast<s32>(sViews.size());
      sViews.push_back(m);
    }
  }
  sView = index;
  // A draw after a view or task command may be placed otherwise than the one before it, so
  // its uniform is built again (not reused, not merged).
  if (sReplaying && sPlacing) {
    g_gxState.dirty |= DirtyUniform;
  }
}

void on_task(u64 task) noexcept {
  if (!sRecording && !sReplaying) {
    return;
  }
  sTask = task;
  if (sReplaying && sPlacing) {
    g_gxState.dirty |= DirtyUniform;
  }
}

void on_item(u32 item, const float* matrix) noexcept {
  if (!sRecording) {
    return;
  }
  sItem = item;
  sPart = 0;
  sPartOrder = 0;
  if (sPosing && item != 0 && !sItemPoses.empty() && sItemPoses.back().item == 0) {
    sItemPoses.back().item = item;
    sPosedItems.insert(item);
  }
  if (matrix != nullptr) {
    if (sItemMatrices.size() <= item) {
      sItemMatrices.resize(item + 1);
    }
    sItemMatrices[item] = from_flat(matrix);
  }
}

void on_part(u64 part, u32 order) noexcept {
  if (sRecording) {
    sPart = part;
    sPartOrder = order;
  }
}

void on_pose(u8 what) noexcept {
  switch (what) {
  case AURORA_REPLAY_POSE_BEGIN:
    sPosing = true;
    if (sRecording) {
      sItemPoses.emplace_back(); // its item comes next (on_item)
    }
    break;
  case AURORA_REPLAY_POSE_LIST:
    sPoseKept = std::make_unique<GXState>(g_gxState);
    break;
  case AURORA_REPLAY_POSE_LIST_END:
    if (sPoseKept != nullptr) {
      g_gxState = *sPoseKept;
      sPoseKept.reset();
    }
    break;
  default:
    sPosing = false;
    break;
  }
}

void on_pose_with(u32 item) noexcept {
  if (!sRecording) {
    return;
  }
  if (sPosing) {
    if (!sItemPoses.empty()) {
      sItemPoses.back().with = item;
    }
  } else if (sItem != 0 && item != 0) {
    sCarriedBy[sItem] = item;
  }
}

void on_facing(u8 facing, const float* pivot) noexcept {
  if (!sRecording && !sReplaying) {
    return;
  }
  sFacing = {facing, {pivot[0], pivot[1], pivot[2]}};
  if (sReplaying && sPlacing) {
    g_gxState.dirty |= DirtyUniform;
  }
}

void list_begin(const void* list) noexcept {
  sRecordedList = sCapturing ? list : nullptr;
  if (sRecordedList != nullptr) {
    sListParts.erase(list);
  }
}

bool list_call(const void* list, u32 size) noexcept {
  if (!sCapturing || fifo::in_display_list()) {
    return false;
  }
  const auto it = sListParts.find(list);
  if (it == sListParts.end()) {
    return false;
  }
  const auto* bytes = static_cast<const u8*>(list);
  u32 sent = 0;
  for (const auto& part : it->second) {
    const u32 at = std::min(part.at, size);
    if (at > sent) {
      fifo::write_data(bytes + sent, at - sent);
      sent = at;
    }
    if (part.turns) {
      aurora_replay_facing(static_cast<AuroraReplayFacing>(part.facing.how), part.facing.pivot.data());
    } else {
      aurora_replay_part(part.part, part.order);
    }
  }
  fifo::write_data(bytes + sent, size - sent);
  return true;
}

void on_name(u64 name, u32 part) noexcept {
  if (!sRecording) {
    return;
  }
  if (sName != name) {
    // The state the last thing left may do for this one's first draw: it is looked at again all the same, so
    // that a record two things draw with is seen to be shared (before_uniform).
    g_gxState.dirty |= DirtyUniform;
  }
  sName = name;
  sNameAnyDepth = (part & AURORA_REPLAY_PART_ANY_DEPTH) != 0;
  sNameSlides = (part & AURORA_REPLAY_PART_SLIDES) != 0;
  sNamePart = (part & ~(AURORA_REPLAY_PART_ANY_DEPTH | AURORA_REPLAY_PART_SLIDES)) << PartShift;
}

namespace {
// A component of an array element, in the array's byte order.
float read_array_comp(const u8* p, u8 type, u8 frac, u8 size, bool le) noexcept {
  u8 big[4];
  for (u8 i = 0; i < size; ++i) {
    big[i] = le ? p[size - 1 - i] : p[i];
  }
  return read_comp(big, type, frac);
}

void write_array_comp(u8* p, u8 type, u8 frac, u8 size, bool le, float value) noexcept {
  u8 big[4];
  write_comp(big, type, frac, value);
  for (u8 i = 0; i < size; ++i) {
    p[i] = le ? big[size - 1 - i] : big[i];
  }
}
} // namespace

const void* array_bytes(GXAttr attr, GXVtxFmt fmt, AttrArray& array, u32& size) noexcept {
  array.replayType = 0xFF;
  size = array.size;
  const void* const live = source(array.data, array.size); // a freed block's copy, on a replay
  if (attr < GX_VA_TEX0 || attr > GX_VA_TEX7 || array.data == nullptr || array.size == 0 ||
      array.size > MaxArrayCopy) {
    return live;
  }
  if (sRecording) {
    auto& m = array_memo(array.data);
    memo_cur(m);
    if (!m.hasCur) {
      m.hasCur = true;
      m.same = 0;
      m.cur = ArrayCopy{static_cast<u32>(sArrayBytes.size()), array.size};
      sArrays.emplace(array.data, m.cur);
      const auto* bytes = static_cast<const u8*>(array.data);
      sArrayBytes.insert(sArrayBytes.end(), bytes, bytes + array.size);
    }
    return array.data;
  }
  const float t = motion_of(task_pose(sTask));
  if (!sReplaying || sCut || sTunables.blend == 0.f || sTunables.uvs == 0.f || t == 1.f || still()) {
    return live;
  }
  auto& m = array_memo(array.data);
  memo_cur(m);
  memo_prev(m);
  if (!m.hasCur || !m.hasPrev || m.cur.size != array.size || m.prev.size != array.size) {
    return live;
  }
  const u8* b = &sArrayBytes[m.cur.offset];
  const u8* a = &sPrevArrayBytes[m.prev.offset];
  // The first decode kept the array first read at this address. Where the game freed that and
  // built another in its place within the tick, a draw of the other has bytes of its own.
  if (!sFreed.empty() && std::memcmp(b, live, array.size) != 0) {
    return live;
  }
  if (m.same == 0) {
    m.same = std::memcmp(a, b, array.size) == 0 ? 2 : 1;
  }
  if (m.same == 2) {
    return live;
  }
  const auto& attrFmt = g_gxState.vtxFmts[fmt].attrs[attr];
  const u8 type = static_cast<u8>(attrFmt.type);
  const u8 frac = attrFmt.frac;
  const u32 comps = comp_cnt_count(attr, attrFmt.cnt);
  const u8 compSize = comp_type_size(attr, attrFmt.type);
  const u32 stride = array.stride;
  if (stride == 0 || comps * compSize > stride || compSize > 4 || comps * 4 > 255) {
    return live;
  }
  const u32 count = array.size / stride;
  // A coordinate that moved further than texjump (a flipbook's cell, another layout) leaves
  // the whole array as it is. So does a flipbook's step within texjump: every coordinate of
  // a component moved alike, by at least half the span they cover (uv_mode's UvStepped for
  // an array). Crescent Isle's shore water steps a quarter of its texture every 4 ticks, a
  // cell of four; blended, the picture between showed half of each cell, a smear unlike
  // either.
  for (u32 c = 0; c < comps; ++c) {
    float first = 0.f;
    float lo = 0.f;
    float hi = 0.f;
    bool uniform = true;
    for (u32 e = 0; e < count; ++e) {
      const u32 at = e * stride + c * compSize;
      const float vb = read_array_comp(b + at, type, frac, compSize, array.le);
      const float d = short_way(vb - read_array_comp(a + at, type, frac, compSize, array.le));
      if (std::abs(d) > sTunables.texJump) {
        return live;
      }
      if (e == 0) {
        first = d;
        lo = hi = vb;
      } else {
        uniform = uniform && std::abs(d - first) <= 1e-3f;
        lo = std::min(lo, vb);
        hi = std::max(hi, vb);
      }
    }
    if (uniform && first != 0.f && hi - lo > 1e-4f && std::abs(first) >= 0.5f * (hi - lo)) {
      return live;
    }
  }
  if (sTunables.debug != 0.f) {
    float most = 0.f;
    for (u32 e = 0; e < count; ++e) {
      for (u32 c = 0; c < comps; ++c) {
        const u32 at = e * stride + c * compSize;
        most = std::max(most, std::abs(short_way(read_array_comp(b + at, type, frac, compSize, array.le) -
                                                 read_array_comp(a + at, type, frac, compSize, array.le))));
      }
    }
    Log.info("  uv array {} attr {} type {} frac {} comps {} stride {} count {}: moved at most {:.5f} ({:.2f} steps)",
             array.data, static_cast<int>(attr), type, frac, comps, stride, count, most, std::ldexp(most, frac));
  }
  const u32 outStride = comps * 4;
  sArrayScratch.resize(static_cast<size_t>(count) * outStride);
  for (u32 e = 0; e < count; ++e) {
    for (u32 c = 0; c < comps; ++c) {
      const u32 at = e * stride + c * compSize;
      const float va = read_array_comp(a + at, type, frac, compSize, array.le);
      const float vb = read_array_comp(b + at, type, frac, compSize, array.le);
      const float value = va + short_way(vb - va) * t;
      std::memcpy(sArrayScratch.data() + e * outStride + c * 4, &value, 4);
    }
  }
  array.replayType = GX_F32;
  array.replayStride = static_cast<u8>(outStride);
  size = count * outStride;
  ++sStats.uvArraysBlended;
  return sArrayScratch.data();
}

bool crossfade(Crossfade& out) noexcept {
  if (!sCrossPending) {
    return false;
  }
  sCrossPending = false;
  out.previous = sCrossScratch.data();
  out.weight = sCrossWeight;
  out.textures = sCrossPrev != nullptr
                     ? std::span<const PreviousTexture>(&sPrevDrawTextures[sCrossPrev->texFirst], sCrossPrev->texCount)
                     : std::span<const PreviousTexture>{};
  ++sStats.crossfaded;
  return true;
}

void note_draw_textures() noexcept {
  if (!sTexturesPending || sDraws.empty()) {
    return;
  }
  sTexturesPending = false;
  // The renderer's textures, which aurora's cache shares between equal contents: a texture
  // the game rebuilds at another address each tick (text, the HUD) is the same one here.
  auto& r = sDraws.back();
  u64 tex = 0xCBF29CE484222325ull;
  r.tex0 = nullptr;
  for (u32 stage = 0; stage < g_gxState.numTevStages; ++stage) {
    const u32 map = g_gxState.tevStages[stage].texMapId & 0xFF;
    if (map < MaxTextures) {
      const void* texture = g_gxState.textures[map].ref.get();
      tex = fnv(tex, &texture, sizeof(texture));
      if (r.tex0 == nullptr) {
        r.tex0 = texture;
      }
    }
  }
  r.texHash = tex;
  // An additive draw keeps its textures: a crossfade binds them again for its previous cell.
  if (r.additive && sTunables.crossfade != 0.f) {
    r.texFirst = static_cast<u32>(sDrawTextures.size());
    for (u32 stage = 0; stage < g_gxState.numTevStages; ++stage) {
      const u32 map = g_gxState.tevStages[stage].texMapId & 0xFF;
      if (map >= MaxTextures) {
        continue;
      }
      bool seen = false;
      for (u32 k = r.texFirst; k < sDrawTextures.size(); ++k) {
        seen |= sDrawTextures[k].map == map;
      }
      if (!seen) {
        sDrawTextures.push_back({map, g_gxState.textures[map]});
        ++r.texCount;
      }
    }
  }
}

bool crossfade_enabled() noexcept { return sEnabled && sTunables.crossfade != 0.f; }

// Whether a small draw of the matrix in force is flat and stands square to the camera's direction
// or to the line to its eye (facecheck=1): within about a degree.
static bool faces_camera(const float* positions, u16 count) noexcept {
  if (count < 3 || count > 8) {
    return false;
  }
  const auto& m = g_gxState.pnMtx[std::min<u32>(g_gxState.currentPnMtx, MaxPnMtx - 1)].pos;
  std::array<std::array<float, 3>, 8> at;
  std::array<float, 3> mid{};
  for (u32 v = 0; v < count; ++v) {
    transform_point(m, positions + v * 3, at[v].data());
    for (u32 c = 0; c < 3; ++c) {
      mid[c] += at[v][c] / static_cast<float>(count);
    }
  }
  std::array<float, 3> n{};
  float area = 0.f;
  for (u32 v = 2; v < count; ++v) {
    float a[3];
    float b[3];
    for (u32 c = 0; c < 3; ++c) {
      a[c] = at[v - 1][c] - at[0][c];
      b[c] = at[v][c] - at[0][c];
    }
    const std::array<float, 3> x{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    const float size = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (size > area) {
      area = size;
      n = x;
    }
  }
  const float far = std::sqrt(mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]);
  if (area <= 0.f || far <= 0.f) {
    return false;
  }
  for (auto& v : n) {
    v /= area;
  }
  const float edge = std::sqrt(area);
  for (u32 v = 0; v < count; ++v) {
    const float off = n[0] * (at[v][0] - at[0][0]) + n[1] * (at[v][1] - at[0][1]) + n[2] * (at[v][2] - at[0][2]);
    if (std::abs(off) > 0.01f * edge) {
      return false;
    }
  }
  return std::abs(n[2]) > 0.99985f || std::abs(n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2]) > 0.99985f * far;
}

// A draw's vertex colours under aurora_replay_recolor_task: `bytes` (the draw's own, or
// sVertexScratch where the blend already wrote it) with them changed, in sVertexScratch.
static const u8* recolored(const DrawRecord& cur, const AuroraReplayRecolor& recolor, u16 vtxCount, u32 vtxSize,
                           const u8* bytes) noexcept {
  // A Ninja model's vertex colours can go as texture coordinates: TEX0 by index, then blue and green in
  // TEX1 and red and alpha in TEX2, each 0 to 255 in a direct pair of s16 with 8 fraction bits. (Every
  // writer of the engine that sends TEX2 sends a colour there.)
  const auto& desc = g_gxState.vtxDesc;
  const bool carried = cur.clrCount == 0 && cur.uvCount == 2 && desc[GX_VA_TEX0] == GX_INDEX16 &&
                       desc[GX_VA_TEX1] == GX_DIRECT && desc[GX_VA_TEX2] == GX_DIRECT && cur.uvType[0] == GX_S16 &&
                       cur.uvType[1] == GX_S16 && cur.uvFrac[0] == 8 && cur.uvFrac[1] == 8 && cur.uvComps[0] == 2 &&
                       cur.uvComps[1] == 2;
  if (cur.clrCount == 0 && !carried) {
    return bytes;
  }
  if (bytes != sVertexScratch.data()) {
    sVertexScratch.assign(bytes, bytes + static_cast<size_t>(vtxCount) * vtxSize);
  }
  for (u32 v = 0; carried && v < vtxCount; ++v) {
    u8* const p = sVertexScratch.data() + v * vtxSize;
    u8* const at[4] = {p + cur.uvOffset[1], p + cur.uvOffset[0] + 2, p + cur.uvOffset[0], p + cur.uvOffset[1] + 2};
    for (int i = 0; i < 4; ++i) {
      const float was = static_cast<float>(at[i][0] << 8 | at[i][1]);
      const long now = std::lround(std::clamp(was * recolor.scale[i] + recolor.offset[i] * 255.f, 0.f, 255.f));
      at[i][0] = 0;
      at[i][1] = static_cast<u8>(now);
    }
  }
  for (u32 k = 0; k < cur.clrCount; ++k) {
    for (u32 v = 0; v < vtxCount; ++v) {
      u8* const p = sVertexScratch.data() + v * vtxSize + cur.clrOffset[k];
      int c[4];
      int max[4];
      read_color(p, cur.clrType[k], c, max);
      for (int i = 0; i < 4; ++i) {
        const float top = static_cast<float>(max[i]);
        c[i] = static_cast<int>(
            std::lround(std::clamp(static_cast<float>(c[i]) * recolor.scale[i] + recolor.offset[i] * top, 0.f, top)));
      }
      write_color(p, cur.clrType[k], c);
    }
  }
  ++sStats.drawsRecolored;
  return sVertexScratch.data();
}

static const u8* blended_vertices(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept;

const u8* vertices(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept {
  const u32 index = sDrawIndex;
  const u8* const bytes = blended_vertices(prim, fmt, vtxCount, vtxSize, data);
  // Counted, so it has a record; the second drawing of a crossfade keeps the tick's colours.
  if (!sReplaying || sRecolors.empty() || sDrawIndex == index || index >= sDraws.size()) {
    return bytes;
  }
  const auto found = sRecolors.find(sTask);
  const DrawRecord& cur = sDraws[index];
  if (found == sRecolors.end() || cur.key.fmt != static_cast<u32>(fmt) || cur.key.vtxCount != vtxCount ||
      cur.key.vtxSize != vtxSize) {
    return bytes;
  }
  return recolored(cur, found->second, vtxCount, vtxSize, bytes);
}

bool posing() noexcept { return sPosing; }

void pose_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept {
  if (!sRecording || sItemPoses.empty()) {
    return; // a replay has it from the first decode
  }
  ItemPose& pose = sItemPoses.back();
  if (sItem == 0 || sItem != pose.item) {
    return;
  }
  if (pose.view < 0) {
    pose.view = draw_view();
  }
  PoseDraw draw{
      .fmt = static_cast<u32>(fmt),
      .prim = static_cast<u32>(prim),
      .vtxCount = vtxCount,
      .vtxSize = vtxSize,
      .pose = static_cast<u32>(sItemPoses.size() - 1),
  };
  const auto& state = g_gxState;
  const auto& m = state.pnMtx[std::min<u32>(state.currentPnMtx, MaxPnMtx - 1)].pos;
  DrawRecord layout;
  u32 uvOffset;
  if (vtxCount != 0 && vtxSize != 0 && std::memcmp(&m, IdentityMatrix, sizeof(IdentityMatrix)) == 0 &&
      position_layout(fmt, layout, uvOffset)) {
    draw.placed = true;
    draw.first = static_cast<u32>(sPosePositions.size());
    const u8 size = layout.posType == GX_F32 ? 4 : layout.posType >= GX_U16 ? 2 : 1;
    sPosePositions.resize(draw.first + size_t(3) * vtxCount);
    float* out = sPosePositions.data() + draw.first;
    for (u32 v = 0; v < vtxCount; ++v) {
      const u8* p = data + v * vtxSize + layout.posOffset;
      for (u32 c = 0; c < 3; ++c) {
        *out++ = c < layout.posCount ? read_comp(p + c * size, layout.posType, layout.posFrac) : 0.f;
      }
    }
  } else {
    draw.matrices = static_cast<u32>(sPoseMatrices.size());
    auto& kept = sPoseMatrices.emplace_back();
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      kept.pos[i] = state.pnMtx[i].pos;
      kept.nrm[i] = state.pnMtx[i].nrm;
    }
  }
  sPosesByPlace[PlaceInItem{sItem, sPartOrder, sPart}].push_back(static_cast<u32>(sPoseDraws.size()));
  sPoseDraws.push_back(draw);
}

// The pose of a draw the first decode has come to: the draw made at the same place of the item
// while it was posed, when it is of the same shape.
static s32 take_pose(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize) noexcept {
  if (sItem == 0 || !sPosedItems.contains(sItem)) {
    return -1;
  }
  const PlaceInItem place{sItem, sPartOrder, sPart};
  const auto found = sPosesByPlace.find(place);
  if (found == sPosesByPlace.end()) {
    return -1;
  }
  const u32 at = sPosesTaken[place]++;
  if (at >= found->second.size()) {
    return -1;
  }
  const PoseDraw& pose = sPoseDraws[found->second[at]];
  return pose.fmt == static_cast<u32>(fmt) && pose.prim == static_cast<u32>(prim) && pose.vtxCount == vtxCount &&
                 pose.vtxSize == vtxSize
             ? static_cast<s32>(found->second[at])
             : -1;
}

static const u8* blended_vertices(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* data) noexcept {
  sCrossPending = false;
  sTexturesPending = false;
  if (!sRecording && !sReplaying) {
    return data;
  }
  ++sPrimIndex;
  if (sRecording) {
    sDrawPose = take_pose(prim, fmt, vtxCount, vtxSize);
    if (sTask != 0) {
      ++sTaskDraws[sTask];
      ++sTickDrawsInTask;
    }
    sTickDrawsUnderView += draw_view() >= 0;
  }
  DrawRecord probe;
  u32 uvOffset;
  if (!sRecording) {
    // A replay needs only whether the draw has a position of its own (position_layout's
    // answer): the rest of its layout is in its record. Walking every attribute for it was
    // 0.6% of the game thread on an Odin 2 Portal in the opening's busiest stretch.
    const auto posDesc = g_gxState.vtxDesc[GX_VA_POS];
    const u32 posCount = comp_cnt_count(GX_VA_POS, g_gxState.vtxFmts[fmt].attrs[GX_VA_POS].cnt);
    if (vtxCount == 0 || vtxSize == 0 || posDesc != GX_DIRECT || (posCount != 2 && posCount != 3)) {
      return data;
    }
  } else if (vtxCount == 0 || vtxSize == 0 || !position_layout(fmt, probe, uvOffset)) {
    if (probe.uvCount != 0) {
      ++sUvUnpaired;
    }
    return data;
  }
  const u32 index = sDrawIndex++;
  if (sRecording) {
    probe.key = DrawKey{
        .fmt = static_cast<u32>(fmt),
        .prim = static_cast<u32>(prim),
        .vtxCount = vtxCount,
        .vtxSize = vtxSize,
    };
    u64 h = 0xCBF29CE484222325ull;
    if (uvOffset < vtxSize) {
      for (u32 v = 0; v < vtxCount; ++v) {
        h = fnv(h, data + v * vtxSize + uvOffset, vtxSize - uvOffset);
      }
    }
    probe.key.uvHash = h;
    probe.first = static_cast<u32>(sPositions.size());
    float lo[3] = {INFINITY, INFINITY, INFINITY};
    float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    const u8 size = probe.posType == GX_F32 ? 4 : probe.posType >= GX_U16 ? 2 : 1;
    sPositions.resize(probe.first + size_t(3) * vtxCount); // grown once, not a float at a time
    float* out = sPositions.data() + probe.first;
    for (u32 v = 0; v < vtxCount; ++v) {
      const u8* p = data + v * vtxSize + probe.posOffset;
      for (u32 c = 0; c < 3; ++c) {
        const float value = c < probe.posCount ? read_comp(p + c * size, probe.posType, probe.posFrac) : 0.f;
        *out++ = value;
        lo[c] = std::min(lo[c], value);
        hi[c] = std::max(hi[c], value);
      }
    }
    probe.posHash = fnv(0xCBF29CE484222325ull, &sPositions[probe.first], sizeof(float) * 3 * vtxCount);
    float r2 = 0.f;
    for (u32 c = 0; c < 3; ++c) {
      probe.centroid[c] = 0.5f * (lo[c] + hi[c]);
      r2 += 0.25f * (hi[c] - lo[c]) * (hi[c] - lo[c]);
    }
    probe.radius = std::sqrt(r2);
    probe.stages = static_cast<u8>(g_gxState.numTevStages);
    probe.additive = g_gxState.blendMode == GX_BM_BLEND && g_gxState.blendFacDst == GX_BL_ONE;
    probe.solid = g_gxState.depthUpdate;
    probe.sheer = g_gxState.blendMode == GX_BM_BLEND && g_gxState.blendFacDst != GX_BL_ONE && !probe.solid;
    probe.cull = static_cast<u8>(g_gxState.cullMode);
    if (g_gxState.projType == GX_PERSPECTIVE) {
      // A point z before the eye is cut where its depth is under -w: a*-z + b < -z.
      const auto& row = g_gxState.proj.m2;
      probe.nearPlane = -row[3] / (1.f - row[2]);
      probe.slope[0] = 1.f / g_gxState.proj.m0[0];
      probe.slope[1] = 1.f / g_gxState.proj.m1[1];
    }
    probe.raw = static_cast<u32>(sRaw.size());
    {
      u64 h = 0xCBF29CE484222325ull;
      for (u32 v = 0; v < vtxCount; ++v) {
        for (u8 k = 0; k < probe.clrCount; ++k) {
          int c[4];
          int most[4];
          read_color(data + v * vtxSize + probe.clrOffset[k], probe.clrType[k], c, most);
          h = fnv(h, c, sizeof(c));
        }
      }
      probe.clrHash = h;
    }
    probe.view = draw_view();
    probe.item = sItem;
    probe.task = sTask;
    probe.part = sPart;
    probe.order = sPartOrder;
    probe.place = sPrimIndex;
    {
      const auto& m = g_gxState.pnMtx[std::min<u32>(g_gxState.currentPnMtx, MaxPnMtx - 1)].pos;
      probe.identity = std::memcmp(&m, IdentityMatrix, sizeof(IdentityMatrix)) == 0;
    }
    if (sDrawPose >= 0 && sPoseDraws[sDrawPose].placed) {
      probe.pose = sDrawPose;
    }
    sRaw.insert(sRaw.end(), data, data + static_cast<size_t>(vtxCount) * vtxSize);
    if (sTunables.faceCheck != 0.f && sFacing.how == AURORA_REPLAY_FACING_NONE && probe.view >= 0 &&
        faces_camera(&sPositions[probe.first], vtxCount)) {
      ++sTaskUnmarked[sTask];
    }
    if (sName != 0) {
      // Only what is laid over the picture, or what the game says to name all the same (lightning writes depth).
      // A solid thing's piece pairs as before, but keeps its number.
      const u32 part = sNamePart++;
      if (!g_gxState.depthUpdate || sNameAnyDepth) {
        probe.name = sName;
        probe.namePart = part;
        probe.slides = sNameSlides;
      }
    }
    sDraws.push_back(probe);
    sTexturesPending = true;
    return data;
  }
  // Replay: the same stream from the same state, so the same draw at the same index. At
  // motion and looks 1 the draw is the tick's own (exactly: a blend there would add
  // rounding), and so is whichever of the two is at 1.
  BodyPose* const body = task_pose(sTask);
  const float t = motion_of(body);
  if (sCut || sTunables.blend == 0.f || sTunables.vertices == 0.f || (t == 1.f && sLooks == 1.f) || still() ||
      index >= sDraws.size()) {
    return data;
  }
  const DrawRecord& cur = sDraws[index];
  if (cur.key.fmt != static_cast<u32>(fmt) || cur.key.prim != static_cast<u32>(prim) ||
      cur.key.vtxCount != vtxCount || cur.key.vtxSize != vtxSize ||
      (cur.match < 0 && (cur.pose < 0 || body != nullptr))) {
    return data;
  }
  const bool paired = cur.match >= 0; // otherwise it has a pose it goes straight on from
  const DrawRecord& prev = paired ? sPrevDraws[cur.match] : cur;
  sVertexScratch.assign(data, data + static_cast<size_t>(vtxCount) * vtxSize);
  const u8 size = cur.posType == GX_F32 ? 4 : cur.posType >= GX_U16 ? 2 : 1;
  // camera=1: a draw blended in world space reads its world positions, and each blended
  // position is put back under the tick's view (place() then puts the draw under the
  // picture's camera).
  const bool world = cur.world && (body != nullptr ? sInWorld : sCameraBlend);
  const float* curAt = (world ? sWorldPositions : sPositions).data() + cur.first;
  const float* prevAt = paired ? (world ? sPrevWorldPositions : sPrevPositions).data() + prev.first : curAt;
  // A posed body's draw blends with the body's move taken out (BodyPose), and not at all where
  // that cannot be.
  const bool still = body != nullptr && (!world || !body->carried);
  BodyFit fit;
  if (cur.rigid) {
    fit.rigid = true;
    std::copy_n(cur.axis, 3, fit.axis);
    fit.angle = cur.angle;
    std::copy_n(cur.pivot, 3, fit.pivot);
    fit.slide = cur.slide;
  }
  if (body != nullptr && !still && t != 1.f) {
    sCarriedScratch.resize(size_t(3) * vtxCount);
    for (u32 v = 0; v < vtxCount; ++v) {
      transform_point(body->carry, prevAt + v * 3, &sCarriedScratch[v * 3]);
    }
    prevAt = sCarriedScratch.data();
    // A draw that blends straight (its seams parted, or it turned too little) does here too.
    if (cur.rigid) {
      const auto [found, isNew] = body->fits.try_emplace(index);
      if (isNew) {
        fit_rigid(found->second, prevAt, curAt, vtxCount);
      }
      fit = found->second;
    }
  }
  // The draw's layout and turn in locals: the writes go through bytes, which may be
  // anything, so read from the record they would be read again for every vertex.
  const u32 posCount = cur.posCount;
  const u8 posType = cur.posType;
  const u8 posFrac = cur.posFrac;
  const u32 posOffset = cur.posOffset;
  const auto put = [&](u8* p, const float* value) {
    float viewed[3];
    if (world) {
      transform_point(sRelViews[cur.view], value, viewed);
      value = viewed;
    }
    if (posType == GX_F32) {
      // write_comp's F32 case, in place: most positions are floats, and the call per component
      // was 1% of the game thread on the Valuan ship's deck.
      for (u32 c = 0; c < posCount; ++c) {
        u32 bits;
        std::memcpy(&bits, &value[c], 4);
        bits = __builtin_bswap32(bits);
        std::memcpy(p + c * 4, &bits, 4);
      }
      return;
    }
    for (u32 c = 0; c < posCount; ++c) {
      write_comp(p + c * size, posType, posFrac, value[c]);
    }
  };
  if (t == 1.f || (cur.world && !world) || still) {
    // Positions where the tick has them (only the looks are blended).
  } else if (cur.lens != LensClear && body == nullptr) {
    // Held where one of the ticks has them.
    if (cur.lens == LensThen && t < 1.f) {
      for (u32 v = 0; v < vtxCount; ++v) {
        put(sVertexScratch.data() + v * vtxSize + posOffset, prevAt + v * 3);
      }
    }
  } else if (cur.pose >= 0) {
    // Through where the pose put them half way (aurora_replay_pose): the curve through the
    // three places, and on ahead of the tick straight on from the last half of it. The pose
    // stands where the item does in this tick, as a carried body's draws all do; otherwise it
    // goes to where the item is half way.
    const PoseDraw& pose = sPoseDraws[cur.pose];
    const ItemPose& item = sItemPoses[pose.pose];
    Affine move = world ? sRelInverses[cur.view] : from_flat(IdentityMatrix);
    if (body == nullptr) {
      move = world ? compose(*item.world, move) : item.viewed;
    }
    const bool onward = t > 1.f || pose.onward;
    const float wa = onward ? 0.f : (2.f * t - 1.f) * (t - 1.f);
    const float wm = onward ? 2.f - 2.f * t : 4.f * t * (1.f - t);
    const float wb = onward ? 2.f * t - 1.f : t * (2.f * t - 1.f);
    u8* scratch = sVertexScratch.data();
    for (u32 v = 0; v < vtxCount; ++v) {
      const float* a = prevAt + v * 3;
      const float* b = curAt + v * 3;
      float m[3];
      transform_point(move, &sPosePositions[pose.first + v * 3], m);
      float value[3];
      for (u32 c = 0; c < 3; ++c) {
        value[c] = wa * a[c] + wm * m[c] + wb * b[c];
      }
      put(scratch + v * vtxSize + posOffset, value);
    }
    ++sStats.drawsPosed;
  } else if (fit.rigid) {
    // Along the screw: each position turns by t of the angle about the axis through the
    // pivot and slides t of the way along it; what the rigid turn leaves unexplained (the
    // residual) is added in proportion, so t = 0 and t = 1 give the two ticks exactly, and
    // above 1 the turn carries on along the same arc.
    const M3 full = axis_angle(fit.axis, fit.angle);
    const M3 part = axis_angle(fit.axis, fit.angle * t);
    const float pivot[3] = {fit.pivot[0], fit.pivot[1], fit.pivot[2]};
    const float axis[3] = {fit.axis[0], fit.axis[1], fit.axis[2]};
    const float slide = fit.slide;
    u8* scratch = sVertexScratch.data();
    for (u32 v = 0; v < vtxCount; ++v) {
      u8* p = scratch + v * vtxSize + posOffset;
      const float* a = prevAt + v * 3;
      const float* b = curAt + v * 3;
      const float rel[3] = {a[0] - pivot[0], a[1] - pivot[1], a[2] - pivot[2]};
      float turned[3];
      float partly[3];
      apply(full, rel, turned);
      apply(part, rel, partly);
      float value[3] = {};
      for (u32 c = 0; c < posCount; ++c) {
        const float fitted = turned[c] + pivot[c] + slide * axis[c];
        value[c] = partly[c] + pivot[c] + t * slide * axis[c] + t * (b[c] - fitted);
      }
      put(p, value);
    }
  } else {
    u8* scratch = sVertexScratch.data();
    for (u32 v = 0; v < vtxCount; ++v) {
      u8* p = scratch + v * vtxSize + posOffset;
      const float* a = prevAt + v * 3;
      const float* b = curAt + v * 3;
      float value[3] = {};
      for (u32 c = 0; c < posCount; ++c) {
        value[c] = a[c] + (b[c] - a[c]) * t;
      }
      put(p, value);
    }
  }
  // A flat picture's depth is the order its pieces are laid in, not a place: this tick's, for all of them. A menu
  // plate that changed layer had its depth blended (90.8 to 87.8) while the letters on it, new to the layer, were
  // drawn at the new one, behind it: the title went blank for a picture ("Change Crew", crew-change, tick 2558).
  if (sTunables.layers != 0.f && posCount == 3 && g_gxState.projType == GX_ORTHOGRAPHIC && cur.view < 0) {
    const auto& m = g_gxState.pnMtx[std::min<u32>(g_gxState.currentPnMtx, MaxPnMtx - 1)].pos;
    if (m.m0[2] == 0.f && m.m1[2] == 0.f) { // its third coordinate is depth alone
      for (u32 v = 0; v < vtxCount; ++v) {
        const size_t at = static_cast<size_t>(v) * vtxSize + posOffset + size_t(2) * size;
        std::memcpy(sVertexScratch.data() + at, data + at, size);
      }
    }
  }
  if (!paired) {
    return sVertexScratch.data(); // its colours and texture coordinates have nothing to blend with
  }
  // Vertex colours (the screen fade's quad), unless a channel jumps (a switch, not a fade).
  // They follow the looks: a fade is never extrapolated.
  if (sTunables.colors != 0.f && sLooks != 1.f && cur.clrCount != 0 && prev.clrCount == cur.clrCount) {
    bool blendable = true;
    for (u32 k = 0; k < cur.clrCount && blendable; ++k) {
      blendable = prev.clrType[k] == cur.clrType[k] && prev.clrOffset[k] == cur.clrOffset[k];
      for (u32 v = 0; v < vtxCount && blendable; ++v) {
        int ca[4], cb[4], max[4];
        read_color(&sPrevRaw[prev.raw + v * vtxSize + cur.clrOffset[k]], cur.clrType[k], ca, max);
        read_color(data + v * vtxSize + cur.clrOffset[k], cur.clrType[k], cb, max);
        for (int c = 0; c < 4; ++c) {
          if (std::abs(cb[c] - ca[c]) > sTunables.colorMax * max[c]) {
            blendable = false;
          }
        }
      }
    }
    bool changed = false;
    for (u32 k = 0; k < cur.clrCount && blendable; ++k) {
      for (u32 v = 0; v < vtxCount; ++v) {
        int ca[4], cb[4], max[4], out[4];
        read_color(&sPrevRaw[prev.raw + v * vtxSize + cur.clrOffset[k]], cur.clrType[k], ca, max);
        read_color(data + v * vtxSize + cur.clrOffset[k], cur.clrType[k], cb, max);
        for (int c = 0; c < 4; ++c) {
          out[c] = static_cast<int>(std::lround(ca[c] + (cb[c] - ca[c]) * sLooks));
          changed |= ca[c] != cb[c];
        }
        write_color(sVertexScratch.data() + v * vtxSize + cur.clrOffset[k], cur.clrType[k], out);
      }
    }
    sStats.colorsBlended += changed;
  }
  // Texture coordinates that moved a little (a scroll), the short way round a wrap. A scroll
  // is motion: ahead of the tick it carries on.
  if (sTunables.uvs != 0.f && t != 1.f && cur.uvMode == UvMoved) {
    for (u32 k = 0; k < cur.uvCount; ++k) {
      const u8 type = cur.uvType[k];
      const u8 frac = cur.uvFrac[k];
      for (u32 v = 0; v < vtxCount; ++v) {
        for (u32 c = 0; c < cur.uvComps[k]; ++c) {
          const float a = read_comp(uv_at(&sPrevRaw[prev.raw + v * vtxSize], cur, k, c), type, frac);
          const float b = read_comp(uv_at(data + v * vtxSize, cur, k, c), type, frac);
          write_comp(const_cast<u8*>(uv_at(sVertexScratch.data() + v * vtxSize, cur, k, c)), type, frac,
                     a + short_way(b - a) * t);
        }
      }
    }
    ++sStats.uvsBlended;
  }
  // An additive flipbook that stepped a cell: drawn twice, the previous tick's cell fading
  // out as this one fades in (its positions and colours are this picture's either way).
  const bool swapped = cur.uvMode == UvSwapped && cur.texCount != 0 && cur.texCount == prev.texCount;
  if (sTunables.crossfade != 0.f && (cur.uvMode == UvStepped || swapped) && cur.additive && prev.additive &&
      sLooks > 0.f && sLooks < 1.f) {
    sCrossScratch = sVertexScratch;
    for (u32 k = 0; k < cur.uvCount; ++k) {
      const u8 size = cur.uvType[k] == GX_F32 ? 4 : cur.uvType[k] >= GX_U16 ? 2 : 1;
      for (u32 v = 0; v < vtxCount; ++v) {
        std::memcpy(sCrossScratch.data() + v * vtxSize + cur.uvOffset[k],
                    &sPrevRaw[prev.raw + v * vtxSize + cur.uvOffset[k]], static_cast<size_t>(size) * cur.uvComps[k]);
      }
    }
    sCrossPending = true;
    sCrossWeight = sLooks;
    sCrossPrev = swapped ? &prev : nullptr;
  }
  ++sStats.drawsBlended;
  return sVertexScratch.data();
}

void blend_uniform(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept;
void relight() noexcept;
void place() noexcept;

void before_uniform(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept {
  if (sRecording) {
    const Key key = current_key(prim, fmt, vtxCount);
    const u64 hash = state_hash(key);
    const auto it = sCurrentByHash.find(hash);
    if (sBuilds.empty() || sBuilds.back() != sPrimIndex) {
      sBuilds.push_back(sPrimIndex);
      sBuildRecords.push_back(it != sCurrentByHash.end() ? it->second : static_cast<u32>(sCurrent.size()));
    }
    if (it != sCurrentByHash.end()) {
      auto& shared = sCurrent[it->second];
      if (shared.item != sItem) {
        shared.item = SharedItem;
        shared.part = 0;
        shared.pose = -1;
      } else if (shared.part != sPart) {
        shared.part = 0;
      }
      if (shared.name != sName) {
        for (const u64 name : {shared.name, sName}) {
          if (name != 0) {
            sSharedNames.push_back(name);
          }
        }
        shared.name = 0;
      }
    } else {
      Record r{.key = key};
      r.state = state_hash(Key{});
      r.view = draw_view();
      r.item = sItem;
      r.part = sPart;
      r.name = sName;
      r.namePart = sNamePart >> PartShift;
      if (sDrawPose >= 0 && !sPoseDraws[sDrawPose].placed) {
        r.pose = sDrawPose;
      }
      save_matrices(r.m);
      save_look(r.look);
      if (sTunables.debug != 0.f) {
        const auto array_hash = [](GXAttr attr) {
          const auto& a = g_gxState.arrays[attr];
          const auto desc = g_gxState.vtxDesc[attr];
          if ((desc != GX_INDEX8 && desc != GX_INDEX16) || a.data == nullptr) {
            return u64{0};
          }
          return fnv(0xCBF29CE484222325ull, a.data, std::min<size_t>(a.size, 65536));
        };
        r.uvData = array_hash(GX_VA_TEX0) ^ array_hash(GX_VA_TEX1) * 31;
        r.clrData = array_hash(GX_VA_CLR0);
      }
      u64 tex = 0xCBF29CE484222325ull;
      for (u32 stage = 0; stage < g_gxState.numTevStages; ++stage) {
        const u32 map = g_gxState.tevStages[stage].texMapId & 0xFF;
        if (map < MaxTextures) {
          tex = fnv(tex, &g_gxState.loadedTextures[map].data, sizeof(void*));
        }
      }
      r.textures = tex;
      sCurrentByHash.emplace(hash, static_cast<u32>(sCurrent.size()));
      sCurrent.push_back(r);
    }
    return;
  }
  if (!sReplaying) {
    return;
  }
  blend_uniform(prim, fmt, vtxCount);
  relight();
  place();
}

// What blend_uniform wrote for one record in one picture. A record is a distinct state
// (matrices, colours, fog, texture matrices) and many draws share one: in the opening about
// 1,000 uniform builds a picture blend some 55 records. The blend depends only on the record,
// its match and the picture (motion, looks, views), and the body its task is posed as, so the
// first build of a record in a picture works it out and the others copy what it wrote.
struct BlendMemo {
  u64 picture = 0; // sBlendPicture when written; 0 never
  u64 body = 0;    // the posed task it was written for (BodyPose), 0 none
  bool matrices = false;
  bool proj = false;
  bool colors = false;
  bool fog = false;
  bool texMatrices = false;
  bool looksBlended = false;
  decltype(GXState::pnMtx) pnMtx;
  decltype(GXState::proj) projMtx;
  decltype(GXState::colorRegs) colorRegs;
  decltype(GXState::kcolors) kcolors;
  std::array<decltype(ColorChannelState::matColor), MaxColorChannels> mat;
  std::array<decltype(ColorChannelState::ambColor), MaxColorChannels> amb;
  decltype(FogState::color) fogColor;
  float fogA;
  float fogB;
  float fogC;
  decltype(GXState::texMtxs) texMtxs;
  decltype(GXState::ptTexMtxs) ptTexMtxs;
};
std::vector<BlendMemo> sBlendMemos; // by record
u64 sBlendPicture = 0;              // counts replays: each picture's memos are its own

// The record of a uniform that the tick did not build at this draw, -1 when it built one here or the state is not that
// of the uniform before. The tick drew it with the uniform that stood, the record of the first draw of its run, and a
// record is found by its draw's vertex count as well as its state: looked up as itself, a strip of another length than
// the first had none and stayed where the tick has it, while the rest of its sheet went half way. The world map's cloud
// sheets came apart so, a strip of clear sky and thin lines between them, for as long as the ship turned (the map tour's
// card-crash, ticks 4229 to 4250).
s32 standing_record() noexcept {
  if (sTunables.standing == 0.f || sStanding < 0) {
    return -1;
  }
  while (sBuildCursor < sBuilds.size() && sBuilds[sBuildCursor] < sPrimIndex) {
    ++sBuildCursor;
  }
  if (sBuildCursor < sBuilds.size() && sBuilds[sBuildCursor] == sPrimIndex) {
    return -1;
  }
  return sCurrent[sStanding].state == state_hash(Key{}) ? sStanding : -1;
}

// The record a replay's uniform is blended by, -1 none: the one that stood, or the first decode's with the draw's key
// and state.
s32 uniform_record(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept {
  if (const s32 standing = standing_record(); standing >= 0) {
    return standing;
  }
  const Key key = current_key(prim, fmt, vtxCount);
  const auto it = sCurrentByHash.find(state_hash(key));
  if (it == sCurrentByHash.end()) {
    ++sStats.unknown;
    return -1;
  }
  if (sCurrent[it->second].key != key) {
    return -1;
  }
  sStanding = static_cast<s32>(it->second);
  return sStanding;
}

// A replay's blend of the uniform about to be built, from its record (uniform_record).
void blend_uniform(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept {
  const BodyPose* const body = task_pose(sTask);
  const float t = motion_of(body);
  if (sCut || sTunables.blend == 0.f || (t == 1.f && sLooks == 1.f) || still()) {
    return;
  }
  const s32 index = uniform_record(prim, fmt, vtxCount);
  if (index < 0 || sCurrent[index].match < 0) {
    return;
  }
  const Record& cur = sCurrent[index];
  const Record& prev = sPrevious[cur.match];
  auto& state = g_gxState;
  if (sBlendMemos.size() < sCurrent.size()) {
    sBlendMemos.resize(sCurrent.size());
  }
  BlendMemo& memo = sBlendMemos[index];
  const u64 bodyTask = body != nullptr ? sTask : 0;
  if (memo.picture == sBlendPicture && memo.body == bodyTask) {
    swap_begin((memo.matrices ? SwapMatrices : 0) | (memo.proj ? SwapProj : 0) | (memo.colors ? SwapColors : 0) |
               (memo.fog ? SwapFog : 0) | (memo.texMatrices ? SwapTex : 0));
    if (memo.matrices) {
      state.pnMtx = memo.pnMtx;
    }
    if (memo.proj) {
      state.proj = memo.projMtx;
    }
    if (memo.colors) {
      state.colorRegs = memo.colorRegs;
      state.kcolors = memo.kcolors;
      for (u32 i = 0; i < MaxColorChannels; ++i) {
        state.colorChannelState[i].matColor = memo.mat[i];
        state.colorChannelState[i].ambColor = memo.amb[i];
      }
    }
    if (memo.fog) {
      state.fog.color = memo.fogColor;
      state.fog.a = memo.fogA;
      state.fog.b = memo.fogB;
      state.fog.c = memo.fogC;
    }
    if (memo.texMatrices) {
      state.texMtxs = memo.texMtxs;
      state.ptTexMtxs = memo.ptTexMtxs;
    }
    sStats.looksBlended += memo.looksBlended;
    ++sStats.blended;
    return;
  }
  memo = BlendMemo{};
  memo.picture = sBlendPicture;
  memo.body = bodyTask;
  // Blend from where the draw was a tick ago (t = 0) to where it is now (t = 1), or carry
  // on ahead of it (t above 1). At 1 the state already holds the tick's own matrices.
  const float lt = sLooks;
  const auto& turns = sTurns[index];
  // A record with a pose goes by it: from the previous tick's matrix to the pose's, and from
  // there to this tick's.
  const PoseMatrices* const pose = cur.pose >= 0 ? &sPoseMatrices[sPoseDraws[cur.pose].matrices] : nullptr;
  const ItemPose* const posed = cur.pose >= 0 ? &sItemPoses[sPoseDraws[cur.pose].pose] : nullptr;
  const auto through = [t](const Affine& a, const Affine& half, const Affine& b) {
    return t < 0.5f ? blend_matrix(a, half, prepare_turn(a, half), 2.f * t)
                    : blend_matrix(half, b, prepare_turn(half, b), 2.f * t - 1.f);
  };
  sStats.drawsPosed += pose != nullptr && t != 1.f;
  if (t != 1.f && cur.world) {
    // camera=1: blended in world space (where the record's turns were worked out) and put
    // back under the tick's view; place() then puts it under the picture's camera.
    // A posed body's blend with its move taken out, or not at all (as in vertices()).
    if (body != nullptr ? sInWorld && body->carried : sCameraBlend) {
      swap_begin(SwapMatrices);
      const auto& wa = sPrevWorldRecords[cur.match];
      const auto& wb = sWorldRecords[index];
      const Affine& view = sRelViews[cur.view];
      for (u32 i = 0; i < MaxPnMtx; ++i) {
        if (body != nullptr) {
          const Affine pos = compose(body->carry, wa.pos[i]);
          const Affine nrm = compose(body->carry, wa.nrm[i], true);
          if (pose != nullptr) {
            const Affine& seen = sRelInverses[cur.view];
            state.pnMtx[i].pos = compose(view, through(pos, compose(seen, pose->pos[i]), wb.pos[i]));
            state.pnMtx[i].nrm = compose(view, through(nrm, compose(seen, pose->nrm[i], true), wb.nrm[i]), true);
            continue;
          }
          state.pnMtx[i].pos = compose(view, blend_matrix(pos, wb.pos[i], prepare_turn(pos, wb.pos[i]), t));
          state.pnMtx[i].nrm = compose(view, blend_matrix(nrm, wb.nrm[i], prepare_turn(nrm, wb.nrm[i]), t), true);
          continue;
        }
        if (pose != nullptr) {
          const Affine half = compose(*posed->world, sRelInverses[cur.view]);
          state.pnMtx[i].pos = compose(view, through(wa.pos[i], compose(half, pose->pos[i]), wb.pos[i]));
          state.pnMtx[i].nrm = compose(view, through(wa.nrm[i], compose(half, pose->nrm[i], true), wb.nrm[i]), true);
          continue;
        }
        state.pnMtx[i].pos = compose(view, blend_matrix(wa.pos[i], wb.pos[i], turns[i], t));
        state.pnMtx[i].nrm = compose(view, blend_matrix(wa.nrm[i], wb.nrm[i], turns[MaxPnMtx + i], t), true);
      }
      memo.matrices = true;
    }
    if (sMotion != 1.f) { // a posed body's draws have a motion of their own; the lens does not
      swap_begin(SwapProj);
      state.proj = lerp(prev.m.proj, cur.m.proj, sMotion);
      memo.proj = true;
    }
  } else if (t != 1.f && body != nullptr) {
    if (sMotion != 1.f) { // a posed body's draws have a motion of their own; the lens does not
      swap_begin(SwapProj);
      state.proj = lerp(prev.m.proj, cur.m.proj, sMotion);
      memo.proj = true;
    }
  } else if (t != 1.f) {
    swap_begin(SwapMatrices | SwapProj);
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      if (pose != nullptr) {
        state.pnMtx[i].pos = through(prev.m.pos[i], compose(posed->viewed, pose->pos[i]), cur.m.pos[i]);
        state.pnMtx[i].nrm = through(prev.m.nrm[i], compose(posed->viewed, pose->nrm[i], true), cur.m.nrm[i]);
        continue;
      }
      state.pnMtx[i].pos = blend_matrix(prev.m.pos[i], cur.m.pos[i], turns[i], t);
      state.pnMtx[i].nrm = blend_matrix(prev.m.nrm[i], cur.m.nrm[i], turns[MaxPnMtx + i], t);
    }
    memo.matrices = true;
    state.proj = lerp(prev.m.proj, cur.m.proj, sMotion);
    memo.proj = true;
  }
  if (sTunables.colors != 0.f) {
    const Look& a = prev.look;
    const Look& b = cur.look;
    // Colours and fog follow the looks (never ahead of the tick: a fade that overshoots is
    // worse than one that is late); texture matrices (scrolls) follow the motion.
    // A pair that samples other textures is another material (or a flipbook's next texture):
    // its colours and fog are a switch, shown as the tick has them.
    if (lt != 1.f && prev.textures == cur.textures) {
      swap_begin(SwapColors);
      for (u32 i = 0; i < MaxTevRegs; ++i) {
        state.colorRegs[i] = blend_color(a.colorRegs[i], b.colorRegs[i], lt);
      }
      for (u32 i = 0; i < GX_MAX_KCOLOR; ++i) {
        state.kcolors[i] = blend_color(a.kcolors[i], b.kcolors[i], lt);
      }
      for (u32 i = 0; i < MaxColorChannels; ++i) {
        state.colorChannelState[i].matColor = blend_color(a.mat[i], b.mat[i], lt);
        state.colorChannelState[i].ambColor = blend_color(a.amb[i], b.amb[i], lt);
      }
      memo.colors = true;
      // The fog's range goes with its colour: when the colour switches, so does the range.
      if (a.fogType == b.fogType && !fog_switched(a.fogColor, b.fogColor)) {
        swap_begin(SwapFog);
        state.fog.color = blend_color(a.fogColor, b.fogColor, lt);
        state.fog.a = a.fogA + (b.fogA - a.fogA) * lt;
        state.fog.b = a.fogB + (b.fogB - a.fogB) * lt;
        state.fog.c = a.fogC + (b.fogC - a.fogC) * lt;
        memo.fog = true;
      }
    }
    if (t != 1.f) {
      swap_begin(SwapTex);
      for (u32 i = 0; i < MaxTexMtx; ++i) {
        state.texMtxs[i] = blend_tex_mtx(a.texMtxs[i], b.texMtxs[i], t);
      }
      for (u32 i = 0; i < MaxPTTexMtx; ++i) {
        state.ptTexMtxs[i] = blend_tex_mtx(a.ptTexMtxs[i], b.ptTexMtxs[i], t);
      }
      memo.texMatrices = true;
    }
    if (look_distance(a, b) != 0.f || color_distance(a.fogColor, b.fogColor) != 0.f ||
        std::memcmp(a.texMtxs.data(), b.texMtxs.data(), sizeof(a.texMtxs)) != 0 ||
        std::memcmp(a.ptTexMtxs.data(), b.ptTexMtxs.data(), sizeof(a.ptTexMtxs)) != 0) {
      ++sStats.looksBlended;
      memo.looksBlended = true;
    }
  }
  if (memo.matrices) {
    memo.pnMtx = state.pnMtx;
  }
  if (memo.proj) {
    memo.projMtx = state.proj;
  }
  if (memo.colors) {
    memo.colorRegs = state.colorRegs;
    memo.kcolors = state.kcolors;
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      memo.mat[i] = state.colorChannelState[i].matColor;
      memo.amb[i] = state.colorChannelState[i].ambColor;
    }
  }
  if (memo.fog) {
    memo.fogColor = state.fog.color;
    memo.fogA = state.fog.a;
    memo.fogB = state.fog.b;
    memo.fogC = state.fog.c;
  }
  if (memo.texMatrices) {
    memo.texMtxs = state.texMtxs;
    memo.ptTexMtxs = state.ptTexMtxs;
  }
  ++sStats.blended;
}

// aurora_replay_set_lens on a perspective projection about to be built into a uniform: the
// screen scaled about its centre by sZoom (the x and y rows, their off-centre terms with them),
// and the far plane and perspective fog moved out by sReach with the near plane kept. GX's
// perspective rows are [p0 0 p1 0], [0 p2 p3 0], [0 0 p4 p5], [0 0 -1 0] with p4 = -n/(f-n)
// and p5 = -fn/(f-n), so the depth fog reads is P - Q/D at distance D, with P = 1 - p4 and
// Q = -p5; fog's a / (b - depth) stays the same function of D under a new
// projection with a' = a Q'/Q and b' = P' + (Q'/Q)(b - P), and is K D (K = a/Q) when b = P, so
// fog that starts d further out has c' = c + K d.
void lens_projection(decltype(GXState::proj)& proj) noexcept {
  if (sZoom != 1.f) {
    proj.m0[0] *= sZoom;
    proj.m0[2] *= sZoom;
    proj.m1[1] *= sZoom;
    proj.m1[2] *= sZoom;
  }
  const float p4 = proj.m2[2];
  const float p5 = proj.m2[3];
  if (sReach != 0.f && p4 != 0.f && p4 != 1.f) {
    const float f = p5 / p4;
    const float n = -p4 * f / (1.f - p4);
    const float far = f + sReach;
    if (far > n) {
      proj.m2[2] = -n / (far - n);
      proj.m2[3] = -far * n / (far - n);
    }
  }
}

void lens(GXState& state) noexcept {
  swap_begin(SwapProj);
  auto& proj = state.proj;
  const float p4 = proj.m2[2];
  const float p5 = proj.m2[3];
  lens_projection(proj);
  const bool perspectiveFog = state.fog.type != GX_FOG_NONE && (state.fog.type & 0x08) == 0;
  const float q = -p5;
  if (perspectiveFog && q != 0.f) {
    swap_begin(SwapFog);
    const float ratio = -proj.m2[3] / q;
    const float k = state.fog.a / q;
    state.fog.b = (1.f - proj.m2[2]) + ratio * (state.fog.b - (1.f - p4));
    state.fog.a *= ratio;
    state.fog.c += k * sReach;
  }
  ++sStats.drawsPlaced;
}

// The axes a flat picture turned toward `to` (a direction in the world) stands on, as the columns
// of a rotation: across, up and toward, its up kept as near the world's as it can be. `across` is
// used when it looks straight up or down.
Affine faced_axes(const float* to, const float* across) noexcept {
  float z[3] = {to[0], to[1], to[2]};
  const float length = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
  for (auto& v : z) {
    v = length > 0.f ? v / length : 0.f;
  }
  float x[3] = {z[2], 0.f, -z[0]}; // the world's up (0 1 0) x z
  float level = std::sqrt(x[0] * x[0] + x[2] * x[2]);
  if (level < 1e-4f) {
    const float along = across[0] * z[0] + across[1] * z[1] + across[2] * z[2];
    for (int c = 0; c < 3; ++c) {
      x[c] = across[c] - along * z[c];
    }
    level = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
  }
  for (auto& v : x) {
    v = level > 0.f ? v / level : 0.f;
  }
  const float y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
  const float axes[12] = {x[0], y[0], z[0], 0.f, x[1], y[1], z[1], 0.f, x[2], y[2], z[2], 0.f};
  return from_flat(axes);
}

// The change (old view space to the picture's) for a draw that was turned toward the tick's
// camera (sFacing): its pivot goes where `delta` takes every draw, and it turns about it toward
// the picture's camera as it was turned toward the tick's.
Affine face(const Placement& p, const Affine& delta) noexcept {
  float pivot[3];
  transform_point(delta, sFacing.pivot.data(), pivot);
  float turn[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
  Affine cameraInverse;
  if (invert(p.camera, cameraInverse)) {
    // Toward the camera, in the world, as the tick's camera (inverse: view to world) and the
    // picture's have it: the view's z axis, or the line from the pivot to the eye (view space's
    // origin).
    const auto axes = [](const Affine& toWorld, const float* at) {
      const auto f = flat(toWorld);
      const float across[3] = {f[0], f[4], f[8]};
      float to[3] = {f[2], f[6], f[10]};
      if (sFacing.how == AURORA_REPLAY_FACING_EYE) {
        const float back[3] = {-at[0], -at[1], -at[2]};
        transform_direction(toWorld, back, to);
      } else if (sFacing.how == AURORA_REPLAY_FACING_UPRIGHT) {
        to[1] = 0.f;
      }
      return faced_axes(to, across);
    };
    const auto was = flat(axes(p.inverse, sFacing.pivot.data()));
    const Affine now = axes(cameraInverse, pivot);
    float back[12] = {was[0], was[4], was[8], 0.f, was[1], was[5], was[9], 0.f, was[2], was[6], was[10], 0.f};
    const auto l = flat(compose(p.camera, compose(now, compose(from_flat(back), p.inverse, true), true), true));
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        turn[r * 3 + c] = l[r * 4 + c];
      }
    }
  }
  float out[12];
  for (int r = 0; r < 3; ++r) {
    float at = pivot[r];
    for (int c = 0; c < 3; ++c) {
      out[r * 4 + c] = turn[r * 3 + c];
      at -= turn[r * 3 + c] * sFacing.pivot[c];
    }
    out[r * 4 + 3] = at;
  }
  ++sStats.drawsFaced;
  return from_flat(out);
}

// aurora_replay_relight on the uniform about to be built, in the tick's own view space (place()
// then takes the light through the change of camera).
void relight() noexcept {
  if (!sRelight) {
    return;
  }
  auto& state = g_gxState;
  const auto same = [](const Vec4<float>& a, const float* b, float within) {
    return std::abs(a.m[0] - b[0]) < within && std::abs(a.m[1] - b[1]) < within && std::abs(a.m[2] - b[2]) < within;
  };
  // A GX colour is 8 bits a channel. The fog's can be worked out again within the tick and end a
  // few steps from what an earlier draw had.
  constexpr float LightWithin = 0.003f;
  constexpr float FogWithin = 0.02f;
  bool changed = false;
  if (state.fog.type != GX_FOG_NONE && same(state.fog.color, sRelight->fogWas, FogWithin)) {
    swap_begin(SwapFog);
    std::copy_n(sRelight->fog, 3, state.fog.color.m);
    changed = true;
  }
  const s32 v = draw_view();
  if (state.projType == GX_PERSPECTIVE && v >= 0) {
    swap_begin(SwapColors);
    for (auto& channel : state.colorChannelState) {
      for (int i = 0; i < 3; ++i) {
        channel.ambColor.m[i] = std::min(channel.ambColor.m[i] * sRelight->ambient[i], 1.f);
      }
    }
    if (same(state.lights[0].color, sRelight->lightWas, LightWithin) && static_cast<size_t>(v) < sRelViews.size()) {
      swap_begin(SwapLights);
      auto& light = state.lights[0];
      const float far = std::sqrt(light.pos.x() * light.pos.x() + light.pos.y() * light.pos.y() +
                                  light.pos.z() * light.pos.z());
      float seen[3];
      // The game takes the light to view space under an object's own turned matrix, so that it turns
      // with the object: the new direction goes through the same turn, found from the old one.
      float toward[3] = {sRelight->toward[0], sRelight->toward[1], sRelight->toward[2]};
      const float* const was = sRelight->towardWas;
      if (far > 0.f && static_cast<size_t>(v) < sRelInvertible.size() && sRelInvertible[v] &&
          was[0] * was[0] + was[1] * was[1] + was[2] * was[2] > 0.5f) {
        const float at[3] = {light.pos.x(), light.pos.y(), light.pos.z()};
        float now[3];
        transform_direction(sRelInverses[v], at, now);
        const float size = std::sqrt(now[0] * now[0] + now[1] * now[1] + now[2] * now[2]);
        for (auto& c : now) {
          c /= size;
        }
        const float dot = now[0] * was[0] + now[1] * was[1] + now[2] * was[2];
        if (dot < 0.99999f) {
          if (std::abs(now[1] - was[1]) < 0.02f) { // about the upright axis, as nearly all are
            const float turn = std::atan2(now[0], now[2]) - std::atan2(was[0], was[2]);
            const float s = std::sin(turn);
            const float c = std::cos(turn);
            const float x = toward[0];
            const float z = toward[2];
            toward[0] = c * x + s * z;
            toward[2] = c * z - s * x;
          } else if (dot > -0.999f) { // the least turn that takes the one to the other
            const float k[3] = {was[1] * now[2] - was[2] * now[1], was[2] * now[0] - was[0] * now[2],
                                was[0] * now[1] - was[1] * now[0]};
            const float along = (k[0] * toward[0] + k[1] * toward[1] + k[2] * toward[2]) / (1.f + dot);
            const float x = toward[0];
            const float y = toward[1];
            const float z = toward[2];
            toward[0] = dot * x + (k[1] * z - k[2] * y) + k[0] * along;
            toward[1] = dot * y + (k[2] * x - k[0] * z) + k[1] * along;
            toward[2] = dot * z + (k[0] * y - k[1] * x) + k[2] * along;
          }
        }
      }
      transform_direction(sRelViews[v], toward, seen);
      const float length = std::sqrt(seen[0] * seen[0] + seen[1] * seen[1] + seen[2] * seen[2]); // a view can scale
      for (auto& c : seen) {
        c = length > 0.f ? c / length : 0.f;
      }
      light.pos = Vec4<float>{seen[0] * far, seen[1] * far, seen[2] * far, light.pos.w()};
      std::copy_n(sRelight->light, 3, light.color.m);
    }
    changed = true;
  }
  sStats.drawsRelit += changed;
}

// A replay's placing of the uniform about to be built: a hidden task's draws collapse to a
// point (nothing is drawn); a draw under a view whose picture camera differs from it, or of a
// task that moves, has its matrices and the lights taken through the change
// (camera x move x inverse(view)). Draws in no view, and orthographic ones, stay.
void place() noexcept {
  if (!sPlacing) {
    return;
  }
  auto& state = g_gxState;
  if ((sTask != 0 && sHidden.contains(sTask)) || (sHide2d && sTask == 0 && state.projType == GX_ORTHOGRAPHIC)) {
    swap_begin(SwapMatrices);
    for (auto& m : state.pnMtx) {
      m.pos = Affine{};
    }
    ++sStats.drawsPlaced;
    return;
  }
  const s32 v = draw_view();
  if (v < 0 || static_cast<size_t>(v) >= sPlacements.size()) {
    return;
  }
  const Placement& p = sPlacements[v];
  if (sLens && p.last) {
    lens(state);
  }
  const Affine* move = nullptr;
  if (sTask != 0 && !sMoves.empty()) {
    const auto found = sMoves.find(sTask);
    if (found != sMoves.end()) {
      move = &found->second;
    }
  }
  // A body's draws go from where it stands in the tick to where it is shown.
  const BodyPose* const posed = task_pose(sTask);
  if (!p.invertible || (!p.moved && move == nullptr && posed == nullptr)) {
    return;
  }
  const Affine delta = posed != nullptr  ? compose(p.camera, compose(posed->move, p.inverse))
                       : move != nullptr ? compose(p.camera, compose(relative_move(*move, sAnchor), p.inverse))
                                         : p.delta;
  const Affine turned = sFacing.how != AURORA_REPLAY_FACING_NONE && p.last && sCameraSet ? face(p, delta) : delta;
  swap_begin(SwapMatrices | SwapLights);
  for (auto& m : state.pnMtx) {
    m.pos = compose(turned, m.pos);
    m.nrm = compose(turned, m.nrm, true);
  }
  // The lights stand in the world, or move with a task that is moved whole; a body turns under
  // them.
  const Affine lit = posed != nullptr ? compose(p.camera, p.inverse) : delta;
  for (auto& light : state.lights) {
    float in[3] = {light.pos.x(), light.pos.y(), light.pos.z()};
    float out[3];
    transform_point(lit, in, out);
    light.pos = Vec4<float>{out[0], out[1], out[2], light.pos.w()};
    in[0] = light.dir.x();
    in[1] = light.dir.y();
    in[2] = light.dir.z();
    transform_direction(lit, in, out);
    light.dir = Vec4<float>{out[0], out[1], out[2], light.dir.w()};
  }
  ++sStats.drawsPlaced;
}

// For the picture about to be made: each view's camera (the view itself; with camera=1 the
// camera blended between the two ticks' views; the camera aurora_replay_set_camera supplied,
// for the views that are the tick's last), and whether anything is placed at all.
void prepare_placements() noexcept {
  sPlacing = false;
  sInWorld = (sTunables.camera != 0.f || sCameraApart) && !sCut && sTunables.blend != 0.f && !sViews.empty() &&
             sViews.size() == sPrevViews.size() && sRelViews.size() == sViews.size();
  sCameraBlend = sInWorld && sMotion != 1.f;
  sPlacements.assign(sRelViews.size(), Placement{});
  const bool anyMoves = !sMoves.empty();
  sLens = sZoom != 1.f || sReach != 0.f;
  for (size_t v = 0; v < sRelViews.size(); ++v) {
    Placement& p = sPlacements[v];
    p.last = std::memcmp(&sViews[v], &sViews.back(), sizeof(Affine)) == 0;
    p.invertible = sRelInvertible[v] != 0;
    if (!p.invertible) {
      continue;
    }
    p.inverse = sRelInverses[v];
    p.camera = sRelViews[v];
    bool moved = sTunables.forceView != 0.f;
    if (sCameraBlend) {
      p.camera = blend_camera(shift_view(sPrevViews[v], sAnchor), sRelViews[v], sMotion);
      moved = true;
    }
    if (sCameraSet && std::memcmp(&sViews[v], &sViews.back(), sizeof(Affine)) == 0) {
      // A camera that is the view itself leaves the draws exactly as the tick has them.
      p.camera = shift_view(sCamera, sAnchor);
      moved = sTunables.forceView != 0.f || std::memcmp(&sCamera, &sViews[v], sizeof(Affine)) != 0;
    }
    p.moved = moved;
    if (moved || anyMoves) {
      p.delta = compose(p.camera, p.inverse);
    }
    sPlacing |= moved;
  }
  for (auto& [task, body] : sPoses) {
    // Seen from the anchor, like the draws they move.
    const auto from_anchor = [](Affine m) {
      m.m0.m[3] = static_cast<float>(m.m0.m[3] - sAnchor[0]);
      m.m1.m[3] = static_cast<float>(m.m1.m[3] - sAnchor[1]);
      m.m2.m[3] = static_cast<float>(m.m2.m[3] - sAnchor[2]);
      return m;
    };
    const Affine shown = from_anchor(body.shown);
    const Affine still = from_anchor(body.current);
    Affine back;
    body.placed = !sViews.empty() && invert(still, back);
    if (body.placed) {
      body.move = compose(shown, back);
      sPlacing = true;
    }
    body.carried = body.placed && body.previous && invert(from_anchor(*body.previous), back);
    if (body.carried) {
      body.carry = compose(still, back);
    }
  }
  sPlacing |= !sHidden.empty() || (anyMoves && !sViews.empty()) || sHide2d || (sLens && !sViews.empty());
  sPlacing |= sRelight.has_value(); // a light's place depends on the view
}

namespace {
AuroraReplayStats sProbeStats{};
} // namespace

void before_uniform_probe(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount) noexcept {
  sProbeStats = sStats;
  before_uniform(prim, fmt, vtxCount);
}

void after_uniform_probe() noexcept {
  after_uniform();
  sStats = sProbeStats;
}

void after_uniform() noexcept {
  if (sSwapped == 0) {
    return;
  }
  auto& state = g_gxState;
  if (sSwapped & SwapMatrices) {
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      state.pnMtx[i].pos = sSaved.pos[i];
      state.pnMtx[i].nrm = sSaved.nrm[i];
    }
  }
  if (sSwapped & SwapProj) {
    state.proj = sSaved.proj;
  }
  if (sSwapped & SwapColors) {
    state.colorRegs = sSavedLook.colorRegs;
    state.kcolors = sSavedLook.kcolors;
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      state.colorChannelState[i].matColor = sSavedLook.mat[i];
      state.colorChannelState[i].ambColor = sSavedLook.amb[i];
    }
  }
  if (sSwapped & SwapFog) {
    state.fog.color = sSavedLook.fogColor;
    state.fog.a = sSavedLook.fogA;
    state.fog.b = sSavedLook.fogB;
    state.fog.c = sSavedLook.fogC;
  }
  if (sSwapped & SwapTex) {
    state.texMtxs = sSavedLook.texMtxs;
    state.ptTexMtxs = sSavedLook.ptTexMtxs;
  }
  if (sSwapped & SwapLights) {
    state.lights = sSavedLights;
  }
  sSwapped = 0;
}

namespace testing {

bool turn_held(std::span<const float> then, std::span<const float> half, std::span<const float> now) {
  return replay::turn_held(then.empty() ? nullptr : then.data(), half.data(), now.data(), static_cast<u32>(now.size() / 3));
}

// The pairs of the two ticks set, and everything put back.
static std::vector<s32> pairs_found(const Tunables& was, Moved* moved = nullptr, std::vector<int>* held = nullptr,
                                    float back = 0.f, std::vector<std::array<float, 3>>* then = nullptr) {
  // A camera that stands still, or draws back.
  const std::vector<std::optional<Affine>> moves{
      Affine{Vec4<float>{1.f, 0.f, 0.f, 0.f}, Vec4<float>{0.f, 1.f, 0.f, 0.f}, Vec4<float>{0.f, 0.f, 1.f, -back}}};
  u32 matched = 0;
  u32 rejected = 0;
  match_draws(matched, rejected, moves);
  if (moved != nullptr) {
    *moved = {matched, rejected, sPrevPositions};
  }
  std::vector<s32> pairs;
  for (const auto& d : sDraws) {
    pairs.push_back(d.match);
    if (held != nullptr) {
      held->push_back(d.lens);
    }
    if (then != nullptr) {
      const float* at = d.match >= 0 ? sPrevDraws[d.match].centroid : d.centroid;
      then->push_back({at[0], at[1], at[2]});
    }
  }
  sDraws.clear();
  sPrevDraws.clear();
  sPositions.clear();
  sPrevPositions.clear();
  sTunables = was;
  return pairs;
}

std::vector<s32> pair_draws(std::span<const Draw> previous, std::span<const Draw> current, bool names, Moved* moved,
                            std::vector<int>* held, float back, std::vector<std::array<float, 3>>* then, float puffs) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  sTunables.lensPuff = puffs;
  sTunables.newCamera = then != nullptr ? 1.f : 0.f;
  sTunables.byName = names ? 1.f : 0.f;
  const auto fill = [](std::span<const Draw> from, std::vector<DrawRecord>& to, std::vector<float>& positions) {
    to.clear();
    positions.clear();
    for (const auto& d : from) {
      DrawRecord r;
      r.key.vtxCount = 4;
      r.key.uvHash = d.model;
      r.posCount = 3;
      r.first = static_cast<u32>(positions.size());
      r.radius = d.radius;
      r.view = 0;
      r.name = d.name;
      r.namePart = d.part;
      r.slides = d.slides;
      r.item = d.item;
      r.identity = true;
      r.stages = 1;
      r.additive = d.additive;
      r.sheer = d.sheer;
      r.solid = d.solid;
      r.nearPlane = d.nearPlane;
      r.slope[0] = 0.52f;
      r.slope[1] = 0.43f;
      if (d.flat) {
        r.view = -1;
        r.clrCount = 1;
      }
      r.key.prim = GX_TRIANGLESTRIP;
      const float s = d.radius / std::sqrt(2.f);
      if (d.corners != decltype(d.corners){}) {
        for (const auto& c : d.corners) {
          positions.insert(positions.end(), c.begin(), c.end());
        }
      } else {
        for (const auto& [x, y] : {std::pair{-s, -s}, {s, -s}, {-s, s}, {s, s}}) {
          positions.insert(positions.end(), {d.at[0] + x, d.at[1] + y, d.at[2]});
        }
      }
      std::copy(std::begin(d.at), std::end(d.at), r.centroid);
      r.posHash = fnv(0xCBF29CE484222325ull, &positions[r.first], (positions.size() - r.first) * sizeof(float));
      to.push_back(r);
    }
  };
  fill(previous, sPrevDraws, sPrevPositions);
  fill(current, sDraws, sPositions);
  // An item is the previous tick's of the same number, when that has one.
  sItemPairs.clear();
  for (const auto& d : current) {
    for (u32 item = static_cast<u32>(sItemPairs.size()) + 1; item <= d.item; ++item) {
      const bool there = std::any_of(previous.begin(), previous.end(), [&](const Draw& p) { return p.item == item; });
      sItemPairs.push_back(there ? item : 0);
    }
  }
  for (const auto& d : current) {
    if (d.item != 0 && d.was != 0) {
      const bool grows = (d.was & AURORA_REPLAY_ITEM_GROWS) != 0;
      sItemGrows.resize(sItemPairs.size());
      sItemGrows[d.item - 1] = grows ? d.was & ~AURORA_REPLAY_ITEM_GROWS : 0;
      sItemPairs[d.item - 1] = grows ? 0 : d.was;
    }
  }
  sItemsOn = !sItemPairs.empty();
  sItemPoses.clear();
  for (const auto& d : current) {
    if (d.with != 0) {
      sItemPoses.push_back({.item = d.item, .with = d.with});
    }
  }
  sCarriedBy.clear();
  for (const auto& d : current) {
    if (d.carried != 0) {
      sCarriedBy[d.item] = d.carried;
    }
  }
  const auto pairs = pairs_found(was, moved, held, back, then);
  sItemPoses.clear();
  sCarriedBy.clear();
  sItemsOn = false;
  sItemPairs.clear();
  sItemGrows.clear();
  return pairs;
}

std::vector<std::array<float, 3>> stood(std::span<const Draw> previous, std::span<const Draw> current, float back,
                                        s32* partner) {
  std::vector<std::array<float, 3>> then;
  if (partner != nullptr) {
    Record shared{};
    shared.view = 0;
    std::memcpy(&shared.m.pos[0], IdentityMatrix, sizeof(IdentityMatrix));
    Record own = shared;
    shared.item = SharedItem;
    own.item = current.back().item;
    own.match = 0;
    sPrevious.assign(1, shared);
    sCurrent.assign(1, own);
  }
  pair_draws(previous, current, true, nullptr, nullptr, back, &then);
  if (partner != nullptr) {
    *partner = sCurrent.front().match;
    sCurrent.clear();
    sPrevious.clear();
  }
  return then;
}

std::vector<s32> pair_sets(std::span<const Set> previous, std::span<const Set> current, bool names, bool byPlace,
                           float back) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  sTunables.byName = names ? 1.f : 0.f;
  sTunables.setsByPlace = byPlace ? 1.f : 0.f;
  const auto fill = [](std::span<const Set> from, std::vector<Record>& to, std::vector<u64>& sharedNames) {
    to.clear();
    sharedNames.clear();
    for (const auto& set : from) {
      Record r{};
      r.m.pos[0] = {Vec4<float>{1.f, 0.f, 0.f, set.at[0]}, Vec4<float>{0.f, 1.f, 0.f, set.at[1]},
                    Vec4<float>{0.f, 0.f, 1.f, set.at[2]}};
      r.view = 0;
      r.item = set.item;
      r.key.posDesc = set.direct ? GX_DIRECT : GX_INDEX16;
      r.textures = set.textures;
      r.name = set.shared ? 0 : set.name;
      r.namePart = set.part;
      if (set.shared) {
        sharedNames.push_back(set.name);
      }
      to.push_back(r);
    }
  };
  fill(previous, sPrevious, sPrevSharedNames);
  fill(current, sCurrent, sSharedNames);
  const auto view = [](float z) {
    return Affine{Vec4<float>{1.f, 0.f, 0.f, 0.f}, Vec4<float>{0.f, 1.f, 0.f, 0.f}, Vec4<float>{0.f, 0.f, 1.f, z}};
  };
  sPrevViews.assign(1, view(0.f));
  sViews.assign(1, view(-back));
  for (u32 item = 1; item <= 16; ++item) {
    sItemPairs.push_back(item); // each is what it was
  }
  sPrevItemTick = 1;
  sItemTick = 2;
  match();
  sPrevItemTick.reset();
  sItemTick.reset();
  sItemPairs.clear();
  sPrevViews.clear();
  sViews.clear();
  std::vector<s32> pairs;
  for (const auto& r : sCurrent) {
    pairs.push_back(r.match);
  }
  sCurrent.clear();
  sPrevious.clear();
  sSharedNames.clear();
  sPrevSharedNames.clear();
  sTurns.clear();
  sCut = false;
  sTunables = was;
  return pairs;
}

// Sets both ticks, the same draws in each, and asks `what` with the camera's move.
template <typename What>
static auto both_ticks(std::span<const Draw> previous, std::span<const Draw> current, float cameraX, const What& what) {
  const auto fill = [](std::span<const Draw> from, std::vector<DrawRecord>& to) {
    to.clear();
    for (const auto& d : from) {
      DrawRecord r;
      r.view = 0;
      r.identity = true;
      r.match = static_cast<s32>(to.size()); // the same draws in both
      r.item = d.item;
      std::copy(std::begin(d.at), std::end(d.at), r.centroid);
      r.radius = d.radius;
      to.push_back(r);
    }
  };
  fill(previous, sPrevDraws);
  fill(current, sDraws);
  const float move[12] = {1.f, 0.f, 0.f, -cameraX, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f};
  sItemPoses.clear();
  for (const auto& d : current) {
    if (d.item != 0) {
      sItemPoses.push_back({.item = d.item, .with = d.with});
    }
  }
  const std::vector<u32> pairs = std::exchange(sItemPairs, {1, 2, 3}); // each is what it was
  const auto got = what({from_flat(move)});
  sItemPairs = pairs;
  sItemPoses.clear();
  sPrevDraws.clear();
  sDraws.clear();
  return got;
}

bool body_jumped(std::span<const Draw> previous, std::span<const Draw> current, float cameraX, float share,
                 bool cameraJumps, bool afterNewShot) {
  const float was = std::exchange(sTunables.cutNewJump, 0.8f);
  const float wasAfter = std::exchange(sTunables.cutNewJumpAfter, 0.5f);
  const bool jumped = both_ticks(previous, current, cameraX, [&](const std::vector<std::optional<Affine>>& moves) {
    return put_elsewhere(body_steps(moves), share, cameraJumps, afterNewShot);
  });
  sTunables.cutNewJump = was;
  sTunables.cutNewJumpAfter = wasAfter;
  return jumped;
}

bool stood_still(std::span<const Draw> previous, std::span<const Draw> current, float cameraX) {
  return both_ticks(previous, current, cameraX,
                    [](const std::vector<std::optional<Affine>>& moves) { return any_stood_still(moves); });
}

float body_went(std::span<const Draw> previous, std::span<const Draw> current, float cameraX) {
  return both_ticks(previous, current, cameraX,
                    [](const std::vector<std::optional<Affine>>& moves) { return body_steps(moves).sizes; });
}

std::vector<std::array<float, 3>> filled(float went) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  sTunables.poseFill = 1.f;
  constexpr float Triangle[9] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
  const auto at = [](float x) {
    return from_flat(std::array<float, 12>{1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, -50.f}.data());
  };
  // Three pieces of one item: one that was there, one with a pose alone, bent as it goes, and one with neither.
  sItemPairs = {1};
  sItemsOn = true;
  sPrevItemMatrices = {std::nullopt, at(0.f)};
  sItemMatrices = {std::nullopt, at(went)};
  sItemPoses = {{.item = 1, .view = 0}};
  const auto piece = [&](std::vector<DrawRecord>& to, std::vector<float>& positions, float x, s32 pose) {
    DrawRecord d;
    d.key.prim = GX_TRIANGLESTRIP;
    d.key.vtxCount = 3;
    d.posCount = 3;
    d.item = 1;
    d.view = 0;
    d.identity = d.solid = true;
    d.pose = pose;
    d.radius = 1.f;
    d.first = static_cast<u32>(positions.size());
    transform_point(at(x), Triangle, d.centroid);
    for (int v = 0; v < 3; ++v) {
      float p[3];
      transform_point(at(x), &Triangle[v * 3], p);
      positions.insert(positions.end(), p, p + 3);
    }
    to.push_back(d);
  };
  piece(sPrevDraws, sPrevPositions, 0.f, -1);
  piece(sDraws, sPositions, went, 0);
  piece(sDraws, sPositions, went, 1);
  piece(sDraws, sPositions, went, -1);
  sDraws[0].match = 0;
  for (const float bend : {0.f, 3.f}) {
    sPoseDraws.push_back({.vtxCount = 3, .pose = 0, .placed = true, .first = static_cast<u32>(sPosePositions.size())});
    for (int v = 0; v < 3; ++v) {
      float p[3];
      transform_point(at(went), &Triangle[v * 3], p);
      p[1] += bend;
      sPosePositions.insert(sPosePositions.end(), p, p + 3);
    }
  }
  prepare_poses();
  // Where the first corner of each stands half way.
  std::vector<std::array<float, 3>> half;
  for (const auto& d : sDraws) {
    std::array<float, 3> h{sPositions[d.first], sPositions[d.first + 1], sPositions[d.first + 2]};
    if (d.pose >= 0) {
      const auto& pose = sPoseDraws[d.pose];
      transform_point(sItemPoses[pose.pose].viewed, &sPosePositions[pose.first], h.data());
    } else if (d.match >= 0) {
      for (int c = 0; c < 3; ++c) {
        h[c] = 0.5f * (h[c] + sPrevPositions[sPrevDraws[d.match].first + c]);
      }
    }
    half.push_back(h);
  }
  sItemPairs.clear();
  sItemsOn = false;
  sPrevItemMatrices.clear();
  sItemMatrices.clear();
  sItemPoses.clear();
  sPoseDraws.clear();
  sPosePositions.clear();
  sPrevDraws.clear();
  sDraws.clear();
  sPrevPositions.clear();
  sPositions.clear();
  sPrevRaw.clear();
  sTunables = was;
  return half;
}

bool new_shot_cuts(std::span<const u32> before, std::span<const u32> now, float turn, float gone) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  const auto fill = [](std::span<const u32> items, std::vector<DrawRecord>& to) {
    to.clear();
    for (const u32 item : items) {
      DrawRecord r;
      r.view = 0;
      r.item = item;
      to.push_back(r);
    }
  };
  fill(before, sPrevDraws);
  fill(now, sDraws);
  const std::vector<u32> pairs = std::exchange(sItemPairs, {});
  for (u32 item = 1; item <= 1000; ++item) {
    sItemPairs.push_back(item); // each is what it was
  }
  sItemsOn = true;
  const bool cut = camera_jumps(turn, gone) && new_share() > sTunables.cutNew;
  sItemsOn = false;
  sItemPairs = pairs;
  sPrevDraws.clear();
  sDraws.clear();
  sTunables = was;
  return cut;
}

float inside(std::span<const Draw> previous, std::span<const Draw> current) {
  const auto fill = [](std::span<const Draw> from, std::vector<DrawRecord>& to, std::vector<float>& positions) {
    to.clear();
    positions.clear();
    for (const auto& d : from) {
      DrawRecord r;
      r.key.vtxCount = 4;
      r.key.prim = GX_TRIANGLESTRIP;
      r.posCount = 3;
      r.first = static_cast<u32>(positions.size());
      r.view = 0;
      r.item = d.item;
      r.identity = r.solid = true;
      r.radius = d.radius;
      r.nearPlane = d.nearPlane;
      r.slope[0] = 0.52f;
      r.slope[1] = 0.43f;
      std::copy(std::begin(d.at), std::end(d.at), r.centroid);
      for (const auto& c : d.corners) {
        positions.insert(positions.end(), c.begin(), c.end());
      }
      to.push_back(r);
    }
  };
  fill(previous, sPrevDraws, sPrevPositions);
  fill(current, sDraws, sPositions);
  for (size_t i = 0; i < sDraws.size(); ++i) {
    sDraws[i].match = static_cast<s32>(i); // the same draws in both
  }
  const float more = goes_inside();
  sDraws.clear();
  sPrevDraws.clear();
  sPositions.clear();
  sPrevPositions.clear();
  return more;
}

std::vector<s32> shared_partners(std::span<const SharedDraw> draws, bool lensMoved, std::vector<SharedFrom>* from) {
  Record prev{.key = {.posDesc = GX_DIRECT}};
  prev.item = SharedItem;
  sPrevious.assign(1, prev);
  sCurrent.clear();
  sDraws.clear();
  sBuilds.clear();
  sBuildRecords.clear();
  u32 place = 0;
  for (const auto& d : draws) {
    ++place;
    if (sBuildRecords.empty() || sBuildRecords.back() != d.record) {
      sBuilds.push_back(place);
      sBuildRecords.push_back(d.record);
    }
    while (sCurrent.size() <= d.record) {
      Record& r = sCurrent.emplace_back(prev);
      r.match = 0;
      r.m.proj.m0[0] = lensMoved ? 2.f + static_cast<float>(d.lens) : prev.m.proj.m0[0];
      r.m.pos[0].m0[3] = d.at;
    }
    if (d.item != 0) {
      sCurrent[d.record].item = d.item;
    }
    DrawRecord r;
    r.place = place;
    r.match = d.paired ? 0 : -1;
    if (d.positions) {
      sDraws.push_back(r);
    }
  }
  sItemsOn = true;
  drop_shared_partners();
  std::vector<s32> partners;
  if (from != nullptr) {
    from->clear();
  }
  for (const auto& r : sCurrent) {
    partners.push_back(r.match);
    if (from != nullptr) {
      const Matrices& m = r.match >= 0 ? sPrevious[r.match].m : r.m;
      from->push_back({m.pos[0].m0[3], m.proj.m0[0]});
    }
  }
  sItemsOn = false;
  sPrevious.clear();
  sCurrent.clear();
  sDraws.clear();
  sBuilds.clear();
  sBuildRecords.clear();
  return partners;
}

std::vector<s32> pair_rows(std::span<const Row> previous, std::span<const Row> current, bool sheets) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  sTunables.sheets = sheets ? 1.f : 0.f;
  const auto fill = [](std::span<const Row> from, std::vector<DrawRecord>& to, std::vector<float>& positions) {
    to.clear();
    positions.clear();
    for (const auto& row : from) {
      DrawRecord r;
      r.key.vtxCount = static_cast<u32>(row.size());
      r.posCount = 3;
      r.first = static_cast<u32>(positions.size());
      r.view = 0;
      r.identity = true;
      r.stages = 1;
      for (const auto& at : row) {
        positions.insert(positions.end(), at.begin(), at.end());
        for (int c = 0; c < 3; ++c) {
          r.centroid[c] += at[c] / static_cast<float>(row.size());
        }
      }
      for (const auto& at : row) {
        r.radius = std::max(r.radius, std::hypot(at[0] - r.centroid[0], at[1] - r.centroid[1], at[2] - r.centroid[2]));
      }
      r.posHash = fnv(0xCBF29CE484222325ull, row.data(), row.size() * sizeof(row[0]));
      to.push_back(r);
    }
  };
  fill(previous, sPrevDraws, sPrevPositions);
  fill(current, sDraws, sPositions);
  return pairs_found(was);
}

bool camera_cuts(float turn, float turnBefore, float gone, float goneBefore, bool apart) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  const bool cut = camera_cut(turn, turnBefore, gone, goneBefore, [apart] { return apart; });
  sTunables = was;
  return cut;
}

std::vector<s32> uniform_records(std::span<const Uniform> draws, bool standing) {
  const Tunables was = sTunables;
  sTunables = Tunables{};
  sTunables.standing = standing ? 1.f : 0.f;
  const auto pos = g_gxState.pnMtx[0].pos;
  const auto decode = [&](bool recording) {
    std::vector<s32> records;
    sPrimIndex = 0;
    sBuildCursor = 0;
    sStanding = -1;
    sRecording = recording;
    sReplaying = !recording;
    for (const auto& d : draws) {
      ++sPrimIndex;
      g_gxState.pnMtx[0].pos = pos;
      g_gxState.pnMtx[0].pos.m0[3] = d.state;
      if (recording && d.built) {
        before_uniform(GX_TRIANGLESTRIP, GX_VTXFMT0, d.vtxCount);
      } else if (!recording && (d.built || d.rebuilt)) {
        records.push_back(uniform_record(GX_TRIANGLESTRIP, GX_VTXFMT0, d.vtxCount));
      }
    }
    sRecording = sReplaying = false;
    return records;
  };
  decode(true);
  const auto records = decode(false);
  g_gxState.pnMtx[0].pos = pos;
  sCurrent.clear();
  sCurrentByHash.clear();
  sBuilds.clear();
  sBuildRecords.clear();
  sPrimIndex = 0;
  sStanding = -1;
  sTunables = was;
  return records;
}

} // namespace testing

} // namespace aurora::gx::replay

using namespace aurora::gx;
using namespace aurora::gx::replay;

void aurora_replay_enable(bool enabled) {
  sEnabled = enabled;
  if (!enabled) {
    sCapturing = sRecording = sReady = sResting = false;
    sCapture = {};
    sMarks = {};
    sMarkBytes = {};
    sCurrent = {};
    sPrevious = {};
    sSharedNames = {};
    sPrevSharedNames = {};
    sCurrentByHash = {};
    sDraws = {};
    sPrevDraws = {};
    sBuilds = {};
    sBuildRecords = {};
    sPositions = {};
    sPrevPositions = {};
    sRaw = {};
    sPrevRaw = {};
    sDrawTextures = {};
    sPrevDrawTextures = {};
    sArrays = {};
    sPrevArrays = {};
    sArrayGeneration += 2; // no entry carries over a clear (array_memo)
    sArrayBytes = {};
    sPrevArrayBytes = {};
    sTurns = {};
    sReads = {};
    forget_reads_seen();
    sFreed = {};
    sStitched = {};
    sViews = {};
    sPrevViews = {};
    sPrevTurns = {};
    sPrevMoves = {};
    sScreenMoves = {};
    sPrevScreenMoves = {};
    sItemPairs = {};
    sItemGrows = {};
    sItemMatrices = {};
    sPrevItemMatrices = {};
    sItemTick.reset();
    sPrevItemTick.reset();
    sTaskDraws = {};
    sHidden = {};
    sStill = {};
    sMoves = {};
    sPoses = {};
    sPosing = false;
    sItemPoses = {};
    sPoseDraws = {};
    sPosePositions = {};
    sPoseMatrices = {};
    sPosesByPlace = {};
    sPosesTaken = {};
    sPosedItems = {};
    sCarriedBy = {};
    sWorldPositions = {};
    sPrevWorldPositions = {};
    sWorldRecords = {};
    sPrevWorldRecords = {};
    sStart.reset();
    sEnd.reset();
  }
}

// AURORA_HIDDEN_FRAMES=draw draws the hidden tick frames as before (for comparisons).
static bool hidden_frames_skipped() {
  static const bool skipped = [] {
    const char* env = std::getenv("AURORA_HIDDEN_FRAMES");
    return env == nullptr || std::strcmp(env, "draw") != 0;
  }();
  return skipped;
}

void aurora_replay_begin_tick() {
  if (!sEnabled) {
    return;
  }
  aurora::sync_game_thread(); // the tick's start state is read here, not mid-way through a deferred frame
  // The tick's own frame is drawn but not shown when it is replayed (aurora_end_frame_hidden),
  // and its replays draw it again: hold its ops back so that frame can skip its passes.
  if (hidden_frames_skipped()) {
    aurora::gfx::detail::defer_frame_encoding();
  }
  sReady = false;
  sResting = false;
  sSkip = false;
  sPrevious = std::move(sCurrent);
  sCurrent.clear();
  sPrevSharedNames = std::move(sSharedNames);
  sSharedNames.clear();
  sPrevDraws = std::move(sDraws);
  sDraws.clear();
  sPrevScreenMoves = std::move(sScreenMoves);
  sScreenMoves.clear();
  sPrevPositions = std::move(sPositions);
  sPositions.clear();
  sPrevRaw = std::move(sRaw);
  sRaw.clear();
  sPrevDrawTextures = std::move(sDrawTextures);
  sDrawTextures.clear();
  sPrevArrays = std::move(sArrays);
  sArrays.clear();
  ++sArrayGeneration;
  sPrevArrayBytes = std::move(sArrayBytes);
  sArrayBytes.clear();
  sPrevViews = std::move(sViews);
  sViews.clear();
  sPrevWorldPositions = std::move(sWorldPositions);
  sWorldPositions.clear();
  sPrevWorldRecords = std::move(sWorldRecords);
  sWorldRecords.clear();
  sPrevAnchor = sAnchor;
  sPrevHasAnchor = sHasAnchor;
  sHasAnchor = false;
  sRelViews.clear();
  sRelInverses.clear();
  sRelInvertible.clear();
  sView = -1;
  sTask = 0;
  sItem = 0;
  sPart = 0;
  sPartOrder = 0;
  sItemPairs.clear();
  sItemGrows.clear();
  sPrevItemMatrices = std::move(sItemMatrices);
  sItemMatrices.clear();
  sPrevItemTick = sItemTick;
  sItemTick.reset();
  sPosing = false;
  sItemPoses.clear();
  sPoseDraws.clear();
  sPosePositions.clear();
  sPoseMatrices.clear();
  sPosesByPlace.clear();
  sPosesTaken.clear();
  sPosedItems.clear();
  sCarriedBy.clear();
  sDrawPose = -1;
  sFacing = {};
  sName = 0;
  sTaskDraws.clear();
  sTaskUnmarked.clear();
  sHidden.clear();
  sStill.clear();
  sMoves.clear();
  sRecolors.clear();
  sPoses.clear();
  sTickDrawsInTask = 0;
  sTickDrawsUnderView = 0;
  sWrittenView = false;
  sWrittenTask = 0;
  sWrittenItem = 0;
  sWrittenPart = 0;
  sWrittenPartOrder = 0;
  sWrittenFacing = {};
  sListParts.clear();
  sWrittenName = 0;
  sDrawIndex = 0;
  sPrimIndex = 0;
  sBuildCursor = 0;
  sStanding = -1;
  sUvUnpaired = 0;
  sCurrentByHash.clear();
  sBuilds.clear();
  sBuildRecords.clear();
  sCapture.clear();
  sMarks.clear();
  sMarkBytes.clear();
  sReads.clear();
  forget_reads_seen();
  sFreed.clear();
  sStart = snapshot();
  fifo::save_draw_cache(0);
  sCapturing = true;
  sRecording = true;
  note_start_state();
}

void aurora_replay_close_tick() {
  if (!sCapturing) {
    return;
  }
  fifo::drain();
  sCapturing = false;
  sRecording = false;
  merge_reads();
}

void aurora_end_frame_hidden() {
  aurora::sync_game_thread();
  // Its pictures are all drawn by the replays, the last at blend 1 (the tick itself), and each
  // replay redraws the tick's copies, so only its uploads are needed. A frame that reads
  // anything back (a depth peek, a capture) is still drawn (gfx/recording.cpp).
  aurora::gfx::detail::discard_deferred_frame();
  aurora_end_frame_present(false);
  if (!sEnabled || sStart == nullptr || sCapturing) {
    return;
  }
  sEnd = snapshot();
  fifo::save_draw_cache(1);
  match();
  sReady = true;
}

bool aurora_replay_draw(float blend) { return aurora_replay_draw_at(blend, blend); }

bool aurora_replay_draw_at(float motion, float looks) {
  if (!sReady || sSkip) {
    return false;
  }
  // Commands the game wrote after the tick closed (between ticks) belong after its end
  // state: decode them there, in this frame, and take the end state again.
  if (fifo::get_buffer_size() != 0) {
    g_gxState = *sEnd;
    fifo::restore_draw_cache(1);
    fifo::drain();
    sEnd = snapshot();
    fifo::save_draw_cache(1);
  }
  g_gxState = *sStart;
  fifo::restore_draw_cache(0);
  sFailed = false;
  sMotion = std::clamp(motion, 0.f, 2.f);
  sLooks = std::clamp(looks, 0.f, 1.f);
  prepare_placements();
  if (sPlacing) {
    g_gxState.dirty |= DirtyUniform; // the first draw's uniform is built under the placement
  }
  sDrawIndex = 0;
  sPrimIndex = 0;
  sBuildCursor = 0;
  sStanding = -1;
  ++sBlendPicture;
  sReplaying = true;
  decode(sCapture);
  sReplaying = false;
  after_uniform();
  ++sStats.replays;
  return !sFailed;
}

void aurora_replay_end_tick() {
  if (!sReady) {
    return;
  }
  g_gxState = *sEnd;
  fifo::restore_draw_cache(1);
  sReady = false;
}

void aurora_replay_rest_tick() {
  sResting = sReady;
  aurora_replay_end_tick();
}

bool aurora_replay_draw_under(float motion, float looks) {
  if (!sResting || sSkip) {
    return false;
  }
  aurora::sync_game_thread();
  fifo::drain(); // what this frame has so far; the replay then finds nothing waiting
  const auto live = snapshot();
  fifo::save_draw_cache(2);
  sReady = true;
  const bool drawn = aurora_replay_draw_at(motion, looks);
  sReady = false;
  g_gxState = *live;
  fifo::restore_draw_cache(2);
  return drawn;
}

void aurora_replay_skip_tick() {
  if (sRecording && !sSkip) {
    sSkip = true;
    ++sStats.ticksSkipped;
  }
}

void aurora_replay_mark(AuroraReplayMarkCallback callback, const void* data, size_t size) {
  if (!sCapturing || callback == nullptr || size > 256 || (size != 0 && data == nullptr)) {
    return;
  }
  // Everything the game wrote before the mark is decoded (and so kept) before it.
  fifo::drain();
  const auto at = static_cast<u32>(sMarkBytes.size());
  const auto* bytes = static_cast<const u8*>(data);
  sMarkBytes.insert(sMarkBytes.end(), bytes, bytes + size);
  sMarks.push_back({sCapture.size(), callback, at, static_cast<u32>(size)});
}

// Views and tasks go into the stream as commands (GX_AURORA_REPLAY_VIEW and _TASK), so the
// first decode and the replays meet them exactly where the game drew, without draining the
// FIFO early (a drain would decode the tick's draws sooner, and read textures the game
// rewrites later in the tick before it does). Not inside a display list, whose buffer is the
// game's and sized for the console.
void aurora_replay_view(const float* view) {
  if (!sCapturing || fifo::in_display_list()) {
    return;
  }
  // The game loads one camera many times a tick (each object tree starts from it): written
  // once until it changes.
  if (view != nullptr ? sWrittenView && std::memcmp(sWrittenViewMatrix.data(), view, sizeof(float) * 12) == 0
                      : !sWrittenView) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_VIEW);
  fifo::write_u8(view != nullptr ? 1 : 0);
  sWrittenView = view != nullptr;
  if (view != nullptr) {
    for (int i = 0; i < 12; ++i) {
      fifo::write_f32(view[i]);
      sWrittenViewMatrix[i] = view[i];
    }
  }
}

void aurora_replay_task(uint64_t task) {
  if (!sCapturing || fifo::in_display_list() || task == sWrittenTask) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_TASK);
  fifo::write_u64(task);
  sWrittenTask = task;
}

void aurora_replay_item(uint32_t item, const float* matrix) {
  if (!sCapturing || fifo::in_display_list() || item == sWrittenItem) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_ITEM);
  fifo::write_u32(item);
  fifo::write_u8(matrix != nullptr ? 1 : 0);
  for (int i = 0; matrix != nullptr && i < 12; ++i) {
    fifo::write_f32(matrix[i]);
  }
  sWrittenItem = item;
  sWrittenPart = 0;
  sWrittenPartOrder = 0;
}

bool aurora_replay_pose(AuroraReplayPose what) {
  if (!sCapturing || fifo::in_display_list()) {
    return false;
  }
  if (what == AURORA_REPLAY_POSE_LIST) {
    GXFlush(); // what waits to be sent is of the state kept, not of the list
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_POSE);
  fifo::write_u8(static_cast<u8>(what));
  return true;
}

void aurora_replay_pose_with(uint32_t item) {
  if (!sCapturing || fifo::in_display_list()) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_POSE);
  fifo::write_u8(AURORA_REPLAY_POSE_WITH);
  fifo::write_u32(item);
}

void aurora_replay_part(uint64_t part, uint32_t order) {
  if (!sCapturing) {
    return;
  }
  if (fifo::in_display_list()) {
    if (sRecordedList != nullptr) {
      sListParts[sRecordedList].push_back({fifo::display_list_size(), order, part});
    }
    return;
  }
  if (part == sWrittenPart && order == sWrittenPartOrder) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_PART);
  fifo::write_u64(part);
  fifo::write_u32(order);
  sWrittenPart = part;
  sWrittenPartOrder = order;
}

void aurora_replay_facing(AuroraReplayFacing facing, const float* pivot) {
  if (!sCapturing) {
    return;
  }
  Facing given;
  if (facing != AURORA_REPLAY_FACING_NONE && pivot != nullptr) {
    given = {static_cast<u8>(facing), {pivot[0], pivot[1], pivot[2]}};
  }
  if (fifo::in_display_list()) {
    if (sRecordedList != nullptr) {
      // Written each time it changes in the list, and always the first time: what is in force when
      // the list is called is not known here.
      auto& parts = sListParts[sRecordedList];
      const auto last = std::find_if(parts.rbegin(), parts.rend(), [](const ListPart& p) { return p.turns; });
      if (last == parts.rend() || !(last->facing == given)) {
        parts.push_back({.at = fifo::display_list_size(), .order = 0, .part = 0, .turns = true, .facing = given});
      }
    }
    return;
  }
  if (given == sWrittenFacing) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_FACING);
  fifo::write_u8(given.how);
  for (const float v : given.pivot) {
    fifo::write_f32(v);
  }
  sWrittenFacing = given;
}

void aurora_replay_item_pairs(uint32_t tick, const uint32_t* previous, uint32_t count) {
  if (!sEnabled) {
    return;
  }
  sItemPairs.assign(previous, previous + count);
  sItemGrows.clear();
  for (uint32_t i = 0; i < count; ++i) {
    if ((previous[i] & AURORA_REPLAY_ITEM_GROWS) != 0) {
      sItemGrows.resize(count);
      sItemGrows[i] = previous[i] & ~AURORA_REPLAY_ITEM_GROWS;
      sItemPairs[i] = 0; // new, to everything but grow_new_pieces
    }
  }
  sItemTick = tick;
}

void aurora_replay_name(uint64_t name, uint32_t part) {
  // Said again for each thing, the same name too: two of one name and part in a tick are no name (match_draws).
  if (!sCapturing || fifo::in_display_list() || (name == 0 && sWrittenName == 0)) {
    return;
  }
  fifo::write_u8(GX_AURORA);
  fifo::write_u16(GX_AURORA_REPLAY_NAME);
  fifo::write_u64(name);
  fifo::write_u32(part);
  sWrittenName = name;
}

void aurora_replay_hide_task(uint64_t task, bool hidden) {
  if (task == 0) {
    return;
  }
  if (hidden) {
    sHidden.insert(task);
  } else {
    sHidden.erase(task);
  }
}

void aurora_replay_still_task(uint64_t task) { sStill.insert(task); }

void aurora_replay_move_task(uint64_t task, const float* world) {
  if (task == 0) {
    return;
  }
  if (world == nullptr) {
    sMoves.erase(task);
  } else {
    sMoves[task] = from_flat(world);
  }
}

void aurora_replay_pose_task(uint64_t task, const float* previous, const float* current, const float* shown,
                             float motion) {
  if (task == 0) {
    return;
  }
  if (current == nullptr || shown == nullptr) {
    sPoses.erase(task);
    return;
  }
  BodyPose& body = sPoses[task];
  std::optional<Affine> before;
  if (previous != nullptr) {
    before = from_flat(previous);
  }
  const Affine now = from_flat(current);
  const auto same = [](const Affine& a, const Affine& b) { return std::memcmp(&a, &b, sizeof(Affine)) == 0; };
  if (before.has_value() != body.previous.has_value() || (before && !same(*before, *body.previous)) ||
      !same(now, body.current)) {
    body.fits.clear();
  }
  body.previous = before;
  body.current = now;
  body.shown = from_flat(shown);
  body.motion = std::min(motion, 2.f);
}

bool aurora_replay_picture(float* view, float* projection) {
  if (!sReplaying) {
    return false;
  }
  if (view != nullptr && !sPlacements.empty() && sPlacements.back().invertible) {
    const auto rows = flat(sPlacements.back().camera);
    for (int r = 0; r < 3; ++r) {
      std::copy_n(&rows[r * 4], 3, view + r * 3);
    }
  }
  if (projection != nullptr && sLens) {
    decltype(GXState::proj) proj;
    static_assert(sizeof(proj) == sizeof(float) * 16);
    std::memcpy(&proj, projection, sizeof(proj));
    lens_projection(proj);
    std::memcpy(projection, &proj, sizeof(proj));
  }
  return true;
}

bool aurora_replay_picture_move(float* move) {
  if (!sReplaying || !sCameraSet || sViews.empty() || std::memcmp(&sCamera, &sViews.back(), sizeof(Affine)) == 0) {
    return false;
  }
  Affine back;
  if (!invert(sViews.back(), back)) {
    return false;
  }
  const auto rows = flat(compose(sCamera, back));
  std::copy_n(rows.begin(), 12, move);
  return true;
}

void aurora_replay_relight(const AuroraReplayRelight* relight) {
  sRelight = relight != nullptr ? std::optional(*relight) : std::nullopt;
}

void aurora_replay_recolor_task(uint64_t task, const AuroraReplayRecolor* recolor) {
  if (task == 0) {
    return;
  }
  if (recolor == nullptr) {
    sRecolors.erase(task);
  } else {
    sRecolors[task] = *recolor;
  }
}

void aurora_replay_set_camera(const float* view) {
  sCameraSet = view != nullptr;
  if (view != nullptr) {
    sCamera = from_flat(view);
  }
}

void aurora_replay_camera_apart(bool apart) { sCameraApart = apart; }

void aurora_replay_set_lens(float zoom, float reach) {
  sZoom = zoom > 0.f ? zoom : 1.f;
  sReach = reach > 0.f ? reach : 0.f;
}

void aurora_replay_hide_2d(bool hidden) { sHide2d = hidden; }

uint32_t aurora_replay_task_draws(uint64_t task) {
  const auto it = sTaskDraws.find(task);
  return it != sTaskDraws.end() ? it->second : 0;
}

uint32_t aurora_replay_task_unmarked(uint64_t task) {
  const auto it = sTaskUnmarked.find(task);
  return it != sTaskUnmarked.end() ? it->second : 0;
}

bool aurora_replay_reads(const void* data, size_t size) {
  const auto begin = reinterpret_cast<uintptr_t>(data);
  const auto end = begin + size;
  // The first merged range ending after begin: it overlaps when it starts before end.
  const auto it = std::upper_bound(sReads.begin(), sReads.end(), begin,
                                   [](uintptr_t value, const auto& range) { return value < range.second; });
  return it != sReads.end() && it->first < end;
}

size_t aurora_replay_position() { return sCapturing ? sCapture.size() + fifo::published_size() : SIZE_MAX; }

void aurora_replay_set_freed(const AuroraReplayFreed* blocks, size_t count) {
  sFreed.assign(blocks, blocks + count);
}

bool aurora_replay_set_tunable(const char* name, float value) {
  const std::string_view n{name};
  if (n == "maxturn") {
    sTunables.maxTurn = value;
  } else if (n == "jumprel") {
    sTunables.jumpRel = value;
  } else if (n == "jumpabs") {
    sTunables.jumpAbs = value;
  } else if (n == "cutmin") {
    sTunables.cutMin = value;
  } else if (n == "cutfraction") {
    sTunables.cutFraction = value;
  } else if (n == "nearestmax") {
    sTunables.nearestMax = value;
  } else if (n == "vertices") {
    sTunables.vertices = value;
  } else if (n == "rotation") {
    sTunables.rotation = value;
  } else if (n == "rigid") {
    sTunables.rigid = value;
  } else if (n == "rigidmin") {
    sTunables.rigidMin = value;
  } else if (n == "colors") {
    sTunables.colors = value;
  } else if (n == "colormax") {
    sTunables.colorMax = value;
  } else if (n == "texjump") {
    sTunables.texJump = value;
  } else if (n == "uvs") {
    sTunables.uvs = value;
  } else if (n == "crossfade") {
    sTunables.crossfade = value;
  } else if (n == "debug") {
    sTunables.debug = value;
  } else if (n == "blend") {
    sTunables.blend = value;
  } else if (n == "camera") {
    sTunables.camera = value;
  } else if (n == "resync") {
    sTunables.resync = value;
  } else if (n == "pairorder") {
    sTunables.pairOrder = value;
  } else if (n == "paircamera") {
    sTunables.pairCamera = value;
  } else if (n == "forceview") {
    sTunables.forceView = value;
  } else if (n == "facecheck") {
    sTunables.faceCheck = value;
  } else if (n == "stillworld") {
    sTunables.stillWorld = value;
  } else if (n == "stillworldtol") {
    sTunables.stillWorldTol = value;
  } else if (n == "screenpairs") {
    sTunables.screenPairs = value;
  } else if (n == "screenjump") {
    sTunables.screenJump = value;
  } else if (n == "cutnew") {
    sTunables.cutNew = value;
  } else if (n == "cutnewturn") {
    sTunables.cutNewTurn = value;
  } else if (n == "cutnewmove") {
    sTunables.cutNewMove = value;
  } else if (n == "cutnewplace") {
    sTunables.cutNewPlace = value;
  } else if (n == "cutnewjump") {
    sTunables.cutNewJump = value;
  } else if (n == "cutnewjumpshare") {
    sTunables.cutNewJumpShare = value;
  } else if (n == "cutnewjumpafter") {
    sTunables.cutNewJumpAfter = value;
  } else if (n == "cutnewjumpfar") {
    sTunables.cutNewJumpFar = value;
  } else if (n == "cutinside") {
    sTunables.cutInside = value;
  } else if (n == "cutlog") {
    sTunables.cutLog = value;
  } else if (n == "cutturn") {
    sTunables.cutTurn = value;
  } else if (n == "cutturnratio") {
    sTunables.cutTurnRatio = value;
  } else if (n == "cutturnmax") {
    sTunables.cutTurnMax = value;
  } else if (n == "standing") {
    sTunables.standing = value;
  } else if (n == "cutturnswing") {
    sTunables.cutTurnSwing = value;
  } else if (n == "cutopen") {
    sTunables.cutOpen = value;
  } else if (n == "cutmove") {
    sTunables.cutMove = value;
  } else if (n == "cutmoveratio") {
    sTunables.cutMoveRatio = value;
  } else if (n == "placefar") {
    sTunables.placeFar = value;
  } else if (n == "placemost") {
    sTunables.placeMost = value;
  } else if (n == "camerascrew") {
    sTunables.cameraScrew = value;
  } else if (n == "snapjoin") {
    sTunables.snapJoin = value;
  } else if (n == "snapturn") {
    sTunables.snapTurn = value;
  } else if (n == "worldjump") {
    sTunables.worldJump = value;
  } else if (n == "worldjumpradius") {
    sTunables.worldJumpRadius = value;
  } else if (n == "items") {
    sTunables.items = value;
  } else if (n == "poses") {
    sTunables.poses = value;
  } else if (n == "samematerial") {
    sTunables.sameMaterial = value;
  } else if (n == "byname") {
    sTunables.byName = value;
  } else if (n == "setsbyplace") {
    sTunables.setsByPlace = value;
  } else if (n == "setsbyname") {
    sTunables.setsByName = value;
  } else if (n == "crossed") {
    sTunables.crossed = value;
  } else if (n == "texswap") {
    sTunables.texSwap = value;
  } else if (n == "runmotion") {
    sTunables.runMotion = value;
  } else if (n == "itemwhole") {
    sTunables.itemWhole = value;
  } else if (n == "itemcamera") {
    sTunables.itemCamera = value;
  } else if (n == "snapitem") {
    sTunables.snapItem = value;
  } else if (n == "snapmove") {
    sTunables.snapMove = value;
  } else if (n == "posefill") {
    sTunables.poseFill = value;
  } else if (n == "itemtwins") {
    sTunables.itemTwins = value;
  } else if (n == "newcamera") {
    sTunables.newCamera = value;
  } else if (n == "newplace") {
    sTunables.newPlace = value;
  } else if (n == "newaboard") {
    sTunables.newAboard = value;
  } else if (n == "itemcarried") {
    sTunables.itemCarried = value;
  } else if (n == "itemgrow") {
    sTunables.itemGrow = value;
  } else if (n == "farcamera") {
    sTunables.farCamera = value;
  } else if (n == "sheets") {
    sTunables.sheets = value;
  } else if (n == "seams") {
    sTunables.seams = value;
  } else if (n == "lens") {
    sTunables.lens = value;
  } else if (n == "lenspuff") {
    sTunables.lensPuff = value;
  } else if (n == "overlays") {
    sTunables.overlays = value;
  } else if (n == "layers") {
    sTunables.layers = value;
  } else if (n == "runfromstill") {
    sTunables.runFromStill = value;
  } else {
    return false;
  }
  return true;
}

const AuroraReplayStats* aurora_replay_stats() { return &sStats; }

extern "C" GXAuroraReadHook GXAuroraSetReadHook(GXAuroraReadHook hook) {
  return aurora::gx::replay::sReadHook.exchange(hook, std::memory_order_acq_rel);
}
