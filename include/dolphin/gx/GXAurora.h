#ifndef DOLPHIN_GXAURORA_H
#define DOLPHIN_GXAURORA_H

#include <dolphin/types.h>
#include <dolphin/gx/GXStruct.h>

#if __cplusplus
extern "C" {
#endif

//
// Subcommands for GX_AURORA.
//

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Must be followed by six f32 values: left, top, width, height, nearz, farz.
 */
#define GX_AURORA_LOAD_VIEWPORT_RENDER 0x0001

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Must be followed by four u32 values: left, top, width, height.
 */
#define GX_AURORA_LOAD_SCISSOR_RENDER 0x0002

/**
 * Loads a full 4x4 projection matrix, bypassing GXSetProjection's 6-parameter
 * hardware encoding. Must be followed by sixteen f32 values in row-major order.
 */
#define GX_AURORA_LOAD_PROJECTION_FULL 0x0003

/**
 * Aurora equivalent of CP_REG_ARRAYBASE_ID: sets the base address and size of a vertex array.
 * This command must be followed by a 64-bit memory address, 32-bit size, and 1-byte little-endian flag.
 * The index of the vertex array is given by the lowest 4 bits of the command ID,
 * e.g. writing GX_AURORA_LOAD_ARRAYBASE + 5 will set the vertex array for the sixth vertex attribute.
 * To set strides, use the normal CP_REG_ARRAYSTRIDE_ID register.
 */
#define GX_AURORA_LOAD_ARRAYBASE 0x0010

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
#define GX_AURORA_DEBUG_GROUP_PUSH 0x0020

/**
 * Pops a previously pushed debug group.
 * Followed by nothing.
 */
#define GX_AURORA_DEBUG_GROUP_POP 0x0021

/**
 * Sends a debug marker to the backend graphics API.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 */
#define GX_AURORA_DEBUG_MARKER_INSERT 0x0022

#define GX_AURORA_LOAD_TEXOBJ 0x0030

#define GX_AURORA_LOAD_TLUT 0x0031

#define GX_AURORA_DESTROY_TEXOBJ 0x0032

#define GX_AURORA_DESTROY_TLUT 0x0033

#define GX_AURORA_DESTROY_COPY_TEX 0x0034

#define GX_AURORA_LOAD_COPY_SRC 0x0035

#define GX_AURORA_LOAD_COPY_DST 0x0036

#define GX_AURORA_LOAD_COPY_DEST 0x0037

#define GX_AURORA_REQUEST_DEPTH_SNAPSHOT 0x0038

#define GX_AURORA_BEGIN_OFFSCREEN 0x0039

#define GX_AURORA_END_OFFSCREEN 0x003A

/**
 * Draw primitives with the vertex count derived from a byte length, as written by
 * GXBegin(prim, fmt, GX_AUTO). Must be followed by a u8 draw opcode (vtxfmt|prim),
 * a u32 vertex data byte length, then that many bytes of vertex data. The byte length
 * must be a whole multiple of the current vertex size or zero (no draw).
 */
#define GX_AURORA_DRAW_SIZED 0x0040

/**
 * Draw pre-merged triangles with a prebuilt index buffer, as written by the display
 * list optimizer (aurora::gx::dl::optimize). Must be followed by a u8 draw opcode
 * (vtxfmt | GX_TRIANGLES), a u16 vertex count, a u32 index count, that many u16
 * indices, then vertex count * vertex size bytes of packed vertex data. Index data
 * is always host-endian regardless of stream endianness.
 */
#define GX_AURORA_DRAW_INDEXED 0x0041

/**
 * Frame replay (aurora_replay_view, include/aurora/gfx.h): the game's camera from here on.
 * Followed by a u8, 1 when twelve f32 of a 3x4 row-major world-to-view matrix follow, 0 for
 * none. Changes nothing drawn; only the replay reads it.
 */
#define GX_AURORA_REPLAY_VIEW 0x0050

/**
 * Frame replay (aurora_replay_task): the task whose draws follow. Followed by a u64 id (0 none).
 * Changes nothing drawn; only the replay reads it.
 */
#define GX_AURORA_REPLAY_TASK 0x0051

/**
 * Frame replay (aurora_replay_item): the item of the caller's own scene whose draws follow.
 * Followed by a u32 number (0 none) and a u8, 1 when twelve f32 of the item's 3x4 row-major
 * model-to-view matrix follow. Changes nothing drawn; only the replay reads it.
 */
#define GX_AURORA_REPLAY_ITEM 0x0057

/**
 * Frame replay (aurora_replay_part): the part of that item whose draws follow. Followed by a
 * u64 id (0 none) and a u32, its place among the item's parts. Changes nothing drawn; only the
 * replay reads it.
 */
#define GX_AURORA_REPLAY_PART 0x0055

/**
 * Frame replay (aurora_replay_facing): how the draws that follow were turned toward the camera.
 * Followed by a u8 (AuroraReplayFacing, 0 not at all) and three f32, the point they turn about in
 * the space of the view they are drawn under. Changes nothing drawn; only the replay reads it.
 */
#define GX_AURORA_REPLAY_FACING 0x0056

/**
 * Frame replay (aurora_replay_pose): an item drawn once more half way between two ticks. Followed
 * by a u8 (AuroraReplayPose), and by the u32 item that carries it after AURORA_REPLAY_POSE_WITH. From its begin to its end state commands count and draws are not
 * made; from a list's begin to its end state commands do not count after it.
 */
#define GX_AURORA_REPLAY_POSE 0x0058

/**
 * The draws that follow are (1) or are not (0) the scene's backdrop: a sky or cloud layer
 * drawn round the camera. Followed by a u8. With the normal target on, a backdrop draw
 * writes normal alpha 2/3, so a post pass reading resolved normals (an outline pass) can
 * leave it alone. Changes nothing drawn; the state starts at 0.
 */
#define GX_AURORA_SET_BACKDROP_HINT 0x0052

/**
 * The draws that follow leave out a share of their pixels, by a fixed pattern on the screen, so
 * that whatever stands behind them shows there. Followed by an f32: 0, all of it is drawn (the
 * state it starts in), to 1, nothing is.
 */
#define GX_AURORA_SET_DISSOLVE 0x0059

/**
 * End the current EFB render pass and go on drawing in a new one that loads it (skies-eternal
 * fork change). Changes nothing drawn; no copy. Ignored while offscreen. A workaround for the
 * Adreno 830's Vulkan driver (Odin 3): in a pass resumed after an EFB copy, draws that blend over
 * that copy come out wrong in some frames (cyan screens in Skies of Arcadia's shadow filter).
 * Ending the pass between the filter's quads, then drawing one quad that changes nothing, avoids it.
 */
#define GX_AURORA_BREAK_PASS 0x0053

/**
 * Frame replay (aurora_replay_name): the draws that follow are the pieces of one thing the game has a
 * name for. Followed by a u64, the name (0: none), and a u32, which part of it they are. Changes nothing drawn; only the replay reads it.
 */
#define GX_AURORA_REPLAY_NAME 0x0054

#define GX2_SET_POLYGON_OFFSET 0x1000


/*
 * Debug marker stuff
 */

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
void GXPushDebugGroup(const char* label);

/**
 * Pop a debug group previously pushed via GXPushDebugGroup().
 */
void GXPopDebugGroup();

/**
 * Sends a debug marker to the backend graphics API. These may show in debugging tools such as RenderDoc.
 */
void GXInsertDebugMarker(const char* label);

typedef enum _AuroraViewportPolicy {
  AURORA_VIEWPORT_FIT = 0,     // Preserve logical aspect in the content framebuffer
  AURORA_VIEWPORT_STRETCH = 1, // Match content framebuffer aspect to the native surface
  AURORA_VIEWPORT_NATIVE = 2,  // Use active framebuffer pixels directly
} AuroraViewportPolicy;

/**
 * Configures content framebuffer sizing and how GXSetViewport/GXSetScissor parameters are applied to rendering.
 * When AURORA_VIEWPORT_NATIVE is used, GXSetTexCopySrc/GXSetTexCopyDst will use native framebuffer resolution.
 */
void AuroraSetViewportPolicy(AuroraViewportPolicy policy);

/**
 * Retrieves the current content framebuffer size.
 */
void AuroraGetRenderSize(u32* width, u32* height);

/**
 * Flush pending GX state and wait for FIFO processing without signaling a draw-done callback.
 */
void AuroraGXSync(void);

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetViewport.
 */
void GXSetViewportRender(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz);

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetScissor.
 */
void GXSetScissorRender(u32 left, u32 top, u32 wd, u32 ht);

/**
 * Marks the draws that follow as the scene's backdrop (GX_AURORA_SET_BACKDROP_HINT): with the
 * normal target on they write normal alpha 2/3. Goes through the FIFO, so display lists and
 * replayed frames carry it. Off until called.
 */
void GXSetBackdropHint(u8 backdrop);

/**
 * Leaves a share of the pixels of the draws that follow out, colour and depth (GX_AURORA_SET_DISSOLVE):
 * 0 none, 1 all. Something that comes or goes needs no blending with it, and so no order: what is
 * behind shows in the gaps, drawn before it or after. An additive draw is made fainter instead where
 * a replay's crossfade is on. Goes through the FIFO, as GXSetBackdropHint does.
 */
void GXSetDissolve(f32 share);

/**
 * Ends the current EFB render pass without a copy (GX_AURORA_BREAK_PASS); later draws load
 * what it drew. Goes through the FIFO, so it lands in order with the draws round it.
 */
void GXBreakPass(void);

// A primitive's vertex data, already in the FIFO's big-endian byte order, in one copy:
// the same bytes as GXParam1u32 per word and GXParam1u8 per trailing byte.
void GXParamData(const void* data, u32 size);

/**
 * Texture and TLUT object identity. Aurora caches a texture under its object's id and data
 * version, and an object initialised again gets a new id, so its texture is found again by
 * hashing its whole content. A caller that knows an object's state and memory are the same
 * as an earlier object's may give it that object's identity, and the cached texture is
 * reused as it is. GXNewTexObjId and GXNewTlutObjId take a fresh id from the counter
 * GXInitTexObj and GXInitTlutObj use. GXGetTexObjSourceSize is the number of bytes from the
 * object's data that make up the texture (all its mip levels): the range whose content an
 * identity stands for.
 */
u32 GXNewTexObjId(void);
void GXSetTexObjIdentity(GXTexObj* obj, u32 id, u32 version);
u32 GXGetTexObjSourceSize(const GXTexObj* obj);
u32 GXNewTlutObjId(void);
/**
 * The ids the next texture and TLUT objects take. A loaded save state brings back objects with
 * ids this process may not have reached yet: the counters go on from the higher of the two, so
 * that no new object gets the id, and with it the cached texture, of a loaded one.
 */
void GXGetNextObjIds(u32* texObj, u32* tlutObj);
void GXRaiseNextObjIds(u32 texObj, u32 tlutObj);
void GXSetTlutObjIdentity(GXTlutObj* obj, u32 id, u32 version);

/**
 * A debugging hook the FIFO processor calls, on its own thread, with each range of game
 * memory it reads by pointer: vertex and matrix arrays, textures and TLUTs. Returns the
 * previous hook.
 */
typedef void (*GXAuroraReadHook)(const void* data, size_t size);
GXAuroraReadHook GXAuroraSetReadHook(GXAuroraReadHook hook);

/**
 * Holding back draws until memory they point at is final. GXAuroraHoldPublish(GX_TRUE) hands
 * the FIFO processor what was written before it; while it holds, the processor is handed no further commands (so it reads nothing they point
 * at) until the next drain: GXDrawDone, the frame's end, or any other wait for the FIFO.
 * Every drain first calls the drain hook, on the thread that drains, then releases the hold
 * and hands the processor everything written. Both are for the game's thread only. Returns
 * the previous hook.
 */
void GXAuroraHoldPublish(GXBool hold);
/**
 * Waits until the FIFO processor has read every command handed to it, by polling (no lock,
 * no futex), so a fault handler can call it. GXAuroraPublishedRead says whether it has.
 */
void GXAuroraWaitPublishedPolling(void);
GXBool GXAuroraPublishedRead(void);
/** Whether the caller is the FIFO processor's own thread (which must not wait for itself). */
GXBool GXAuroraOnFifoThread(void);
typedef void (*GXAuroraDrainHook)(void);
GXAuroraDrainHook GXAuroraSetDrainHook(GXAuroraDrainHook hook);

void GX2SetPolygonOffset(f32 mFrontOffset, f32 mFrontScale, f32 mBackOffset, f32 mBackScale, f32 mClamp);

/**
 * Load an arbitrary 4x4 projection matrix, avoiding the 6-parameter hardware encoding.
 */
void GXSetProjectionFull(const void* mtx);

/**
 * Create an offscreen framebuffer and switch rendering to it.
 * All subsequent GX rendering will target this framebuffer until GXRestoreFrameBuffer() is called.
 * Use GXCopyTex to resolve the offscreen content into a texture.
 */
void GXCreateFrameBuffer(u32 width, u32 height);

/**
 * Restore rendering to the main EFB framebuffer.
 * Must be called after GXCreateFrameBuffer() to resume normal rendering.
 */
void GXRestoreFrameBuffer(void);

#if __cplusplus
}
#endif

#endif
