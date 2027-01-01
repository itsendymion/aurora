#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <webgpu/webgpu_cpp.h>

namespace aurora::gfx {

inline constexpr size_t InlineDrawPayloadSize = 128;
inline constexpr size_t MaxColorAttachments = 8;
inline constexpr uint32_t SceneColorAttachmentIndex = 0;

enum class ColorAttachmentSemantic : uint8_t {
  SceneColor,
  Normal,
  Auxiliary,
};

struct ColorAttachmentLayout {
  ColorAttachmentSemantic semantic = ColorAttachmentSemantic::Auxiliary;
  wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct RenderTargetLayout {
  uint64_t key = 0;
  uint32_t colorAttachmentCount = 0;
  std::array<ColorAttachmentLayout, MaxColorAttachments> colorAttachments{};
  wgpu::TextureFormat depthStencilFormat = wgpu::TextureFormat::Undefined;
  uint32_t sampleCount = 1;
};

/// Generational handle: 0 is never valid, and IDs are not reused after unregister_draw_type.
using DrawTypeId = uint64_t;
inline constexpr DrawTypeId InvalidDrawType = 0;

struct Range {
  uint32_t offset = 0;
  uint32_t size = 0;

  bool operator==(const Range& rhs) const { return offset == rhs.offset && size == rhs.size; }
  bool operator!=(const Range& rhs) const { return !(*this == rhs); }
};

struct DrawContext {
  wgpu::Device device;
  wgpu::Queue queue;
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer storageBuffer;
  RenderTargetLayout layout;
};

/// Invoked on the render worker thread while replaying the pass the draw was
/// recorded into. The encoder's pipeline/bind-group/viewport/scissor state is
/// restored after the callback returns. Handles in the context are borrowed and
/// valid only for the duration of the call. targetLayout and target dimensions
/// describe the containing pass.
using DrawCallback = void (*)(const DrawContext& ctx, const wgpu::RenderPassEncoder& pass, const void* payload,
                              size_t payloadSize, void* userdata);

struct DrawTypeDescriptor {
  const char* label = nullptr;
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
  /// The draw writes neither depth nor normals: those snapshotted before it still hold after it (resolve_pass).
  bool colorOnly = false;
};

wgpu::Device device() noexcept;
wgpu::Queue queue() noexcept;
wgpu::TextureFormat color_format() noexcept;
wgpu::TextureFormat depth_format() noexcept;
uint32_t sample_count() noexcept;
RenderTargetLayout scene_render_target_layout() noexcept;
bool uses_reversed_z() noexcept;

DrawTypeId register_draw_type(const DrawTypeDescriptor& desc);
void unregister_draw_type(DrawTypeId type) noexcept;
/// Records an inline custom draw into the currently open render pass at the
/// current position in the command stream. Payload (<= InlineDrawPayloadSize)
/// is copied. Returns false (with a warning) outside an active render pass.
bool push_custom_draw(DrawTypeId type, const void* payload, size_t payloadSize);

/// Generational handle: 0 is never valid, and IDs are not reused after unregister_encoder_task_type.
using EncoderTaskId = uint64_t;
inline constexpr EncoderTaskId InvalidEncoderTask = 0;

struct EncoderTaskContext {
  wgpu::Device device;
  wgpu::Queue queue;
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer storageBuffer;
};

struct EncoderTaskCompletionContext {
  wgpu::Device device;
  wgpu::Queue queue;
};

/// Invoked on the render worker thread with the frame's command encoder,
/// positioned between two render passes. The callback may begin/end compute
/// passes and record copies on the encoder; it must leave no pass open when it
/// returns and must not Finish the encoder. Handles in the context are borrowed
/// and valid only for the duration of the call. Data appended to the streaming
/// buffers before the task was pushed is GPU-visible inside it.
using EncoderTaskCallback = void (*)(const EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd,
                                     const void* payload, size_t payloadSize, void* userdata);

/// Invoked on the render worker after the frame command buffer containing the
/// encoder task has been submitted. This can be used to e.g. call present on
/// an externally managed surface rendered to by the task.
using EncoderTaskCompletionCallback = void (*)(const EncoderTaskCompletionContext& ctx, const void* payload,
                                               size_t payloadSize, void* userdata);

struct EncoderTaskDescriptor {
  const char* label = nullptr;
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
};

EncoderTaskId register_encoder_task_type(const EncoderTaskDescriptor& desc);
void unregister_encoder_task_type(EncoderTaskId type) noexcept;
/// Seals the current EFB pass, records an encoder task to execute on the frame
/// encoder at this point, and resumes rendering on a pass that loads the
/// existing contents. Payload semantics match push_custom_draw. Returns false
/// (with a warning) outside an active render pass or while an offscreen pass
/// is open.
bool push_encoder_task(EncoderTaskId type, const void* payload, size_t payloadSize);

/// Append transient data to the shared per-frame streaming buffers. Returned
/// ranges are valid for the current frame only. Returns an empty Range (with a
/// warning) outside an active recording frame. Uniform ranges may be bound at their
/// offset; storage ranges are 16-byte aligned only, for reading by index.
Range push_verts(const uint8_t* data, size_t length, size_t alignment);
Range push_indices(const uint8_t* data, size_t length, size_t alignment);
Range push_uniform(const uint8_t* data, size_t length);
Range push_storage(const uint8_t* data, size_t length);

struct ResolveDesc {
  bool color = true;
  bool depth = false;
  bool normal = false;
};

struct ResolvedTargets {
  // single-sample snapshot; null if not requested
  wgpu::Texture colorTexture;
  wgpu::TextureView color;
  // single-sample R32Float depth snapshot; null if not requested
  wgpu::Texture depthTexture;
  wgpu::TextureView depth;
  // RGB10A2Unorm snapshot; null when not requested or unavailable. RGB is the view-space
  // normal * 0.5 + 0.5, scaled by how much of the pixel the draw's fog left showing
  // (1 - fog; a draw without a normal writes (that, 0, 0)); alpha 1 for a normal, 1/3 for
  // a cutout hint, 2/3 for a backdrop (GXSetBackdropHint), 0 for none.
  wgpu::Texture normalTexture;
  wgpu::TextureView normal;
  wgpu::TextureFormat colorFormat = wgpu::TextureFormat::Undefined;
  uint32_t width = 0;
  uint32_t height = 0;
};

/// Snapshots the current pass targets into pooled textures (valid for the
/// current frame), then: on the EFB, continues rendering on a fresh EFB pass
/// (GXCopyTex semantics); in an offscreen pass created by create_pass, ends it
/// and restores the suspended EFB pass (GXRestoreFrameBuffer semantics).
/// Requesting no attachments is a plain pass break (or offscreen close,
/// discarding its output). Depth is left null when unsupported by the device.
/// Returns false (with a warning) outside an active render pass. Scene pipelines
/// must rebuild based on layout.key, which can change at runtime.
/// On the EFB, depth and normals already snapshotted this frame are handed out again while nothing
/// but draws that write neither (colorOnly ones, DrawTypeDescriptor, and GX draws with depth writes off)
/// has come since; if that is all that was asked for, the pass goes on unbroken.
///
/// **Normals:**
/// The first resolve with normals will enable the normal attachment at the start
/// of the next frame and stay enabled until shutdown. Before the normal buffer
/// gets enabled, the resolved normal buffer will be null. Resolved normals will
/// also be null in offscreen passes and when unsupported by the device.
bool resolve_pass(const ResolveDesc& desc, ResolvedTargets& out);

/// The EFB's own colour, for the encoder task pushed next to sample: what the draws so far
/// have left there, with no copy made. Only inside that task does it hold it, since the pass after the
/// task draws on. Null, with its size 0, outside an active EFB pass.
wgpu::TextureView scene_color_view(uint32_t& width, uint32_t& height);

/// Opens an offscreen render pass (GXCreateFrameBuffer semantics): cleared
/// single-sample color+depth at (width, height) with full-target
/// viewport/scissor. Subsequent draws target it until resolve_pass restores the
/// EFB. Nesting is unsupported: returns false (with a warning) outside an
/// active render pass or while any offscreen pass is already open.
bool create_pass(uint32_t width, uint32_t height);

/// True while an offscreen pass (create_pass or GXCreateFrameBuffer) is open.
bool is_offscreen() noexcept;

/// Toon lighting: lit color channels are lit per pixel, each light's diffuse term falls
/// into three bands and specular highlights get hard edges. Off by default (the console
/// lights per vertex). Takes effect for draws recorded after the call; pipelines key on it.
void set_toon_lighting(bool enabled) noexcept;

/// Cutout hints: draws with an alpha test (leaf cards, grass, fences) write alpha 1/3 to
/// the normal target instead of 1 (with a normal) or 0 (without), so a post pass reading
/// resolved normals can tell cut-out texture edges from geometry edges. Off by default.
void set_cutout_hints(bool enabled) noexcept;

/// Bump mapping from texture detail: opaque, depth-writing perspective draws take a height
/// from their base texture's luminance (bright is raised), perturb the surface normal
/// with its slope, and shade the TEV result by how the bumped normal faces a fixed
/// view-space light (upper left, in front) compared with the flat one. The console never
/// had it. Off by default; with it off the generated shaders are unchanged.
struct BumpMapping {
  bool enabled = false;
  /// Slope per texel for a full black-to-white step (how deep the relief reads).
  float depth = 5.0f;
  /// How much the shading moves the colour: colour x (1 + shade x (N_bump.L - N.L)).
  float shade = 1.2f;
  /// Strength of a white highlight where the bumped normal mirrors the light at the eye,
  /// on steep relief only (rivets, edges, fittings), so gentle grain doesn't turn chalky.
  float shine = 0.0f;
};
/// Takes effect for draws recorded after the call; pipelines key on whether a draw is bumped.
void set_bump_mapping(const BumpMapping& settings) noexcept;

/// The PlayStation look, for perspective (3D) draws: vertices snap to the pixels of a
/// 240-line screen (the console had no sub-pixel precision, so geometry jitters as it
/// moves), texture coordinates are interpolated across the screen without perspective
/// correction (affine mapping: textures swim and bend on large triangles), and textures
/// are sampled nearest without mipmaps. 2D draws are unchanged. The low resolution and
/// the dithered 15-bit colour are left to a post pass. Off by default; with it off the
/// generated shaders are unchanged. Takes effect for draws recorded after the call.
struct PsxMode {
  bool enabled = false;
  bool snap = true;
  bool affine = true;
  bool nearest = true;
  /// Also leave unsnapped the draws with at most two TEV stages. In battle these are the
  /// spells' stacked layers (Noxus's rings, Driln's discs), which snapped apart; in
  /// the field and on the world map they are most of the scenery, so the port sets this
  /// only while a battle runs. Can change every frame.
  bool simpleDrawsUnsnapped = false;
};
void set_psx_mode(const PsxMode& settings) noexcept;

/// Debug trace of orthographic (2D) draws: appends one tab-separated line per distinct
/// texture and screen rectangle (640x480 space) to the file at path, with the texture's
/// replacement-pack name. nullptr or "" turns it off (the default); when off it costs one
/// branch per draw.
void set_trace_2d(const char* path) noexcept;

/// Increments on aurora_end_frame.
uint32_t current_frame() noexcept;

/// Blocks until the render worker has drained its queue. After this returns,
/// no draw callback is executing or queued to execute; used before unloading
/// code that registered draw types. Callable from the game thread only.
void synchronize();

} // namespace aurora::gfx
