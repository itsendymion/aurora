#include "gx.hpp"

#include "pipeline.hpp"
#include "replay.hpp"
#include "texture.hpp"
#include "trace_hash.hpp"
#include "../dolphin/vi/vi_internal.hpp"
#include "../webgpu/gpu.hpp"
#include "../internal.hpp"
#include "../window.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/resource_cache.hpp"
#include "../gfx/texture.hpp"
#include "gx_fmt.hpp"

#include <absl/container/flat_hash_map.h>
#include <aurora/gfx.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <mutex>
#include <utility>

static aurora::Module Log("aurora::gx");

namespace aurora::gx {
using webgpu::g_device;
using webgpu::g_graphicsConfig;

GXState g_gxState{};
wgpu::BindGroup g_emptyTextureBindGroup;

namespace {
wgpu::Sampler sEmptySampler;
wgpu::Texture sEmptyTexture;
wgpu::TextureView sEmptyTextureView;
std::mutex sBindGroupLayoutMutex;
absl::flat_hash_map<u32, wgpu::BindGroupLayout> sUniformBindGroupLayouts;
absl::flat_hash_map<u32, std::pair<wgpu::BindGroupLayout, wgpu::BindGroupLayout>> sTextureBindGroupLayouts;
wgpu::BindGroupLayout sTextureBindGroupLayout;
wgpu::BindGroupLayout sSamplerBindGroupLayout;
wgpu::PipelineLayout sPipelineLayout;

std::atomic<int> sPendingViewportPolicy{-1};

// aurora_set_texture_filtering: the player's texture filter and anisotropy (0: as the game sets them).
std::atomic<int> sTextureFilter{AURORA_TEXTURE_FILTER_GAME};
std::atomic<uint16_t> sForcedAnisotropy{0};

// The player's texture filtering over a perspective draw's sampler, as Dolphin applies its own:
// Sharp samples nearest (mipmaps stay, picked nearest), Smooth linear; a forced anisotropy goes
// on every texture that filters linearly either way (one the game filters nearest both ways is
// pixel art and stays so), turning its filters linear as anisotropic sampling requires. One
// with no mipmaps gains too, since the anisotropic taps are spread over its one level (the LOD
// clamp keeps it there). Not a texture with hand-made mip levels (hasArbitraryMips), which
// pick their level on purpose.
void apply_player_filtering(wgpu::SamplerDescriptor& sampler, bool arbitraryMips) noexcept {
  const int filter = sTextureFilter.load(std::memory_order_relaxed);
  const bool mips = sampler.mipmapFilter != wgpu::MipmapFilterMode::Undefined;
  if (filter == AURORA_TEXTURE_FILTER_NEAREST) {
    sampler.magFilter = wgpu::FilterMode::Nearest;
    sampler.minFilter = wgpu::FilterMode::Nearest;
    if (mips) {
      sampler.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
    }
    sampler.maxAnisotropy = 1;
    return;
  }
  if (filter == AURORA_TEXTURE_FILTER_LINEAR) {
    sampler.magFilter = wgpu::FilterMode::Linear;
    sampler.minFilter = wgpu::FilterMode::Linear;
    if (mips) {
      sampler.mipmapFilter = wgpu::MipmapFilterMode::Linear;
    }
  }
  const uint16_t anisotropy = sForcedAnisotropy.load(std::memory_order_relaxed);
  if (anisotropy > 1 && !arbitraryMips &&
      (sampler.magFilter == wgpu::FilterMode::Linear || sampler.minFilter == wgpu::FilterMode::Linear)) {
    sampler.magFilter = wgpu::FilterMode::Linear;
    sampler.minFilter = wgpu::FilterMode::Linear;
    sampler.mipmapFilter = wgpu::MipmapFilterMode::Linear;
    sampler.maxAnisotropy = anisotropy;
  }
}

template <typename T>
T round_away_from_zero(float value) noexcept {
  return static_cast<T>(value < 0.0f ? std::floor(value) : std::ceil(value));
}

std::pair<f32, f32> polygon_offset_for_cull_mode(GXCullMode cullMode) noexcept {
  if (cullMode == GX_CULL_FRONT) {
    return {g_gxState.backOffset, g_gxState.backScale};
  }
  return {g_gxState.frontOffset, g_gxState.frontScale};
}

wgpu::BlendFactor to_blend_factor(GXBlendFactor fac, bool isDst) {
  switch (fac) {
    DEFAULT_FATAL("invalid blend factor {}", underlying(fac));
  case GX_BL_ZERO:
    return wgpu::BlendFactor::Zero;
  case GX_BL_ONE:
    return wgpu::BlendFactor::One;
  case GX_BL_SRCCLR: // + GX_BL_DSTCLR
    if (isDst) {
      return wgpu::BlendFactor::Src;
    } else {
      return wgpu::BlendFactor::Dst;
    }
  case GX_BL_INVSRCCLR: // + GX_BL_INVDSTCLR
    if (isDst) {
      return wgpu::BlendFactor::OneMinusSrc;
    } else {
      return wgpu::BlendFactor::OneMinusDst;
    }
  case GX_BL_SRCALPHA:
    return wgpu::BlendFactor::SrcAlpha;
  case GX_BL_INVSRCALPHA:
    return wgpu::BlendFactor::OneMinusSrcAlpha;
  case GX_BL_DSTALPHA:
    return wgpu::BlendFactor::DstAlpha;
  case GX_BL_INVDSTALPHA:
    return wgpu::BlendFactor::OneMinusDstAlpha;
  }
}

wgpu::CompareFunction to_compare_function(GXCompare func) {
  switch (func) {
    DEFAULT_FATAL("invalid depth fn {}", underlying(func));
  case GX_NEVER:
    return wgpu::CompareFunction::Never;
  case GX_LESS:
    return UseReversedZ ? wgpu::CompareFunction::Greater : wgpu::CompareFunction::Less;
  case GX_EQUAL:
    return wgpu::CompareFunction::Equal;
  case GX_LEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::GreaterEqual : wgpu::CompareFunction::LessEqual;
  case GX_GREATER:
    return UseReversedZ ? wgpu::CompareFunction::Less : wgpu::CompareFunction::Greater;
  case GX_NEQUAL:
    return wgpu::CompareFunction::NotEqual;
  case GX_GEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::LessEqual : wgpu::CompareFunction::GreaterEqual;
  case GX_ALWAYS:
    return wgpu::CompareFunction::Always;
  }
}

wgpu::BlendState to_blend_state(GXBlendMode mode, GXBlendFactor srcFac, GXBlendFactor dstFac, GXLogicOp op,
                                u32 dstAlpha, bool dualSource) {
  wgpu::BlendComponent colorBlendComponent;
  switch (mode) {
    DEFAULT_FATAL("unsupported blend mode {}", underlying(mode));
  case GX_BM_NONE:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
    break;
  case GX_BM_BLEND:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = to_blend_factor(srcFac, false),
        .dstFactor = to_blend_factor(dstFac, true),
    };
    break;
  case GX_BM_SUBTRACT:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::ReverseSubtract,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::One,
    };
    break;
  case GX_BM_LOGIC:
    switch (op) {
      DEFAULT_FATAL("unsupported logic op {}", underlying(op));
    case GX_LO_CLEAR:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_COPY:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::One,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_NOOP:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::One,
      };
      break;
    }
    break;
  }
  if (dualSource) {
    const auto remap = [](wgpu::BlendFactor factor) {
      if (factor == wgpu::BlendFactor::SrcAlpha) {
        return wgpu::BlendFactor::Src1Alpha;
      }
      if (factor == wgpu::BlendFactor::OneMinusSrcAlpha) {
        return wgpu::BlendFactor::OneMinusSrc1Alpha;
      }
      return factor;
    };
    colorBlendComponent.srcFactor = remap(colorBlendComponent.srcFactor);
    colorBlendComponent.dstFactor = remap(colorBlendComponent.dstFactor);
  }
  wgpu::BlendComponent alphaBlendComponent;
  if (dstAlpha != UINT32_MAX) {
    alphaBlendComponent = wgpu::BlendComponent{
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::Constant,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
  } else {
    alphaBlendComponent = colorBlendComponent;
  }
  return {
      .color = colorBlendComponent,
      .alpha = alphaBlendComponent,
  };
}

wgpu::ColorWriteMask to_write_mask(bool colorUpdate, bool alphaUpdate) {
  wgpu::ColorWriteMask writeMask = wgpu::ColorWriteMask::None;
  if (colorUpdate) {
    writeMask |= wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Green | wgpu::ColorWriteMask::Blue;
  }
  if (alphaUpdate) {
    writeMask |= wgpu::ColorWriteMask::Alpha;
  }
  return writeMask;
}

wgpu::PrimitiveState to_primitive_state(GXCullMode gx_cullMode) {
  auto cullMode = wgpu::CullMode::None;
  switch (gx_cullMode) {
    DEFAULT_FATAL("unsupported cull mode {}", underlying(gx_cullMode));
  case GX_CULL_FRONT:
    cullMode = wgpu::CullMode::Front;
    break;
  case GX_CULL_BACK:
    cullMode = wgpu::CullMode::Back;
    break;
  case GX_CULL_NONE:
    break;
  }
  return {
      .topology = wgpu::PrimitiveTopology::TriangleList,
      .stripIndexFormat = wgpu::IndexFormat::Undefined,
      .frontFace = wgpu::FrontFace::CW,
      .cullMode = cullMode,
  };
}
} // namespace

void set_viewport_policy(AuroraViewportPolicy policy) noexcept {
  sPendingViewportPolicy.store(policy, std::memory_order_release);
}

void update() noexcept {
  if (const int pending = sPendingViewportPolicy.exchange(-1, std::memory_order_acq_rel); pending != -1) {
    const auto policy = static_cast<AuroraViewportPolicy>(pending);
    g_gxState.viewportPolicy = policy;
    window::set_frame_buffer_aspect_fit(policy == AURORA_VIEWPORT_FIT);
  }
}

Vec2<uint32_t> logical_fb_size() noexcept {
  return gfx::is_offscreen() ? gfx::get_render_target_size() : vi::configured_fb_size();
}

gfx::Viewport map_logical_viewport(const gfx::Viewport& logicalViewport) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalViewport;
  }

  const auto [logicalFbWidth, logicalFbHeight] = logical_fb_size();
  const auto [targetWidth, targetHeight] = gfx::get_render_target_size();
  if (logicalFbWidth == 0 || logicalFbHeight == 0 || targetWidth == 0 || targetHeight == 0) {
    return logicalViewport;
  }

  const float scaleX = static_cast<float>(targetWidth) / static_cast<float>(logicalFbWidth);
  const float scaleY = static_cast<float>(targetHeight) / static_cast<float>(logicalFbHeight);
  return {
      .left = logicalViewport.left * scaleX,
      .top = logicalViewport.top * scaleY,
      .width = logicalViewport.width * scaleX,
      .height = logicalViewport.height * scaleY,
      .znear = logicalViewport.znear,
      .zfar = logicalViewport.zfar,
  };
}

gfx::ClipRect map_logical_scissor(const gfx::ClipRect& logicalScissor) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalScissor;
  }

  const auto [logicalFbWidth, logicalFbHeight] = logical_fb_size();
  const auto [targetWidth, targetHeight] = gfx::get_render_target_size();
  if (logicalFbWidth == 0 || logicalFbHeight == 0 || targetWidth == 0 || targetHeight == 0) {
    return logicalScissor;
  }

  const float scaleX = static_cast<float>(targetWidth) / static_cast<float>(logicalFbWidth);
  const float scaleY = static_cast<float>(targetHeight) / static_cast<float>(logicalFbHeight);

  const float left = static_cast<float>(logicalScissor.x) * scaleX;
  const float top = static_cast<float>(logicalScissor.y) * scaleY;
  const float right = static_cast<float>(logicalScissor.x + logicalScissor.width) * scaleX;
  const float bottom = static_cast<float>(logicalScissor.y + logicalScissor.height) * scaleY;

  const auto mappedLeft = std::clamp(static_cast<int32_t>(std::floor(left)), 0, static_cast<int32_t>(targetWidth));
  const auto mappedTop = std::clamp(static_cast<int32_t>(std::floor(top)), 0, static_cast<int32_t>(targetHeight));
  const auto mappedRight =
      std::clamp(static_cast<int32_t>(std::ceil(right)), mappedLeft, static_cast<int32_t>(targetWidth));
  const auto mappedBottom =
      std::clamp(static_cast<int32_t>(std::ceil(bottom)), mappedTop, static_cast<int32_t>(targetHeight));

  return {
      .x = mappedLeft,
      .y = mappedTop,
      .width = mappedRight - mappedLeft,
      .height = mappedBottom - mappedTop,
  };
}

void set_logical_viewport(const gfx::Viewport& viewport) noexcept {
  if (viewport.left != g_gxState.logicalViewport.left || viewport.width != g_gxState.logicalViewport.width ||
      viewport.height != g_gxState.logicalViewport.height) {
    g_gxState.dirty |= DirtyUniform;
  }
  g_gxState.logicalViewport = viewport;
  set_render_viewport(map_logical_viewport(viewport));
}

void set_render_viewport(const gfx::Viewport& viewport) noexcept {
  if (viewport.left != g_gxState.renderViewport.left || viewport.width != g_gxState.renderViewport.width ||
      viewport.height != g_gxState.renderViewport.height) {
    g_gxState.dirty |= DirtyUniform;
  }
  g_gxState.renderViewport = viewport;
  gfx::set_viewport(viewport);
}

void set_logical_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.logicalScissor = scissor;
  set_render_scissor(map_logical_scissor(g_gxState.logicalScissor));
}

void set_render_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.renderScissor = scissor;
  gfx::set_scissor(scissor);
}

const gfx::TextureBind& get_texture(GXTexMapID id) noexcept { return g_gxState.textures[static_cast<size_t>(id)]; }

// Glows are often stacked: additive sheets in one plane, each writing depth and tested less-or-equal, so that every
// one shows. The console's 24-bit depth rounds them to the same value. A 32-bit float is far finer away from the near
// plane, and there the last bits of the interpolation decide, pixel by pixel, whether a sheet passes the one before.
// So each draw of such a stack (g_gxState.glowRun, counted by note_glow_stack) is brought nearer than the one before by
// a few of the float's steps, up to the fourth; the first keeps its depth.
constexpr float GlowStackStep = 32.0f; // the opening's searchlight is 0.9 to 1.6 steps apart; clean from 8 to 256

static float glow_stack_offset() noexcept {
  return -GlowStackStep * static_cast<float>(glow_stack_index(g_gxState.glowRun));
}

wgpu::RenderPipeline build_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout,
                                    const PipelineOptions& options, ArrayRef<wgpu::VertexBufferLayout> vtxBuffers,
                                    wgpu::ShaderModule shader, const char* label) noexcept {
  ZoneScoped;
  const float depthBias = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetBits);
  const float depthBiasSlopeScale = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetScaleBits);
  const float depthBiasClamp = webgpu::g_hasCoreFeatures ? std::bit_cast<float>(config.polygonOffsetClampBits) : 0.0f;
  const bool writesDepth = config.depthCompare && options.depthUpdate;
  const wgpu::DepthStencilState depthStencil{
      .format = layout.depthStencilFormat,
      .depthWriteEnabled = writesDepth,
      .depthCompare = config.depthCompare ? to_compare_function(config.depthFunc) : wgpu::CompareFunction::Always,
      .depthBias = round_away_from_zero<int32_t>(depthBias),
      .depthBiasSlopeScale = depthBiasSlopeScale,
      .depthBiasClamp = depthBiasClamp,
  };
  const auto blendState = to_blend_state(config.blendMode, config.blendFacSrc, config.blendFacDst, config.blendOp,
                                         config.dstAlpha, options.dstAlphaMode == DstAlphaMode::DualSource);
  std::array<wgpu::ColorTargetState, gfx::MaxColorAttachments> colorTargets{};
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    colorTargets[i] = {
        .format = layout.colorAttachments[i].format,
        .writeMask = layout.colorAttachments[i].semantic == gfx::ColorAttachmentSemantic::Normal && writesDepth
                         ? wgpu::ColorWriteMask::All
                         : wgpu::ColorWriteMask::None,
    };
  }
  colorTargets[gfx::SceneColorAttachmentIndex].blend = &blendState;
  colorTargets[gfx::SceneColorAttachmentIndex].writeMask = to_write_mask(options.colorUpdate, options.alphaUpdate);
  const wgpu::FragmentState fragmentState{
      .module = shader,
      .entryPoint = "fs_main",
      .targetCount = layout.colorAttachmentCount,
      .targets = colorTargets.data(),
  };
  const wgpu::RenderPipelineDescriptor descriptor{
      .label = label,
      .layout = sPipelineLayout,
      .vertex =
          {
              .module = shader,
              .entryPoint = "vs_main",
              .bufferCount = static_cast<uint32_t>(vtxBuffers.size()),
              .buffers = vtxBuffers.data(),
          },
      .primitive = to_primitive_state(config.cullMode),
      .depthStencil = layout.depthStencilFormat != wgpu::TextureFormat::Undefined ? &depthStencil : nullptr,
      .multisample = wgpu::MultisampleState{.count = layout.sampleCount},
      .fragment = &fragmentState,
  };
  return g_device.CreateRenderPipeline(&descriptor);
}

// The config is filled as a default ShaderConfig would have it, then from the state. Its TEV
// stages are 2,112 of its 2,720 bytes and a draw uses one to three: the stages past its
// counts already hold the defaults (a config starts as a default one, and each call leaves
// them so), so only those between the new counts and the old are reset, with the rest of
// the shader config. Resetting all of it was 2.7 KB a call, some 3,000 calls a tick under
// skies-eternal's --fps.
void populate_pipeline_config(PipelineConfig& config, GXPrimitive primitive, GXVtxFmt fmt) noexcept {
  ZoneScoped;

  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  static const ShaderConfig defaults{};
  const u32 oldStages = std::min<u32>(config.shaderConfig.tevStageCount, MaxTevStages);
  const u32 oldIndStages = std::min<u32>(config.shaderConfig.numIndStages, MaxIndStages);
  {
    auto* to = reinterpret_cast<u8*>(&config.shaderConfig);
    const auto* from = reinterpret_cast<const u8*>(&defaults);
    constexpr size_t tev = offsetof(ShaderConfig, tevStages);
    constexpr size_t tevCount = offsetof(ShaderConfig, tevStageCount);
    constexpr size_t ind = offsetof(ShaderConfig, indStages);
    constexpr size_t indCount = offsetof(ShaderConfig, numIndStages);
    std::memcpy(to, from, tev);
    std::memcpy(to + tevCount, from + tevCount, ind - tevCount);
    std::memcpy(to + indCount, from + indCount, sizeof(ShaderConfig) - indCount);
  }
  config.shaderConfig.fogType = g_gxState.fog.type;
  config.shaderConfig.fogRangeEnabled = g_gxState.fog.rangeEnabled;
  config.shaderConfig.toonLighting = g_toonLighting;
  config.shaderConfig.backdropHint = g_gxState.backdropHint;
  if (g_psxMode.enabled && g_gxState.projType == GX_PERSPECTIVE) {
    // Effects (additive draws, and draws that write no depth: spells, glows) keep their
    // sub-pixel positions: snapped, a spell's stacked layers (Noxus's rings) lost pieces
    // to each other. Scenery and characters are snapped whatever their blend mode, since
    // the game leaves blending on for most of them.
    const bool additive = g_gxState.blendMode == GX_BM_BLEND && g_gxState.blendFacDst == GX_BL_ONE;
    const bool simple = g_psxMode.simpleDrawsUnsnapped && g_gxState.numTevStages <= 2;
    config.shaderConfig.psxSnap = g_psxMode.snap && g_gxState.depthUpdate && !additive && !simple;
    config.shaderConfig.psxAffine = g_psxMode.affine;
  }
  u8 vtxOffset = 0;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto type = g_gxState.vtxDesc[i];
    auto& mapping = config.shaderConfig.attrs[i];
    if (type == GX_NONE) {
      mapping = {};
      continue;
    }
    const auto& attrFmt = vtxFmt.attrs[i];
    const auto cnt = comp_cnt_count(attr, attrFmt.cnt);
    const bool nbt3 = attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3;
    mapping = AttrConfig{
        .attrType = static_cast<u8>(type),
        .cnt = cnt,
        .compType = static_cast<u8>(attrFmt.type),
        .offset = vtxOffset,
        .stride = 0,
        .frac = attrFmt.frac,
        .le = false,
        .nbt3 = nbt3,
    };
    switch (type) {
    case GX_DIRECT: {
      vtxOffset += comp_type_size(attr, attrFmt.type) * cnt;
      break;
    }
    case GX_INDEX8:
    case GX_INDEX16: {
      const auto& array = g_gxState.arrays[i];
      mapping.stride = array.stride;
      mapping.le = array.le;
      if (array.replayType != 0xFF && array.cachedRange.size != 0) {
        // A replay's blended array, pushed as floats (replay::array_bytes).
        mapping.compType = array.replayType;
        mapping.stride = array.replayStride;
        mapping.frac = 0;
        mapping.le = true;
      }
      vtxOffset += type == GX_INDEX8 ? (nbt3 ? 3 : 1) : (nbt3 ? 6 : 2);
      break;
    }
    default:
      Log.fatal("populate_pipeline_config: Invalid vertex type {}", type);
    }
  }
  config.shaderConfig.vtxStride = vtxOffset;
  if (primitive == GX_LINES) {
    config.shaderConfig.lineMode = 1;
  } else if (primitive == GX_LINESTRIP) {
    config.shaderConfig.lineMode = 2;
  } else if (primitive == GX_POINTS) {
    config.shaderConfig.lineMode = 3;
  } else {
    config.shaderConfig.lineMode = 0;
  }
  config.shaderConfig.tevSwapTable = g_gxState.tevSwapTable;
  for (u8 i = 0; i < g_gxState.numTevStages; ++i) {
    config.shaderConfig.tevStages[i] = g_gxState.tevStages[i];
  }
  for (u32 i = g_gxState.numTevStages; i < oldStages; ++i) {
    config.shaderConfig.tevStages[i] = defaults.tevStages[i];
  }
  config.shaderConfig.tevStageCount = g_gxState.numTevStages;
  for (u8 i = 0; i < g_gxState.numIndStages; ++i) {
    config.shaderConfig.indStages[i] = g_gxState.indStages[i];
  }
  for (u32 i = g_gxState.numIndStages; i < oldIndStages; ++i) {
    config.shaderConfig.indStages[i] = defaults.indStages[i];
  }
  config.shaderConfig.numIndStages = g_gxState.numIndStages;
  for (u8 i = 0; i < MaxColorChannels; ++i) {
    const auto& cc = g_gxState.colorChannelConfig[i];
    if (cc.lightingEnabled) {
      config.shaderConfig.colorChannels[i] = cc;
    } else {
      // Only matSrc matters when lighting disabled
      config.shaderConfig.colorChannels[i] = {
          .matSrc = cc.matSrc,
      };
    }
  }
  for (u8 i = 0; i < g_gxState.numTexGens; ++i) {
    config.shaderConfig.tcgs[i] = g_gxState.tcgs[i];
  }
  if (g_gxState.alphaCompare) {
    config.shaderConfig.alphaCompare = g_gxState.alphaCompare;
    config.shaderConfig.cutoutHint = g_cutoutHints;
  }
  if (g_gxState.blendMode == GX_BM_BLEND && g_gxState.blendFacDst == GX_BL_ONE && replay::crossfade_enabled()) {
    config.shaderConfig.fade = true;
  }
  // An additive draw with a crossfade's shader goes fainter by the same number instead.
  config.shaderConfig.dissolve = g_gxState.dissolve != 0 && !config.shaderConfig.fade;
  if (g_bumpMapping.enabled && g_gxState.projType == GX_PERSPECTIVE && config.shaderConfig.lineMode == 0 &&
      g_gxState.depthUpdate && g_gxState.colorUpdate && g_gxState.blendMode != GX_BM_SUBTRACT &&
      g_gxState.blendMode != GX_BM_LOGIC &&
      !(g_gxState.blendMode == GX_BM_BLEND && g_gxState.blendFacDst == GX_BL_ONE) &&
      bump_source_stage(config.shaderConfig) >= 0) {
    config.shaderConfig.bumpMap = true;
  }
  const auto cullMode = config.shaderConfig.lineMode == 0 ? g_gxState.cullMode : GX_CULL_NONE;
  const auto [polygonOffset, polygonOffsetScale] = polygon_offset_for_cull_mode(cullMode);
  const bool hasAlpha = efb_has_alpha(g_gxState.pixelFmt);
  const bool alphaUpdate = hasAlpha && g_gxState.alphaUpdate;
  const auto blendFactor = [hasAlpha](GXBlendFactor factor) {
    if (!hasAlpha) {
      if (factor == GX_BL_DSTALPHA) {
        return GX_BL_ONE;
      }
      if (factor == GX_BL_INVDSTALPHA) {
        return GX_BL_ZERO;
      }
    }
    return factor;
  };
  // Field by field, as an aggregate would set them: built as one, with the shader config
  // copied in, it went through a temporary (the config is its own source), two copies of
  // 2.7 KB a call.
  config.version = GXPipelineConfigVersion;
  config.msaaSamples = 1;
  config.depthFunc = g_gxState.depthFunc;
  config.cullMode = cullMode;
  config.blendMode = g_gxState.blendMode;
  config.blendFacSrc = blendFactor(g_gxState.blendFacSrc);
  config.blendFacDst = blendFactor(g_gxState.blendFacDst);
  config.blendOp = g_gxState.blendOp;
  config.dstAlpha = alphaUpdate ? g_gxState.dstAlpha : UINT32_MAX;
  config.polygonOffsetBits = std::bit_cast<uint32_t>(polygonOffset + glow_stack_offset());
  config.polygonOffsetScaleBits = std::bit_cast<uint32_t>(polygonOffsetScale);
  config.polygonOffsetClampBits = std::bit_cast<uint32_t>(g_gxState.clamp);
  config.depthCompare = g_gxState.depthCompare;
  config.depthUpdate = g_gxState.depthUpdate;
  config.alphaUpdate = alphaUpdate;
  config.colorUpdate = g_gxState.colorUpdate;
  static_assert(sizeof(PipelineConfig) == 4 + 4 + sizeof(ShaderConfig) + 6 * 4 + 4 + 3 * 4 + 4,
                "a field was added: set it here too");
}

GXBindGroups build_bind_groups(const ShaderInfo& info) noexcept {
  ZoneScoped;

  if (!info.sampledTextures.any() && !info.sampledIndTextures.any()) {
    // Don't bother re-binding anything
    return {};
  }

  // Using C WGPU types instead of C++ wrappers to avoid destructor overhead
  std::array<WGPUBindGroupEntry, MaxTextures * 2> textureEntries{};
  Hasher traceKey; // what the bind group binds, for the draw trace (trace_hash.hpp)
  for (u32 i = 0; i < MaxTextures; ++i) {
    const auto& tex = g_gxState.textures[i];
    WGPUBindGroupEntry& textureEntry = textureEntries[i * 2];
    WGPUBindGroupEntry& samplerEntry = textureEntries[i * 2 + 1];
    textureEntry.binding = i * 2;
    samplerEntry.binding = i * 2 + 1;
    if (tex && (info.sampledTextures[i] || info.sampledIndTextures[i])) {
      textureEntry.textureView = tex.ref->sampleTextureView.Get();
      auto sampler = tex.get_descriptor();
      if (g_gxState.projType == GX_PERSPECTIVE) {
        apply_player_filtering(sampler, tex.ref->hasArbitraryMips);
      }
      if (g_psxMode.enabled && g_psxMode.nearest && g_gxState.projType == GX_PERSPECTIVE) {
        // The PlayStation sampled textures point by point and had no mipmaps.
        sampler.magFilter = wgpu::FilterMode::Nearest;
        sampler.minFilter = wgpu::FilterMode::Nearest;
        sampler.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
        sampler.lodMinClamp = 0.f;
        sampler.lodMaxClamp = 0.f;
        sampler.maxAnisotropy = 1;
      }
      samplerEntry.sampler = gfx::sampler_ref(sampler).Get();
      if (trace_hash::g_draws)
        UNLIKELY {
          // A static texture by the content it was made from; a copy (or a palette view of
          // one) by its destination, mapped to the game's address, and its size and format.
          u64 key = tex.ref->traceKey;
          if (key == 0) {
            Hasher copy;
            copy.update(trace_hash::map_pointer(tex.texObj.data));
            copy.update(tex.texObj.mWidth);
            copy.update(tex.texObj.mHeight);
            copy.update(tex.texObj.mFormat);
            copy.update(static_cast<u32>(tex.texObj.tlut));
            key = copy.digest();
          }
          traceKey.update(i);
          traceKey.update(key);
          traceKey.update(static_cast<u32>(sampler.addressModeU));
          traceKey.update(static_cast<u32>(sampler.addressModeV));
          traceKey.update(static_cast<u32>(sampler.magFilter));
          traceKey.update(static_cast<u32>(sampler.minFilter));
          traceKey.update(static_cast<u32>(sampler.mipmapFilter));
          traceKey.update(std::bit_cast<u32>(sampler.lodMinClamp));
          traceKey.update(std::bit_cast<u32>(sampler.lodMaxClamp));
          traceKey.update(sampler.maxAnisotropy);
        }
    } else {
      textureEntry.textureView = sEmptyTextureView.Get();
      samplerEntry.sampler = sEmptySampler.Get();
    }
  }
  const WGPUBindGroupDescriptor textureBindGroupDescriptor{
      .label = {"GX Texture Bind Group", WGPU_STRLEN},
      .layout = sTextureBindGroupLayout.Get(),
      .entryCount = textureEntries.size(),
      .entries = textureEntries.data(),
  };
  const auto ref = gfx::bind_group_ref(textureBindGroupDescriptor);
  if (trace_hash::g_draws)
    UNLIKELY { trace_hash::note_bind_group(ref, traceKey.digest() | 2); }
  return {
      .textureBindGroup = ref,
  };
}

void initialize() noexcept {
  {
    std::array<wgpu::BindGroupLayoutEntry, MaxTextures * 2> textureEntries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      textureEntries[i * 2] = {
          .binding = i * 2,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              {
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      };
      textureEntries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler = {.type = wgpu::SamplerBindingType::Filtering},
      };
    }
    const wgpu::BindGroupLayoutDescriptor descriptor{
        .label = "GX Texture Bind Group Layout",
        .entryCount = textureEntries.size(),
        .entries = textureEntries.data(),
    };
    sTextureBindGroupLayout = g_device.CreateBindGroupLayout(&descriptor);
  }
  {
    constexpr wgpu::SamplerDescriptor descriptor{.label = "Empty sampler"};
    sEmptySampler = gfx::sampler_ref(descriptor);
  }
  {
    constexpr wgpu::TextureDescriptor descriptor{
        .label = "Empty texture",
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    sEmptyTexture = g_device.CreateTexture(&descriptor);
    sEmptyTextureView = sEmptyTexture.CreateView();
  }
  {
    std::array<wgpu::BindGroupEntry, MaxTextures * 2> entries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      entries[i * 2] = {
          .binding = i * 2,
          .textureView = sEmptyTextureView,
      };
      entries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .sampler = sEmptySampler,
      };
    }
    const wgpu::BindGroupDescriptor desc{
        .label = "GX Empty Texture Bind Group",
        .layout = sTextureBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };
    g_emptyTextureBindGroup = g_device.CreateBindGroup(&desc);
  }
  {
    const std::array layouts{
        gfx::detail::resources().staticBindGroupLayout,
        gfx::detail::resources().uniformBindGroupLayout,
        sTextureBindGroupLayout,
    };
    const wgpu::PipelineLayoutDescriptor desc{
        .label = "GX Pipeline Layout",
        .bindGroupLayoutCount = layouts.size(),
        .bindGroupLayouts = layouts.data(),
        .immediateSize = sizeof(DrawImmediateData),
    };
    sPipelineLayout = g_device.CreatePipelineLayout(&desc);
  }
}

void shutdown() noexcept {
  // TODO we should probably store this all in g_state.gx instead
  sSamplerBindGroupLayout = {};
  sTextureBindGroupLayout = {};
  {
    std::lock_guard lock{sBindGroupLayoutMutex};
    sUniformBindGroupLayouts.clear();
    sTextureBindGroupLayouts.clear();
  }
  for (auto& item : g_gxState.textures) {
    item.ref.reset();
  }
  g_gxState.loadedTextures.fill({});
  g_gxState.loadedTluts.fill({});
  clear_copy_texture_cache();
  texture::shutdown();
}
bool g_toonLighting = false;
bool g_cutoutHints = false;
gfx::BumpMapping g_bumpMapping;
gfx::PsxMode g_psxMode;
} // namespace aurora::gx

namespace aurora::gfx {
// These change how the FIFO processor builds pipelines: a deferred frame still being read is
// finished first (sync_game_thread), so the change starts with the game's next draws.
void set_toon_lighting(bool enabled) noexcept {
  sync_game_thread();
  gx::g_toonLighting = enabled;
}
void set_cutout_hints(bool enabled) noexcept {
  sync_game_thread();
  gx::g_cutoutHints = enabled;
}
void set_bump_mapping(const BumpMapping& settings) noexcept {
  sync_game_thread();
  gx::g_bumpMapping = settings;
}
void set_psx_mode(const PsxMode& settings) noexcept {
  sync_game_thread();
  if (gx::g_psxMode.simpleDrawsUnsnapped != settings.simpleDrawsUnsnapped) {
    gx::g_gxState.dirty |= gx::DirtyPipeline;
  }
  gx::g_psxMode = settings;
}
} // namespace aurora::gfx

void aurora_set_texture_filtering(AuroraTextureFilter filter, uint16_t anisotropy) {
  if (filter != AURORA_TEXTURE_FILTER_NEAREST && filter != AURORA_TEXTURE_FILTER_LINEAR) {
    filter = AURORA_TEXTURE_FILTER_GAME;
  }
  aurora::gx::sTextureFilter.store(filter, std::memory_order_relaxed);
  aurora::gx::sForcedAnisotropy.store(std::min<uint16_t>(anisotropy, 16), std::memory_order_relaxed);
}
