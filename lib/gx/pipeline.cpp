#include "pipeline.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"

#include <tracy/Tracy.hpp>

#include <cstdlib>

namespace aurora::gx {

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto shader = build_shader(config.shaderConfig, layout, options.dstAlphaMode);
    const auto label = fmt::format("GX Pipeline {:x} {}", hash, passName);
    return build_pipeline(config, layout, options, {}, shader, label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

// The immediates the last table draw of the pass left (draw_table).
static DrawImmediateData s_shared{};
static bool s_sharedKnown = false;

void forget_immediates() noexcept { s_sharedKnown = false; }

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  gfx::CompiledPipeline pipeline;
  if (!gfx::get_pipeline(data.pipeline, pipeline)) {
    return;
  }
  const auto& resources = gfx::detail::resources();
  if (data.tableRow != 0) {
    // The vertex shader reads the draw's row. The two the fragment shader reads are immediates,
    // which seldom change.
    const DrawImmediateData shared{.fogRangeBase = data.immediateData.fogRangeBase, .fade = data.immediateData.fade};
    if (!s_sharedKnown || s_shared.fogRangeBase != shared.fogRangeBase || s_shared.fade != shared.fade) {
      pass.SetImmediates(0, &shared, sizeof(shared));
      s_shared = shared;
      s_sharedKnown = true;
    }
  } else {
    pass.SetImmediates(0, &data.immediateData, sizeof(data.immediateData));
    s_sharedKnown = false;
  }
  const std::array offsets{data.uniformRange.offset};
  // A bind group set that repeats the pass's last is skipped (gfx::uniform_bind_repeats):
  // in Dawn each texture bind group set tracks every texture's usage again.
  if (!gfx::debug_bind_once(false) &&
      !gfx::uniform_bind_repeats(resources.uniformBindGroup.Get(), data.uniformRange.offset)) {
    pass.SetBindGroup(1, resources.uniformBindGroup, offsets.size(), offsets.data());
  }
  if (data.bindGroups.textureBindGroup && !gfx::debug_bind_once(true) &&
      !gfx::texture_bind_repeats(data.bindGroups.textureBindGroup)) {
    const auto bindGroup = gfx::find_bind_group(data.bindGroups.textureBindGroup);
    if (!bindGroup)
      UNLIKELY {
        gfx::texture_bind_repeats(0); // nothing is bound for the next draw to repeat
        return;
      }
    pass.SetBindGroup(2, bindGroup);
    gfx::note_texture_bind();
  }
  // The shared index buffer is bound once a pass; a draw's range is its first index
  // (AURORA_INDEX_REBIND=1 binds each draw's range as before, for comparing).
  static const bool rebind = [] {
    const char* env = std::getenv("AURORA_INDEX_REBIND");
    return env != nullptr && env[0] == '1';
  }();
  uint32_t firstIndex = 0;
  if (rebind) {
    pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16, data.idxRange.offset, data.idxRange.size);
  } else if (data.indexCount != 0) {
    gfx::bind_index_buffer(pass);
    firstIndex = static_cast<uint32_t>(data.idxRange.offset / sizeof(uint16_t));
  }
  if (data.dstAlpha != UINT32_MAX) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
  }
  const uint32_t instances = gfx::debug_empty_draws() ? 0 : data.instanceCount;
  const auto draw = [&] {
    gfx::note_gx_draw(uint64_t(data.indexCount != 0 ? data.indexCount : data.vtxCount) * instances);
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, instances, 0, data.tableRow);
    } else {
      pass.DrawIndexed(data.indexCount, instances, firstIndex, 0, data.tableRow);
    }
  };
  if (pipeline.prepass) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
