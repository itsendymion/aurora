#pragma once

#include "types.hpp"

#include <chrono>

namespace aurora::gfx::clear {
struct PipelineConfig;
} // namespace aurora::gfx::clear

namespace aurora::gx {
struct PipelineConfig;
} // namespace aurora::gx

namespace aurora::rmlui {
struct PipelineConfig;
} // namespace aurora::rmlui

namespace aurora::gfx {

enum class ShaderType : uint8_t {
  Clear = 0,
  GX = 1,
  Rml = 2,
};

struct CompiledPipeline {
  wgpu::RenderPipeline main;
  wgpu::RenderPipeline prepass;

  [[nodiscard]] uint32_t pipeline_count() const {
    return static_cast<uint32_t>(static_cast<bool>(main)) + static_cast<uint32_t>(static_cast<bool>(prepass));
  }
};

void initialize_pipeline_cache();
void shutdown_pipeline_cache();
void begin_pipeline_frame();
void end_pipeline_frame();
void rebuild_pipeline_cache();

PipelineRef find_pipeline(const gx::PipelineConfig& config, const RenderTargetLayout& layout);
PipelineRef find_pipeline(const clear::PipelineConfig& config, const RenderTargetLayout& layout);
PipelineRef find_pipeline(const rmlui::PipelineConfig& config);

bool get_pipeline(PipelineRef ref, CompiledPipeline& pipeline);
// Waits until every pipeline a draw has asked for is compiled, or for `limit`. A draw whose
// pipeline isn't there when its pass is encoded is left out.
void wait_requested_pipelines(std::chrono::milliseconds limit);
// A draw takes `ref` as it was found in an earlier frame: noted if it is still compiling.
void note_pipeline_use(PipelineRef ref);
// Whether a draw since begin_pipeline_frame wanted a pipeline that was still compiling.
bool frame_lacks_pipelines() noexcept;

} // namespace aurora::gfx
