#include "command_processor.hpp"

#include <array>
#include <string_view>
#include <cstdlib>
#include <cstring>
#include <atomic>

#include <aurora/gfx.h>
#include <aurora/gfx.hpp>

#include "../gfx/depth_peek.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/recording.hpp"
#include "../internal.hpp"
#include "dolphin/gd/GDGeometry.h"
#include "dolphin/gx/GXAurora.h"
#include "gx.hpp"
#include "pipeline.hpp"
#include "regs.hpp"
#include "replay.hpp"
#include "shader_info.hpp"
#include "texture.hpp"
#include "trace_2d.hpp"
#include "trace_hash.hpp"

#include <tracy/Tracy.hpp>

#include <algorithm>
#include <cmath>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <span>
#include <vector>

namespace aurora::gx::fifo {
std::array<std::atomic<uint64_t>, 8> g_mergeCounts{};
std::array<std::atomic<uint64_t>, 4> g_mergeImmCounts{};
bool g_mergeCounting = false;
namespace {
constexpr Module Log{"aurora::gx::fifo"};

u16 prepare_idx_buffer(ByteBuffer& buf, GXPrimitive prim, u16 vtxStart, u16 vtxCount) noexcept {
  u16 numIndices = 0;
  if (prim == GX_QUADS) {
    buf.reserve_extra((vtxCount / 4) * 6 * sizeof(u16));

    for (u16 v = 0; v < vtxCount; v += 4) {
      u16 idx0 = vtxStart + v;
      u16 idx1 = vtxStart + v + 1;
      u16 idx2 = vtxStart + v + 2;
      u16 idx3 = vtxStart + v + 3;

      buf.append(idx0);
      buf.append(idx1);
      buf.append(idx2);
      numIndices += 3;

      buf.append(idx2);
      buf.append(idx3);
      buf.append(idx0);
      numIndices += 3;
    }
  } else if (prim == GX_TRIANGLES) {
    buf.reserve_extra(vtxCount * sizeof(u16));
    for (u16 v = 0; v < vtxCount; ++v) {
      const u16 idx = vtxStart + v;
      buf.append(idx);
      ++numIndices;
    }
  } else if (prim == GX_TRIANGLEFAN) {
    buf.reserve_extra(((u32(vtxCount) - 3) * 3 + 3) * sizeof(u16));
    for (u16 v = 0; v < vtxCount; ++v) {
      const u16 idx = vtxStart + v;
      if (v < 3) {
        buf.append(idx);
        ++numIndices;
        continue;
      }
      buf.append(std::array{vtxStart, static_cast<u16>(idx - 1), idx});
      numIndices += 3;
    }
  } else if (prim == GX_TRIANGLESTRIP) {
    buf.reserve_extra(((static_cast<u32>(vtxCount) - 3) * 3 + 3) * sizeof(u16));
    for (u16 v = 0; v < vtxCount; ++v) {
      const u16 idx = vtxStart + v;
      if (v < 3) {
        buf.append(idx);
        ++numIndices;
        continue;
      }
      if ((v & 1) == 0) {
        buf.append(std::array{static_cast<u16>(idx - 2), static_cast<u16>(idx - 1), idx});
      } else {
        buf.append(std::array{static_cast<u16>(idx - 1), static_cast<u16>(idx - 2), idx});
      }
      numIndices += 3;
    }
  } else if (prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS) {
    buf.reserve_extra(6 * sizeof(u16));
    buf.append<u16>(0);
    buf.append<u16>(1);
    buf.append<u16>(3);
    buf.append<u16>(3);
    buf.append<u16>(2);
    buf.append<u16>(0);
    numIndices = 6;
  } else
    UNLIKELY FATAL("unsupported primitive type {}", static_cast<u32>(prim));
  return numIndices;
}

// GX FIFO opcodes - use CP_ prefix to avoid clashing with GXCommandList.h macros
constexpr u8 CP_CMD_NOP = GX_NOP;
constexpr u8 CP_CMD_LOAD_CP_REG = GX_LOAD_CP_REG;
constexpr u8 CP_CMD_LOAD_XF_REG = GX_LOAD_XF_REG;
constexpr u8 CP_CMD_LOAD_INDX_A = GX_LOAD_INDX_A;
constexpr u8 CP_CMD_LOAD_INDX_B = GX_LOAD_INDX_B;
constexpr u8 CP_CMD_LOAD_INDX_C = GX_LOAD_INDX_C;
constexpr u8 CP_CMD_LOAD_INDX_D = GX_LOAD_INDX_D;
constexpr u8 CP_CMD_CALL_DL = GX_CMD_CALL_DL;
constexpr u8 CP_CMD_INVAL_VTX = GX_CMD_INVL_VC;
constexpr u8 CP_CMD_LOAD_BP_REG = GX_LOAD_BP_REG & GX_OPCODE_MASK;

// Primitive type mask
constexpr u8 CP_OPCODE_MASK = GX_OPCODE_MASK;
constexpr u8 CP_VAT_MASK = GX_VAT_MASK;

struct FogRangeLutKey {
  std::array<u16, 10> rangeK;
  f32 rangeCenter;
  f32 renderWidth;
  u32 targetWidth;

  bool operator==(const FogRangeLutKey&) const = default;
};

struct FogRangeLutEntry {
  FogRangeLutKey key;
  std::vector<f32> factors;
};

constexpr size_t MaxFogRangeLuts = 32;
std::vector<FogRangeLutEntry> sFogRangeLuts;

struct DrawCache {
  uint64_t targetLayoutKey = 0;
  PipelineConfig config{};
  ShaderInfo shaderInfo{};
  gfx::PipelineRef pipelineRef{};
  GXBindGroups bindGroups{};
  uint64_t bindGeneration = 0;
  GXVtxFmt fmt = GX_MAX_VTXFMT;
  u8 lineMode = 0;
  bool hasPipeline = false;
  gfx::Range uniformRange{};
  // A uniform built for the state (in sUniformBytes) and pushed to the frame's uniform buffer
  // (uniformRange) only when a draw command uses it: a replay builds one for many draws that
  // off_screen then leaves out (on the deck of Alfonso's ship, about 1,300 a picture), and
  // nothing reads it.
  bool uniformPending = false;
  gfx::Range fogRange{};
  FogRangeLutKey fogRangeKey{};
  bool hasFogRange = false;
  GXVtxFmt lastDrawFmt = GX_MAX_VTXFMT;
  // The texture coordinates the cached pipeline reads from the vertex stream although the
  // game indexes them (expand_small_arrays), one bit for each of TEX0..TEX7.
  u8 expandMask = 0;
  // The matrices the cached uniform carries (a replay's, while it swaps them in), for
  // off_screen.
  Mat4x4<float> uniformProj{};
  std::array<Mat3x4<float>, MaxPnMtx> uniformPos{};
  std::array<Mat3x4<float>, MaxPnMtx> uniformNrm{};
  // The position matrix a small uniform was built for (ShaderInfo::small).
  u32 uniformPnMtx = 0;
  // Set when a draw left out by off_screen moved the cache past the last draw command: the
  // next draw does not merge onto that command.
  bool ahead = false;
};
DrawCache sDrawCache;
ByteBuffer sUniformBytes; // the draw cache's pending uniform

// A replay's draw left out as off screen before it was resolved: on the deck of Alfonso's
// ship (tick 7000) about 1,400 pieces a picture change the pipeline and are then left out,
// each resolving a pipeline, textures and a uniform (most of resolve_gx_draw's 13.7% of the
// game thread on an Odin 2 Portal) that the next piece to change the pipeline replaces. The
// draw owes that resolve. Until something pays it, the draw cache and the state's dirty bits
// stand as they were before the draw, except that the dirty bits it would have cleared read
// clear (dirty below keeps them) and the cache's uniform matrices are the draw's. A later
// draw in the same state (nothing dirty but immediates) is left out against those matrices
// as it would have been; a draw that changes the pipeline puts the kept bits back and
// resolves as the next draw would have (settle_owed); anything else that would read the
// cache pays the debt first, in the left-out draw's own terms: its primitive, format and
// render target, and the state as it was (only the uniform's parts and the immediates may
// have changed since, and those the next draw builds again itself).
struct Owed {
  bool active = false;
  u32 dirty = 0; // the state's dirty bits when the draw was left out
  GXPrimitive prim = GX_TRIANGLES;
  GXVtxFmt fmt = GX_VTXFMT0;
  u16 vtxCount = 0;
  u64 targetLayoutKey = 0;
  u64 bindGeneration = 0;
};
Owed sOwed;

// A draw wholly outside the clip volume draws nothing, and the game draws many: its models are
// transformed on the CPU whole, the GPU clipping away what is out of view. On the deck of the
// Valuan ship in the opening (tick ~6990) 6,300 of a tick's 6,400 draws lie off screen (most
// behind the camera), and each was copied, put in a draw command and encoded in each of the
// tick's three decodes: the stutter there on an Odin 2 Portal. off_screen tests a triangle
// draw's box of positions under the matrices its uniform carries, with a margin past the edges
// (2% of w: the PlayStation look moves a vertex by at most half a 240-line cell); the draw's
// state is still resolved, so its textures are noted for a replay's pairing as before. Lines
// and points (widened on screen), draws with a matrix index per vertex, draws whose positions
// are not F32 in the stream, and every draw while the draw trace (aurora_gx_trace_begin)
// hashes them, are drawn as before. AURORA_CULL=0 draws them all.
static const bool sCullOff = [] {
  const char* e = std::getenv("AURORA_CULL");
  return e != nullptr && e[0] == '0';
}();

static bool may_cull(GXPrimitive prim) noexcept {
  return !sCullOff && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS &&
         g_gxState.vtxDesc[GX_VA_PNMTXIDX] == GX_NONE && g_gxState.vtxDesc[GX_VA_POS] == GX_DIRECT &&
         !trace_hash::g_draws;
}

// Whether every vertex of the draw is outside one edge of the clip volume (or behind the eye)
// under the cached uniform's matrices.
static bool off_screen(GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* vertices) noexcept {
  const auto& posFmt = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
  if (posFmt.type != GX_F32 || posFmt.cnt != GX_POS_XYZ || vtxCount == 0) {
    return false;
  }
  u32 offset = 0; // past the texture matrix indices, a byte each
  for (int i = GX_VA_TEX0MTXIDX; i <= GX_VA_TEX7MTXIDX; ++i) {
    offset += g_gxState.vtxDesc[i] != GX_NONE;
  }
  float lo[3] = {INFINITY, INFINITY, INFINITY};
  float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  // A component that is not finite (all exponent bits set) leaves the draw in, as it was found
  // at the end rather than at once: no branch per component in the loop.
  u32 notFinite = 0;
#if defined(__ARM_NEON)
  // A position a load: x, y and z in three lanes (the fourth is the bytes after them, never
  // used), each lane's least replaced only by a smaller value and its most only by a larger
  // one, as std::min and std::max do below, so the box is the same to the bit. The loop below
  // was 5% of the game thread on the Valuan ship's deck on an Odin 2 Portal. A load reads 4
  // bytes past the position, inside the next vertex; the last one goes through a copy.
  {
    float32x4_t lo4 = vdupq_n_f32(INFINITY);
    float32x4_t hi4 = vdupq_n_f32(-INFINITY);
    uint32x4_t bad4 = vdupq_n_u32(0);
    const uint32x4_t exponent = vdupq_n_u32(0x7F800000u);
    const auto take = [&](uint8x16_t raw) {
      const uint32x4_t bits = vreinterpretq_u32_u8(vrev32q_u8(raw)); // the stream is big-endian
      bad4 = vorrq_u32(bad4, vceqq_u32(vandq_u32(bits, exponent), exponent));
      const float32x4_t f = vreinterpretq_f32_u32(bits);
      lo4 = vbslq_f32(vcltq_f32(f, lo4), f, lo4);
      hi4 = vbslq_f32(vcltq_f32(hi4, f), f, hi4);
    };
    const u8* at = vertices + offset;
    for (u32 v = 0; v + 1 < vtxCount; ++v, at += vtxSize) {
      take(vld1q_u8(at));
    }
    u8 last[16] = {};
    std::memcpy(last, at, 12);
    take(vld1q_u8(last));
    float l4[4];
    float h4[4];
    u32 b4[4];
    vst1q_f32(l4, lo4);
    vst1q_f32(h4, hi4);
    vst1q_u32(b4, bad4);
    for (int c = 0; c < 3; ++c) {
      lo[c] = l4[c];
      hi[c] = h4[c];
      notFinite |= b4[c];
    }
  }
#else
  const u8* at = vertices + offset;
  for (u32 v = 0; v < vtxCount; ++v, at += vtxSize) {
    for (int c = 0; c < 3; ++c) {
      u32 bits;
      std::memcpy(&bits, at + c * 4, 4);
      bits = __builtin_bswap32(bits); // the stream is big-endian
      notFinite |= static_cast<u32>((bits & 0x7F800000u) == 0x7F800000u);
      float f;
      std::memcpy(&f, &bits, 4);
      lo[c] = std::min(lo[c], f);
      hi[c] = std::max(hi[c], f);
    }
  }
#endif
  if (notFinite != 0) {
    return false;
  }
  const auto& m = sDrawCache.uniformPos[std::min<u32>(g_gxState.currentPnMtx, MaxPnMtx - 1)];
  const auto& proj = sDrawCache.uniformProj;
  // Each edge's test is linear in the position: the box's corners all outside one edge put
  // every vertex, inside the box, outside it too.
  u32 outside = 0x1F;
  for (int k = 0; k < 8 && outside != 0; ++k) {
    const float x = (k & 1) != 0 ? hi[0] : lo[0];
    const float y = (k & 2) != 0 ? hi[1] : lo[1];
    const float z = (k & 4) != 0 ? hi[2] : lo[2];
    const float vx = m.m0[0] * x + m.m0[1] * y + m.m0[2] * z + m.m0[3];
    const float vy = m.m1[0] * x + m.m1[1] * y + m.m1[2] * z + m.m1[3];
    const float vz = m.m2[0] * x + m.m2[1] * y + m.m2[2] * z + m.m2[3];
    const float cx = proj.m0[0] * vx + proj.m0[1] * vy + proj.m0[2] * vz + proj.m0[3];
    const float cy = proj.m1[0] * vx + proj.m1[1] * vy + proj.m1[2] * vz + proj.m1[3];
    const float cw = proj.m3[0] * vx + proj.m3[1] * vy + proj.m3[2] * vz + proj.m3[3];
    const float margin = 0.02f * std::abs(cw) + 1e-4f;
    u32 code = 0;
    code |= static_cast<u32>(cx < -cw - margin);
    code |= static_cast<u32>(cx > cw + margin) << 1;
    code |= static_cast<u32>(cy < -cw - margin) << 2;
    code |= static_cast<u32>(cy > cw + margin) << 3;
    code |= static_cast<u32>(cw < -1e-4f) << 4;
    outside &= code;
  }
  return outside != 0;
}

// The pipelines this frame's draws used, most recent first. A draw whose state changed
// usually goes back to a pipeline drawn with moments before (sprites alternating with
// text, say); a hit skips the shader info and the pipeline cache's two hashes and lock.
// Cleared with the draw cache each frame, so the pipeline cache still sees every
// pipeline once a frame (its first-used frame and priority promotion).
struct PipelineMemo {
  uint64_t targetLayoutKey = 0;
  PipelineConfig config{};
  ShaderInfo shaderInfo{};
  gfx::PipelineRef pipelineRef{};
};
constexpr size_t kPipelineMemoSize = 8;
std::array<PipelineMemo, kPipelineMemoSize> sPipelineMemo;
// The memo's slots, most recent first; the first sPipelineMemoCount are in use. An entry is
// 2.9 KB (the config and its shader info), and moving entries to keep the order moved about
// 3 MB a tick under skies-eternal's --fps (some 3,000 lookups a tick, a third of them hits
// past the first): the order moves instead.
std::array<u8, kPipelineMemoSize> sPipelineMemoOrder{0, 1, 2, 3, 4, 5, 6, 7};
static_assert(kPipelineMemoSize == 8);
size_t sPipelineMemoCount = 0;

// Whether two configs that populate_pipeline_config filled are the same, byte for byte. The
// TEV stages are 2,112 of a config's 2,772 bytes, and a draw uses one to three of them:
// populate_pipeline_config leaves the stages past the count (and the indirect stages past
// theirs) as a default ShaderConfig has them, so with the counts equal those are equal too
// and are not compared. On an Odin 2 Portal the memo's compares were about 4% of the game's
// cycles on Alfonso's bridge at --fps 60.
bool same_config(const PipelineConfig& a, const PipelineConfig& b) noexcept {
  const auto* pa = reinterpret_cast<const u8*>(&a);
  const auto* pb = reinterpret_cast<const u8*>(&b);
  const auto same = [&](size_t from, size_t to) { return std::memcmp(pa + from, pb + from, to - from) == 0; };
  constexpr size_t shader = offsetof(PipelineConfig, shaderConfig);
  constexpr size_t tev = shader + offsetof(ShaderConfig, tevStages);
  constexpr size_t tevCount = shader + offsetof(ShaderConfig, tevStageCount);
  constexpr size_t ind = shader + offsetof(ShaderConfig, indStages);
  constexpr size_t indCount = shader + offsetof(ShaderConfig, numIndStages);
  static_assert(tev < tevCount && tevCount < ind && ind < indCount);
  const u32 stages = a.shaderConfig.tevStageCount;
  const u32 indStages = a.shaderConfig.numIndStages;
  if (stages != b.shaderConfig.tevStageCount || indStages != b.shaderConfig.numIndStages || stages > MaxTevStages ||
      indStages > MaxIndStages) {
    return false;
  }
  return same(0, tev) && same(tev, tev + stages * sizeof(TevStage)) && same(tevCount, ind) &&
         same(ind, ind + indStages * sizeof(IndStage)) && same(indCount, sizeof(PipelineConfig));
}

// Fills config's shader info and pipeline from the memo or, on a miss, the pipeline cache.
void resolve_pipeline_memo(DrawCache& cache, uint64_t targetLayoutKey) noexcept {
  for (size_t i = 0; i < sPipelineMemoCount; ++i) {
    const auto& memo = sPipelineMemo[sPipelineMemoOrder[i]];
    if (memo.targetLayoutKey == targetLayoutKey && same_config(memo.config, cache.config)) {
      cache.shaderInfo = memo.shaderInfo;
      cache.pipelineRef = memo.pipelineRef;
      if (i != 0) {
        std::rotate(sPipelineMemoOrder.begin(), sPipelineMemoOrder.begin() + static_cast<ptrdiff_t>(i),
                    sPipelineMemoOrder.begin() + static_cast<ptrdiff_t>(i + 1));
      }
      return;
    }
  }
  cache.shaderInfo = build_shader_info(cache.config.shaderConfig);
  cache.pipelineRef = gfx::pipeline_ref(cache.config);
  if (sPipelineMemoCount < kPipelineMemoSize) {
    ++sPipelineMemoCount;
  }
  // The least recent slot (or, while the memo grows, an unused one) takes the new entry and
  // goes first.
  std::rotate(sPipelineMemoOrder.begin(), sPipelineMemoOrder.begin() + static_cast<ptrdiff_t>(sPipelineMemoCount - 1),
              sPipelineMemoOrder.begin() + static_cast<ptrdiff_t>(sPipelineMemoCount));
  sPipelineMemo[sPipelineMemoOrder[0]] = {targetLayoutKey, cache.config, cache.shaderInfo, cache.pipelineRef};
}

FogRangeLutKey fog_range_lut_key() noexcept {
  const auto& state = g_gxState.fog;
  const f32 logicalWidth = std::max(g_gxState.logicalViewport.width, 1.f);
  const f32 renderWidth = std::max(g_gxState.renderViewport.width, 1.f);
  return {
      .rangeK = state.rangeK,
      .rangeCenter = ((static_cast<f32>(state.rangeCenter) - g_gxState.logicalViewport.left) / logicalWidth) * 2.f -
                     1.f + (g_gxState.renderViewport.left / renderWidth) * 2.f,
      .renderWidth = renderWidth,
      .targetWidth = gfx::get_render_target_size().x,
  };
}

std::vector<f32> build_fog_range_lut(const FogRangeLutKey& key) {
  std::array<f32, 10> rangeK;
  for (u32 i = 0; i < rangeK.size(); ++i) {
    const u32 source = (i & ~1u) | (1u - (i & 1u));
    rangeK[i] = static_cast<f32>(key.rangeK[source]) / 64.f;
  }

  std::vector<f32> lut(key.targetWidth);
  for (u32 x = 0; x < key.targetWidth; ++x) {
    const f32 screenX = ((static_cast<f32>(x) + 0.5f) / key.renderWidth) * 2.f - 1.f;
    const f32 offset = screenX - key.rangeCenter;
    const f32 rangeIndex = std::clamp(9.f - std::abs(offset) * 9.f, 0.f, 9.f);
    const u32 lower = static_cast<u32>(rangeIndex);
    const u32 upper = std::min(lower + 1, 9u);
    const f32 fraction = rangeIndex - static_cast<f32>(lower);
    const f32 k = std::max(rangeK[lower] * (1.f - fraction) + rangeK[upper] * fraction, 0.000001f);
    lut[x] = std::sqrt(offset * offset + k * k) / k;
  }
  return lut;
}

const std::vector<f32>& resolve_fog_range_lut(const FogRangeLutKey& key) {
  for (const auto& entry : sFogRangeLuts) {
    if (entry.key == key) {
      return entry.factors;
    }
  }
  if (sFogRangeLuts.size() == MaxFogRangeLuts) {
    sFogRangeLuts.erase(sFogRangeLuts.begin());
  }
  sFogRangeLuts.emplace_back(FogRangeLutEntry{key, build_fog_range_lut(key)});
  return sFogRangeLuts.back().factors;
}

gfx::Range push_fog_range_lut(const FogRangeLutKey& key) {
  const auto& lut = resolve_fog_range_lut(key);
  return gfx::push_storage(reinterpret_cast<const u8*>(lut.data()), lut.size() * sizeof(f32));
}

u8 line_mode_for_prim(GXPrimitive prim) noexcept {
  switch (prim) {
  case GX_LINES:
    return 1;
  case GX_LINESTRIP:
    return 2;
  case GX_POINTS:
    return 3;
  default:
    return 0;
  }
}
} // namespace

static void handle_draw(u8 cmd, ByteReader& reader) noexcept;
static void handle_aurora(ByteReader& reader) noexcept;

static ProcessResult process_commands(const u8* data, u32 size) noexcept;

ProcessResult process(const u8* data, u32 size) noexcept {
  if (trace_hash::g_stream)
    UNLIKELY {
      trace_hash::stream_begin(data);
      const ProcessResult result = process_commands(data, size);
      trace_hash::stream_end(result.bytesProcessed);
      return result;
    }
  return process_commands(data, size);
}

static ProcessResult process_commands(const u8* data, u32 size) noexcept {
  ZoneScoped;
  ByteReader reader{{data, size}};

  while (!reader.empty()) {
    const u8 cmd = reader.read<u8>();
    u8 opcode = cmd & CP_OPCODE_MASK;

    switch (opcode) {
    case CP_CMD_NOP:
      continue;

    case CP_CMD_LOAD_BP_REG: {
      const u32 value = reader.read<u32>();
      handle_bp(value);
      if (reg_get(value, 8, 24) == GX_BP_REG_DRAWDONE) {
        return {static_cast<u32>(reader.offset()), true};
      }
      break;
    }

    case CP_CMD_LOAD_CP_REG: {
      const u8 addr = reader.read<u8>();
      handle_cp(addr, reader.read<u32>());
      break;
    }

    case CP_CMD_LOAD_XF_REG: {
      const u32 header = reader.read<u32>();
      const u32 count = ((header >> 16) & 0xFFFF) + 1;
      const u16 addr = header & 0xFFFF;
      handle_xf(addr, reader.take(count * sizeof(u32)));
      break;
    }

    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: {
      ZoneScopedN("LOAD_INDX");
      const u32 arrayType = GX_POS_MTX_ARRAY + (opcode - CP_CMD_LOAD_INDX_A) / 0x08;
      const u16 srcArrayIdx = reader.read<u16>();
      const u16 addrLen = reader.read<u16>();

      const u16 len = (addrLen >> 12) + 1;
      const u16 dstAddr = addrLen & 0x0FFF;
      auto const& array = g_gxState.arrays[arrayType];
      const u32 srcOffset = static_cast<u32>(srcArrayIdx) * array.stride;
      const u32 srcSize = static_cast<u32>(len) * sizeof(u32);
      AURORA_ASSERT(array.data != nullptr, "indexed XF load from unmapped array {}", arrayType);
      AURORA_ASSERT(srcOffset <= array.size && srcSize <= array.size - srcOffset,
                    "indexed XF load outside array {}: offset={}, size={}, array size={}", arrayType, srcOffset,
                    srcSize, array.size);
      auto const* srcData =
          static_cast<const u8*>(replay::source(static_cast<const u8*>(array.data) + srcOffset, srcSize));
      replay::note_read(array.data, array.size);
      if (!copy_xf_data(dstAddr, srcData, len, array.le ? std::endian::little : std::endian::big)) {
#ifndef NDEBUG
        Log.debug("Unimplemented indexed XF load (opcode 0x{:02X}, dstAddr=%04x)", opcode, dstAddr);
#endif
      }
      break;
    }

    case CP_CMD_CALL_DL: {
      // Call display list: 8 bytes (address + size)
      Log.warn("Ignoring nested GX_CMD_CALL_DL");
      reader.skip(8);
      break;
    }

    case CP_CMD_INVAL_VTX: {
      for (auto& array : g_gxState.arrays) {
        array.cachedRange = {};
      }
      g_gxState.dirty |= DirtyImmediates;
      break;
    }

    case GX_AURORA: {
      handle_aurora(reader);
      break;
    }

    // Draw commands: 0x80-0xBF
    case GX_DRAW_QUADS:
    case GX_DRAW_TRIANGLES:
    case GX_DRAW_TRIANGLE_STRIP:
    case GX_DRAW_TRIANGLE_FAN:
    case GX_DRAW_LINES:
    case GX_DRAW_LINE_STRIP:
    case GX_DRAW_POINTS: {
      handle_draw(cmd, reader);
      break;
    }

    default:
      // Check if it's a draw command (0x80-0xBF range)
      if (cmd >= 0x80) {
        handle_draw(cmd, reader);
      } else if (replay::replaying()) {
        replay::fail("unknown opcode");
        return {size, false};
      } else {
        // Hex dump surrounding bytes for debugging
        {
          const size_t pos = reader.offset();
          size_t dumpStart = (pos > 17) ? pos - 17 : 0;
          size_t dumpEnd = (pos + 16 < size) ? pos + 16 : size;
          std::string hex;
          for (size_t i = dumpStart; i < dumpEnd; i++) {
            if (i == pos - 1)
              hex += fmt::format("[{:02x}]", data[i]);
            else
              hex += fmt::format(" {:02x}", data[i]);
          }
          Log.error("  hex dump (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
        }
        FATAL("command_processor: unknown opcode 0x{:02X} at pos {}", cmd, reader.offset() - 1);
      }
      break;
    }
  }
  return {size, false};
}

[[noreturn]] static void handle_draw_overrun(size_t totalVtxBytes, const ByteReader& reader) noexcept {
  // Hex dump around the draw command for debugging
  const size_t pos = reader.offset();
  const size_t size = reader.size();
  const u8* data = reader.data();
  size_t cmdPos = pos - 2 - 1; // opcode byte position (before vtxCount and pos++)
  size_t dumpStart = (cmdPos > 16) ? cmdPos - 16 : 0;
  size_t dumpEnd = (cmdPos + 32 < size) ? cmdPos + 32 : size;
  std::string hex;
  for (size_t i = dumpStart; i < dumpEnd; i++) {
    if (i == cmdPos)
      hex += fmt::format("[{:02x}]", data[i]);
    else
      hex += fmt::format(" {:02x}", data[i]);
  }
  Log.error("  hex dump around draw cmd (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
  FATAL("draw vertex data overrun: need {} bytes at pos {}, have {}", totalVtxBytes, pos, reader.remaining());
}

static u32 calc_vtx_size(GXVtxFmt fmt) noexcept {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT: {
      const auto attr = static_cast<GXAttr>(i);
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    }
    case GX_INDEX8:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 6 : 2;
      break;
    }
  }
  g_gxState.lastVtxFmt = fmt;
  g_gxState.lastVtxSize = vtxSize;
  return vtxSize;
}

// The fade of the draw being pushed (DrawImmediateData::fade): set only around a replay's
// cross-faded flipbook draws.
static u32 sDrawFade = 0;
// The cached pipeline reads a replay's blended arrays as floats (AttrArray::replayType).
static bool sPipelineFloatArrays = false;
// The texture coordinates the draw being pushed carries in its vertex stream (DrawCache::expandMask).
static u8 sDrawExpandMask = 0;

// Merging small draws (aurora_gx_merge_small_draws, or AURORA_MERGE_SMALL_DRAWS=1; off by
// default). A game that invalidates the vertex cache before every primitive and indexes a
// small texture coordinate array of each primitive's own makes every draw upload its arrays
// again, and none merge. With this on, an array whose bytes are those of its last upload
// reuses it, small texture coordinate arrays are carried in the vertex stream
// (expand_small_arrays), and a draw whose state comes out the same as the last draw's merges
// with it. The pictures differ only where a merged triangle shares an edge with an earlier
// one: a GPU may shade fragments of both in one 2x2 quad, so the texture's level of detail
// along the edge comes from screen derivatives across the two (Apple M-series: tens of
// pixels a picture, a few levels at most). Aurora's merging of draws with no state change at
// all does the same.
static std::atomic<bool> sMergeSmallDrawsSetting = [] {
  const char* env = std::getenv("AURORA_MERGE_SMALL_DRAWS");
  return env != nullptr && env[0] == '1';
}();
// The setting as it stood at the start of the frame being recorded (forget_array_uploads).
static bool sMergeSmallDraws = sMergeSmallDrawsSetting.load();

// The last upload of each indexed attribute's array this frame (with sMergeSmallDraws).
struct ArrayUpload {
  gfx::Range range;
  u8 replayType = 0xFF;
  u8 replayStride = 0;
  std::vector<u8> bytes;
};
static std::array<ArrayUpload, GX_VA_TEX7 + 1> sArrayUploads;
static void upload_array(int attr, GXVtxFmt fmt) noexcept {
  auto& array = g_gxState.arrays[attr];
  replay::note_read(array.data, array.size);
  if (array.cachedRange.size != 0) {
    return;
  }
  u32 size = array.size;
  const void* bytes = replay::array_bytes(static_cast<GXAttr>(attr), fmt, array, size);
  if (!sMergeSmallDraws || bytes == nullptr) {
    array.cachedRange = gfx::push_storage(static_cast<const uint8_t*>(bytes), size);
    return;
  }
  auto& last = sArrayUploads[attr];
  if (last.range.size != 0 && last.replayType == array.replayType && last.replayStride == array.replayStride &&
      last.bytes.size() == size && std::memcmp(last.bytes.data(), bytes, size) == 0) {
    array.cachedRange = last.range;
    return;
  }
  array.cachedRange = gfx::push_storage(static_cast<const uint8_t*>(bytes), size);
  last.range = array.cachedRange;
  last.replayType = array.replayType;
  last.replayStride = array.replayStride;
  const auto* b = static_cast<const u8*>(bytes);
  last.bytes.assign(b, b + size);
}

// A draw whose only change since the draw before is the immediates being marked dirty (the
// vertex cache invalidated, the current matrix set again) and whose immediates come out the
// same apart from where its vertices start: the state is the last draw's, so it is clean.
static bool immediates_unchanged(GXVtxFmt fmt) noexcept {
  const auto* last = gfx::get_last_draw_command<DrawData>();
  if (last == nullptr || last->immediateData.currentPnMtx != g_gxState.currentPnMtx ||
      last->immediateData.fade != 0 || sPipelineFloatArrays) {
    return false;
  }
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    upload_array(i, fmt);
    const auto& array = g_gxState.arrays[i];
    if (array.replayType != 0xFF || array.cachedRange.offset != last->immediateData.arrayStart[i - GX_VA_POS]) {
      return false;
    }
  }
  const auto& cache = sDrawCache;
  if (cache.config.shaderConfig.fogRangeEnabled &&
      (!cache.hasFogRange || cache.fogRangeKey != fog_range_lut_key() ||
       last->immediateData.fogRangeBase != cache.fogRange.offset / sizeof(u32))) {
    return false;
  }
  return true;
}
// Textures a replay's cross-faded draw binds instead of the state's (its previous cell's).
static std::span<const replay::PreviousTexture> sTextureOverride;

// A draw's pipeline, bind groups and uniform, and its immediates but for where its vertices
// start.
static void settle_owed() noexcept;

static DrawImmediateData resolve_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount,
                                         const u64* owedLayoutKey = nullptr) noexcept {
  settle_owed();
  auto& state = g_gxState;
  auto& cache = sDrawCache;

  DrawImmediateData immediates{.currentPnMtx = state.currentPnMtx, .fade = sDrawFade != 0 ? sDrawFade : state.dissolve};
  bool floatArrays = false;
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    upload_array(i, fmt);
    auto& array = state.arrays[i];
    floatArrays |= array.replayType != 0xFF;
    immediates.arrayStart[i - GX_VA_POS] = array.cachedRange.offset;
  }
  // A replay's blended arrays read as floats need their own pipeline, and so does the next
  // draw after one.
  if (floatArrays || sPipelineFloatArrays) {
    state.dirty |= DirtyPipeline;
  }

  const u8 lineMode = line_mode_for_prim(prim);
  const auto targetLayoutKey = owedLayoutKey != nullptr ? *owedLayoutKey : gfx::get_render_target_layout().key;
  const bool pipelineValid = cache.hasPipeline && (state.dirty & DirtyPipeline) == 0 && cache.fmt == fmt &&
                             cache.lineMode == lineMode && cache.targetLayoutKey == targetLayoutKey;
  if (!pipelineValid) {
    const bool hadPipeline = cache.hasPipeline;
    const auto prevSampledTextures = cache.shaderInfo.sampledTextures;
    const auto prevSampledIndTextures = cache.shaderInfo.sampledIndTextures;
    populate_pipeline_config(cache.config, prim, fmt);
    cache.expandMask = sDrawExpandMask;
    sPipelineFloatArrays = floatArrays;
    resolve_pipeline_memo(cache, targetLayoutKey);
    cache.targetLayoutKey = targetLayoutKey;
    cache.fmt = fmt;
    cache.lineMode = lineMode;
    cache.hasPipeline = true;
    state.dirty = (state.dirty & ~DirtyPipeline) | DirtyUniform;
    if (!hadPipeline || prevSampledTextures != cache.shaderInfo.sampledTextures ||
        prevSampledIndTextures != cache.shaderInfo.sampledIndTextures) {
      cache.bindGeneration = 0;
    }
  }

  const bool bindGroupsValid =
      (state.dirty & DirtyTextures) == 0 && cache.bindGeneration == texture::current_bind_generation();
  if (!bindGroupsValid) {
    const auto prevBindGroup = cache.bindGroups.textureBindGroup;
    resolve_sampled_textures(cache.shaderInfo);
    for (const auto& t : sTextureOverride) {
      g_gxState.textures[t.map] = t.bind;
    }
    cache.bindGroups = build_bind_groups(cache.shaderInfo);
    cache.bindGeneration = texture::current_bind_generation();
    state.dirty &= ~DirtyTextures;
    // For texture_size_bias uniform
    if (cache.bindGroups.textureBindGroup != prevBindGroup) {
      state.dirty |= DirtyUniform;
    }
  }

  const bool uniformValid = (state.dirty & DirtyUniform) == 0 && (cache.uniformPending || cache.uniformRange.size != 0);
  if (!uniformValid) {
    replay::before_uniform(prim, fmt, vtxCount);
    fill_uniform_bytes(sUniformBytes, cache.shaderInfo);
    cache.uniformPending = true;
    cache.uniformRange = {};
    cache.uniformProj = state.proj;
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      cache.uniformPos[i] = state.pnMtx[i].pos;
      cache.uniformNrm[i] = state.pnMtx[i].nrm;
    }
    cache.uniformPnMtx = state.currentPnMtx;
    replay::after_uniform();
    state.dirty &= ~DirtyUniform;
  } else if (cache.shaderInfo.small && cache.uniformPnMtx != state.currentPnMtx) {
    // The same uniform with another of its matrices. Not a build of its own to a replay, which
    // pairs the draws of two ticks by where their uniforms were built: the matrices are those
    // of the last build, which a replay may have moved.
    const u32 at = std::min<u32>(state.currentPnMtx, MaxPnMtx - 1);
    std::memcpy(sUniformBytes.data() + SmallUniformMtxOffset, &cache.uniformPos[at], sizeof(Mat3x4<float>));
    std::memcpy(sUniformBytes.data() + SmallUniformMtxOffset + sizeof(Mat3x4<float>), &cache.uniformNrm[at],
                sizeof(Mat3x4<float>));
    cache.uniformPnMtx = state.currentPnMtx;
    cache.uniformPending = true;
    cache.uniformRange = {};
  }
  if (cache.config.shaderConfig.fogRangeEnabled) {
    const auto key = fog_range_lut_key();
    if (!cache.hasFogRange || cache.fogRangeKey != key) {
      cache.fogRange = push_fog_range_lut(key);
      cache.fogRangeKey = key;
      cache.hasFogRange = true;
    }
  }
  immediates.fogRangeBase = cache.fogRange.offset / sizeof(u32);

  state.dirty &= ~DirtyImmediates;
  return immediates;
}

// What a left-out draw owed (sOwed), settled before anything reads the draw cache: dropped
// when the pipeline has changed since (the next resolve does all it would have, and with the
// kept dirty bits back, nothing of the cache is taken as it stood), else paid.
static void settle_owed() noexcept {
  if (!sOwed.active) {
    return;
  }
  sOwed.active = false;
  const u32 since = g_gxState.dirty;
  g_gxState.dirty |= sOwed.dirty;
  if (since & DirtyPipeline) {
    return;
  }
  g_gxState.dirty = sOwed.dirty;
  resolve_gx_draw(sOwed.prim, sOwed.fmt, sOwed.vtxCount, &sOwed.targetLayoutKey);
  g_gxState.dirty |= since;
}

static void emit_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, DrawImmediateData immediates,
                         gfx::Range vertRange, gfx::Range idxRange, u32 numIndices) noexcept {
  auto& state = g_gxState;
  auto& cache = sDrawCache;
  immediates.vtxStart = vertRange.offset;
  cache.ahead = false;
  if (cache.uniformPending) {
    cache.uniformRange = gfx::push_uniform(sUniformBytes.data(), sUniformBytes.size());
    cache.uniformPending = false;
  }

  uint32_t instanceCount = 1;
  if (prim == GX_LINES) {
    instanceCount = vtxCount / 2;
  } else if (prim == GX_LINESTRIP) {
    instanceCount = vtxCount - 1;
  } else if (prim == GX_POINTS) {
    instanceCount = vtxCount;
  }
  cache.lastDrawFmt = fmt;
  if (trace_hash::g_unmerged) {
    const auto& config = cache.config.shaderConfig;
    bool reads = cache.shaderInfo.usedIndStages.any();
    for (u32 i = 0; i < config.tevStageCount; ++i) {
      const auto& stage = config.tevStages[i];
      reads |= stage.indTexMtxId != GX_ITM_OFF || stage.indTexWrapS != GX_ITW_OFF || stage.indTexWrapT != GX_ITW_OFF ||
               stage.indTexAddPrev;
    }
    trace_hash::note_unread_scales(cache.pipelineRef, reads ? ~0u : trace_hash::g_scalesAt);
  }
  u32 tableRow = 0;
  if (draw_table() && cache.lineMode == 0) {
    tableRow = gfx::push_storage(reinterpret_cast<const u8*>(&immediates), sizeof(immediates)).offset / sizeof(u32);
  }
  gfx::push_draw_command(DrawData{
      .pipeline = cache.pipelineRef,
      .bindGroups = cache.bindGroups,
      .vertRange = vertRange,
      .idxRange = idxRange,
      .uniformRange = cache.uniformRange,
      .immediateData = immediates,
      .vtxCount = vtxCount,
      .indexCount = numIndices,
      .instanceCount = instanceCount,
      .tableRow = tableRow,
      .dstAlpha = state.dstAlpha,
      .writesDepth = cache.config.depthCompare && cache.config.depthUpdate,
  });
}

static void push_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, gfx::Range vertRange, gfx::Range idxRange,
                         u32 numIndices) noexcept {
  const DrawImmediateData immediates = resolve_gx_draw(prim, fmt, vtxCount);
  emit_gx_draw(prim, fmt, vtxCount, immediates, vertRange, idxRange, numIndices);
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, gfx::Range vertRange) noexcept {
  ZoneScoped;
  u32 numIndices = 0;
  gfx::Range idxRange;

  if (prim != GX_TRIANGLES) {
    ZoneScopedN("build idx buffer");
    static ByteBuffer idxBuf;
    numIndices = prepare_idx_buffer(idxBuf, prim, 0, vtxCount);
    idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), 4);
    idxBuf.clear();
  }

  push_gx_draw(prim, fmt, vtxCount, vertRange, idxRange, numIndices);
}

// Small indexed texture coordinate arrays, carried in the vertex stream. Skies of Arcadia
// points GX_VA_TEX0 at a few coordinates of each primitive's own (18 to 66 bytes) and
// invalidates the vertex cache before every primitive, so every draw had arrays of its own
// and none merged: a busy village made 3,085 draws of about ten vertices, and on a tile-based
// GPU each draw's set-up is paid in the binning pass and again in every bin. An expanded
// coordinate is the array's bytes (big-endian, as the stream's are) in place of its index,
// read by the shader as a direct attribute with the same conversion, so the values are the
// same. Not for a replay's blended arrays (read as floats), an index past its array, or
// NBT normals. Only with sMergeSmallDraws.
constexpr u32 MaxExpandedArray = 512;

struct ExpandedDraw {
  u8 mask = 0;
};

// Sets the expanded coordinates' vertex descriptors to direct while the draw is pushed.
struct VtxDescOverride {
  u8 mask;
  std::array<GXAttrType, GX_VA_TEX7 + 1> saved{};
  explicit VtxDescOverride(u8 m) : mask(m) {
    for (int t = 0; t < 8; ++t) {
      if (mask & (1u << t)) {
        saved[GX_VA_TEX0 + t] = g_gxState.vtxDesc[GX_VA_TEX0 + t];
        g_gxState.vtxDesc[GX_VA_TEX0 + t] = GX_DIRECT;
      }
    }
  }
  ~VtxDescOverride() {
    for (int t = 0; t < 8; ++t) {
      if (mask & (1u << t)) {
        g_gxState.vtxDesc[GX_VA_TEX0 + t] = saved[GX_VA_TEX0 + t];
      }
    }
  }
  VtxDescOverride(const VtxDescOverride&) = delete;
  VtxDescOverride& operator=(const VtxDescOverride&) = delete;
};

// A draw's expansion as it is worked out before the draw is known to be pushed: the
// coordinates' sources and the stream's steps (expand_small_arrays), the stream itself built
// only for a draw that is (fill_small_arrays). On the Valuan ship's deck most draws are then
// left out as off screen, and building their streams was 3% of the game thread on an Odin 2
// Portal.
struct SmallArraySource {
  const u8* bytes = nullptr;
  u32 size = 0;
  u32 elemBytes = 0;
  u8 compSize = 0;
  bool swap = false;
};
struct SmallArrayStep {
  u32 len;
  s32 t;      // the expanded coordinate set, or -1 to copy
  u32 stride; // of its array, when expanded
  bool index8;
};
struct SmallArrays {
  std::array<SmallArraySource, 8> sources{};
  std::array<SmallArrayStep, GX_VA_TEX7 - GX_VA_PNMTXIDX + 1> steps{};
  size_t stepCount = 0;
  u32 newSize = 0;
  u16 vtxCount = 0;
  const u8* vertices = nullptr;
};

static ExpandedDraw expand_small_arrays(GXVtxFmt fmt, u16 vtxCount, u32 vtxSize, const u8* vertices,
                                        SmallArrays& plan) noexcept {
  ExpandedDraw result;
  if (!sMergeSmallDraws || vtxCount == 0) {
    return result;
  }
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  auto& sources = plan.sources;
  sources = {};
  for (int t = 0; t < 8; ++t) {
    const int i = GX_VA_TEX0 + t;
    const auto type = g_gxState.vtxDesc[i];
    if (type != GX_INDEX8 && type != GX_INDEX16) {
      continue;
    }
    auto& array = g_gxState.arrays[i];
    if (array.data == nullptr || array.size == 0 || array.size > MaxExpandedArray || array.stride == 0) {
      continue;
    }
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    const u8 compSize = comp_type_size(attr, attrFmt.type);
    const u32 elemBytes = compSize * comp_cnt_count(attr, attrFmt.cnt);
    if (elemBytes > array.stride) {
      continue;
    }
    replay::note_read(array.data, array.size);
    u32 size = array.size;
    const void* bytes = replay::array_bytes(attr, fmt, array, size);
    if (array.replayType != 0xFF || bytes == nullptr) {
      continue;
    }
    sources[t] = SmallArraySource{static_cast<const u8*>(bytes), size, elemBytes, compSize, array.le && compSize > 1};
    result.mask |= 1u << t;
  }
  if (result.mask == 0) {
    return result;
  }
  // The stream's layout, attribute by attribute, as populate_pipeline_config lays it out.
  u32 newSize = vtxSize;
  for (int t = 0; t < 8; ++t) {
    if (result.mask & (1u << t)) {
      newSize += sources[t].elemBytes - (g_gxState.vtxDesc[GX_VA_TEX0 + t] == GX_INDEX8 ? 1 : 2);
    }
  }
  // Each present attribute's length in the stream and whether it is expanded, worked out once
  // for the draw rather than for every vertex; a run of attributes copied as they are is one step.
  auto& steps = plan.steps;
  size_t& stepCount = plan.stepCount;
  stepCount = 0;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto type = g_gxState.vtxDesc[i];
    if (type == GX_NONE) {
      continue;
    }
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    u32 len;
    if (type == GX_DIRECT) {
      len = comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
    } else {
      const bool nbt3 = i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3;
      len = type == GX_INDEX8 ? (nbt3 ? 3 : 1) : (nbt3 ? 6 : 2);
    }
    const int t = i - GX_VA_TEX0;
    const bool expand = t >= 0 && (result.mask & (1u << t));
    if (!expand && stepCount != 0 && steps[stepCount - 1].t < 0) {
      steps[stepCount - 1].len += len; // attributes copied as they are, one after another: one copy
      continue;
    }
    steps[stepCount++] = SmallArrayStep{len, expand ? t : -1, g_gxState.arrays[i].stride, type == GX_INDEX8};
  }
  // Every index inside its array, or the draw is left as the game made it.
  const u8* src = vertices;
  for (u16 v = 0; v < vtxCount; ++v) {
    for (size_t k = 0; k < stepCount; ++k) {
      const auto& step = steps[k];
      if (step.t >= 0) {
        const auto& source = sources[step.t];
        const u32 index = step.index8 ? src[0] : (u32(src[0]) << 8 | src[1]);
        if (index * step.stride + source.elemBytes > source.size) {
          return {};
        }
      }
      src += step.len;
    }
  }
  plan.newSize = newSize;
  plan.vtxCount = vtxCount;
  plan.vertices = vertices;
  return result;
}

// The stream expand_small_arrays worked out, built in out.
static void fill_small_arrays(const SmallArrays& plan, ByteBuffer& out) noexcept {
  const auto& sources = plan.sources;
  const auto& steps = plan.steps;
  const size_t stepCount = plan.stepCount;
  const u16 vtxCount = plan.vtxCount;
  out.clear();
  out.append_zeroes(size_t(plan.newSize) * vtxCount);
  u8* dst = out.data();
  const u8* src = plan.vertices;
  for (u16 v = 0; v < vtxCount; ++v) {
    for (size_t k = 0; k < stepCount; ++k) {
      const auto& step = steps[k];
      const u32 len = step.len;
      if (step.t >= 0) {
        const auto& source = sources[step.t];
        const u32 index = step.index8 ? src[0] : (u32(src[0]) << 8 | src[1]);
        const u32 at = index * step.stride;
        const u8* elem = source.bytes + at;
        if (source.swap) {
          for (u32 c = 0; c < source.elemBytes; c += source.compSize) {
            for (u32 b = 0; b < source.compSize; ++b) {
              dst[c + b] = elem[c + source.compSize - 1 - b];
            }
          }
        } else {
          std::memcpy(dst, elem, source.elemBytes);
        }
        dst += source.elemBytes;
      } else {
        std::memcpy(dst, src, len);
        dst += len;
      }
      src += len;
    }
  }
}

// Counts the additive, depth-writing, less-or-equal 3D draws in a row (glow_stack_offset, gx.cpp): every draw of the
// stream, those left out as off screen too, so that a replay numbers them as the tick did.
static void note_glow_stack() noexcept {
  auto& state = g_gxState;
  const bool stacks = state.blendMode == GX_BM_BLEND && state.blendFacDst == GX_BL_ONE && state.depthCompare &&
                      state.depthUpdate && state.depthFunc == GX_LEQUAL && state.projType == GX_PERSPECTIVE;
  const u8 run = stacks ? std::min<u8>(state.glowRun + 1, MaxGlowRun) : 0;
  if (glow_stack_index(run) != glow_stack_index(state.glowRun)) {
    state.dirty |= DirtyPipeline;
  }
  state.glowRun = run;
}

static void draw_prim(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, ByteReader& reader) noexcept {
  ZoneScoped;
  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt)
    LIKELY { vtxSize = g_gxState.lastVtxSize; }
  else
    UNLIKELY { vtxSize = calc_vtx_size(fmt); }

  u32 totalVtxBytes = vtxCount * vtxSize;
  if (totalVtxBytes > reader.remaining())
    UNLIKELY {
      if (replay::replaying()) {
        replay::fail("draw overrun");
        reader.skip(reader.remaining());
        return;
      }
      handle_draw_overrun(totalVtxBytes, reader);
    }

  if (replay::posing())
    UNLIKELY {
      replay::pose_draw(prim, fmt, vtxCount, vtxSize, reader.take(totalVtxBytes).data());
      return;
    }
  note_glow_stack();
  // Push raw vertex data to buffer. Merged draws must remain contiguous with the previous range.
  const auto vertexData = reader.take(totalVtxBytes);
  if (trace_2d::enabled() && !replay::replaying())
    UNLIKELY { trace_2d::draw(prim, fmt, vtxCount, vtxSize, vertexData.data()); }
  const u8* vertices = replay::vertices(prim, fmt, vtxCount, vtxSize, vertexData.data());
  replay::Crossfade fade;
  if (replay::crossfade(fade))
    UNLIKELY {
      // A replay's cross-faded flipbook: this tick's cell scaled by weight, the previous
      // tick's by 1 - weight (with its own textures, when it swapped them), each a draw of
      // its own (a draw's fade is per draw).
      if (sDrawCache.expandMask != 0) {
        g_gxState.dirty |= DirtyPipeline;
      }
      gfx::Range vertRange = gfx::push_verts(vertices, vertexData.size(), 4);
      sDrawFade = std::bit_cast<u32>(1.f - fade.weight);
      handle_draw_unmerged(prim, fmt, vtxCount, vertRange);
      vertRange = gfx::push_verts(fade.previous, vertexData.size(), 4);
      sDrawFade = std::bit_cast<u32>(fade.weight);
      std::array<gfx::TextureBind, MaxTextures> saved;
      if (!fade.textures.empty()) {
        for (const auto& t : fade.textures) {
          saved[t.map] = g_gxState.textures[t.map];
        }
        sTextureOverride = fade.textures;
        g_gxState.dirty |= DirtyTextures;
      }
      handle_draw_unmerged(prim, fmt, vtxCount, vertRange);
      if (!fade.textures.empty()) {
        for (const auto& t : fade.textures) {
          g_gxState.textures[t.map] = saved[t.map];
        }
        sTextureOverride = {};
        g_gxState.dirty |= DirtyTextures;
      }
      sDrawFade = 0;
      return;
    }
  // Texture coordinates the game indexes from small arrays of their own are carried in the
  // vertex stream instead, so the draws merge (expand_small_arrays).
  static ByteBuffer expanded;
  static SmallArrays smallArrays;
  const ExpandedDraw exp = expand_small_arrays(fmt, vtxCount, vtxSize, vertices, smallArrays);
  const u8* streamVertices = vertices; // positions where off_screen reads them, before expansion
  const size_t vertexBytes = exp.mask != 0 ? size_t(smallArrays.newSize) * vtxCount : vertexData.size();
  // The stream as pushed: built here, for a draw that is.
  bool filled = false;
  const auto stream = [&]() noexcept -> const u8* {
    if (exp.mask != 0 && !filled) {
      fill_small_arrays(smallArrays, expanded);
      vertices = expanded.data();
      filled = true;
    }
    return vertices;
  };
  sDrawExpandMask = exp.mask;
  if (exp.mask != sDrawCache.expandMask) {
    g_gxState.dirty |= DirtyPipeline;
  }
  const VtxDescOverride vtxDescOverride{exp.mask};

  if (sMergeSmallDraws && !sDrawCache.ahead && g_gxState.dirty == DirtyImmediates && fmt == sDrawCache.lastDrawFmt &&
      sDrawCache.lineMode == 0 && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS &&
      immediates_unchanged(fmt)) {
    g_gxState.dirty = 0;
  }
  const bool cleanState = !sDrawCache.ahead && !sDrawCache.uniformPending && g_gxState.dirty == 0 && fmt == sDrawCache.lastDrawFmt && sDrawCache.lineMode == 0 &&
                          prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  auto* lastDraw = cleanState ? gfx::get_last_draw_command<DrawData>() : nullptr;
  // Kept only for that line: two to eight atomic adds a draw (on an Odin 2 Portal each a call),
  // and with only the immediates dirty a look at every indexed array.
  if (g_mergeCounting) {
    // Profiling counts (AURORA_GPU_TIMES line): why a draw did not merge with the one before.
    auto& c = g_mergeCounts;
    auto& c2 = g_mergeImmCounts;
    const u32 d = g_gxState.dirty;
    if (d & DirtyPipeline) c[0].fetch_add(1, std::memory_order_relaxed);
    if (d & DirtyTextures) c[1].fetch_add(1, std::memory_order_relaxed);
    if (d & DirtyUniform) c[2].fetch_add(1, std::memory_order_relaxed);
    if (d & DirtyImmediates) c[3].fetch_add(1, std::memory_order_relaxed);
    if (d == 0 && fmt != sDrawCache.lastDrawFmt) c[4].fetch_add(1, std::memory_order_relaxed);
    if (cleanState && lastDraw == nullptr) c[5].fetch_add(1, std::memory_order_relaxed);
    if (lastDraw != nullptr) c[6].fetch_add(1, std::memory_order_relaxed);
    c[7].fetch_add(1, std::memory_order_relaxed);
    if (d == DirtyImmediates && fmt == sDrawCache.lastDrawFmt && sDrawCache.lineMode == 0 && prim != GX_LINES &&
        prim != GX_LINESTRIP && prim != GX_POINTS) {
      if (const auto* last = gfx::get_last_draw_command<DrawData>()) {
        bool pnmtx = last->immediateData.currentPnMtx != g_gxState.currentPnMtx;
        bool invalidated = false;
        bool moved = false;
        for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
          if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
            continue;
          }
          const auto& array = g_gxState.arrays[i];
          if (array.cachedRange.size == 0) {
            invalidated = true;
          } else if (array.cachedRange.offset != last->immediateData.arrayStart[i - GX_VA_POS]) {
            moved = true;
          }
        }
        if (pnmtx) c2[0].fetch_add(1, std::memory_order_relaxed);
        if (invalidated) c2[1].fetch_add(1, std::memory_order_relaxed);
        if (moved) c2[2].fetch_add(1, std::memory_order_relaxed);
        if (!pnmtx && !invalidated && !moved) c2[3].fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  const bool canMerge = lastDraw != nullptr && lastDraw->instanceCount == 1 && lastDraw->immediateData.fade == 0 &&
                        !trace_hash::g_unmerged;
  if (may_cull(prim)) {
    // Its arrays as push_gx_draw would take them (what the replay notes as read with them).
    auto& cache = sDrawCache;
    bool floatArrays = false;
    for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
      if (g_gxState.vtxDesc[i] == GX_INDEX8 || g_gxState.vtxDesc[i] == GX_INDEX16) {
        upload_array(i, fmt);
        floatArrays |= g_gxState.arrays[i].replayType != 0xFF;
      }
    }
    if (sOwed.active) {
      // In the state the left-out draw was in, resolved as it would have been.
      const bool same = (g_gxState.dirty & ~DirtyImmediates) == 0 && !floatArrays && sOwed.fmt == fmt &&
                        line_mode_for_prim(sOwed.prim) == line_mode_for_prim(prim) &&
                        sOwed.targetLayoutKey == gfx::get_render_target_layout().key &&
                        sOwed.bindGeneration == texture::current_bind_generation();
      if (same && off_screen(fmt, vtxCount, vtxSize, streamVertices)) {
        replay::note_draw_textures();
        return;
      }
      settle_owed();
    }
    // Nothing to resolve (pipeline, textures, uniform): the draw's uniform is the cached one,
    // and leaving it out changes no state, so a draw after it merges as before. Most of them:
    // 78% of the off-screen draws on the Valuan ship's deck.
    const bool resolved = (g_gxState.dirty & ~DirtyImmediates) == 0 && !floatArrays && !sPipelineFloatArrays &&
                          cache.hasPipeline && cache.fmt == fmt && cache.lineMode == line_mode_for_prim(prim) &&
                          cache.targetLayoutKey == gfx::get_render_target_layout().key &&
                          cache.bindGeneration == texture::current_bind_generation() &&
                          (cache.uniformPending || cache.uniformRange.size != 0);
    if (resolved) {
      if (off_screen(fmt, vtxCount, vtxSize, streamVertices)) {
        replay::note_draw_textures();
        return;
      }
    } else if (!canMerge) {
      // A replay's draw whose pipeline changed: its matrices first, and if it is off screen it
      // owes the rest (sOwed). Not with float arrays (the next draw's pipeline depends on them),
      // nor where its arrays expand otherwise than the cached pipeline's.
      if (replay::replaying() && (g_gxState.dirty & DirtyPipeline) != 0 && !floatArrays && !sPipelineFloatArrays &&
          sDrawExpandMask == cache.expandMask) {
        const u32 dirty = g_gxState.dirty;
        replay::before_uniform_probe(prim, fmt, vtxCount);
        cache.uniformProj = g_gxState.proj;
        for (u32 i = 0; i < MaxPnMtx; ++i) {
          cache.uniformPos[i] = g_gxState.pnMtx[i].pos;
        }
        replay::after_uniform_probe();
        if (off_screen(fmt, vtxCount, vtxSize, streamVertices)) {
          sOwed = Owed{.active = true,
                       .dirty = dirty,
                       .prim = prim,
                       .fmt = fmt,
                       .vtxCount = vtxCount,
                       .targetLayoutKey = gfx::get_render_target_layout().key,
                       .bindGeneration = texture::current_bind_generation()};
          g_gxState.dirty = 0;
          cache.ahead = true;
          replay::note_draw_textures();
          return;
        }
      }
      // Resolved first: its uniform's matrices (a replay's) decide.
      const DrawImmediateData immediates = resolve_gx_draw(prim, fmt, vtxCount);
      if (off_screen(fmt, vtxCount, vtxSize, streamVertices)) {
        sDrawCache.ahead = true;
        replay::note_draw_textures();
        return;
      }
      const gfx::Range vertRange = gfx::push_verts(stream(), vertexBytes, 4);
      u32 numIndices = 0;
      gfx::Range idxRange;
      if (prim != GX_TRIANGLES) {
        static ByteBuffer idxBuf;
        numIndices = prepare_idx_buffer(idxBuf, prim, 0, vtxCount);
        idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), 4);
        idxBuf.clear();
      }
      emit_gx_draw(prim, fmt, vtxCount, immediates, vertRange, idxRange, numIndices);
      replay::note_draw_textures();
      return;
    }
  }
  gfx::Range vertRange = gfx::push_verts(stream(), vertexBytes, canMerge ? 0 : 4);

  // Try to merge with previous draw call
  if (canMerge) {
    u32 numIndices = 0;
    gfx::Range idxRange;
    static ByteBuffer idxBuf;
    const bool hadIndexRange = lastDraw->idxRange.size != 0;
    if (lastDraw->indexCount == 0 && prim != GX_TRIANGLES) {
      // Generate triangle index buffer for previous draw
      lastDraw->indexCount = prepare_idx_buffer(idxBuf, GX_TRIANGLES, 0, lastDraw->vtxCount);
    }
    if (lastDraw->indexCount != 0) {
      numIndices += prepare_idx_buffer(idxBuf, prim, lastDraw->vtxCount, vtxCount);
      idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), hadIndexRange ? 0 : 4);
      idxBuf.clear();
    }
    CHECK(lastDraw->vertRange.offset + lastDraw->vertRange.size == vertRange.offset,
          "Non-consecutive vertex ranges ({} < {})", lastDraw->vertRange.offset + lastDraw->vertRange.size,
          vertRange.offset);
    if (hadIndexRange) {
      CHECK(lastDraw->idxRange.offset + lastDraw->idxRange.size == idxRange.offset,
            "Non-consecutive index ranges ({} < {})", lastDraw->idxRange.offset + lastDraw->idxRange.size,
            idxRange.offset);
    }
    lastDraw->vertRange.size += vertRange.size;
    if (lastDraw->idxRange.size == 0) {
      lastDraw->idxRange = idxRange;
    } else {
      lastDraw->idxRange.size += idxRange.size;
    }
    lastDraw->vtxCount += vtxCount;
    lastDraw->indexCount += numIndices;
    gfx::detail::increment_merged_draw_count();
    replay::note_draw_textures();
    return;
  }

  handle_draw_unmerged(prim, fmt, vtxCount, vertRange);
  replay::note_draw_textures();
}

static void handle_draw(u8 cmd, ByteReader& reader) noexcept {
  const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  const auto prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
  draw_prim(prim, fmt, reader.read<u16>(), reader);
}

void handle_aurora(ByteReader& reader) noexcept {
  ZoneScoped;
  const u16 subCmd = reader.read<u16>();

  if (subCmd == GX_AURORA_LOAD_VIEWPORT_RENDER) {
    const f32 left = reader.read<f32>();
    const f32 top = reader.read<f32>();
    const f32 width = reader.read<f32>();
    const f32 height = reader.read<f32>();
    const f32 nearZ = reader.read<f32>();
    const f32 farZ = reader.read<f32>();
    set_render_viewport({
        .left = left,
        .top = top,
        .width = width,
        .height = height,
        .znear = nearZ,
        .zfar = farZ,
    });
  } else if (subCmd == GX_AURORA_LOAD_SCISSOR_RENDER) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    set_render_scissor({left, top, width, height});
  } else if (subCmd == GX_AURORA_LOAD_PROJECTION_FULL) {
    auto& proj = g_gxState.proj;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        proj[r][c] = reader.read<f32>();
      }
    }
    // Invalidate projection XF regs
    for (u32 reg = 0x20; reg <= 0x26; ++reg) {
      g_gxState.xfRegValid.reset(reg);
    }
    g_gxState.dirty |= DirtyUniform;
  } else if (subCmd >= GX_AURORA_LOAD_ARRAYBASE && subCmd <= (GX_AURORA_LOAD_ARRAYBASE | 0x0f)) {
    const u32 attrIdx = subCmd - GX_AURORA_LOAD_ARRAYBASE + GX_VA_POS;
    trace_hash::stream_pointer(reader.offset());
    const u64 arrayAddr = reader.read<u64>();
    const u32 arraySize = reader.read<u32>();
    const bool le = reader.read<u8>() == 1;

    auto& array = g_gxState.arrays[attrIdx];
    const auto newData = reinterpret_cast<void*>(arrayAddr);
    if (array.data != newData || array.size != arraySize || array.le != le) {
      if (array.le != le) {
        // Endianness is baked into the shader
        g_gxState.dirty |= DirtyPipeline;
      }
      array.data = newData;
      array.size = arraySize;
      array.le = le;
      array.cachedRange = {};
      g_gxState.dirty |= DirtyImmediates;
    }
  } else if (subCmd == GX_AURORA_LOAD_TEXOBJ) {
    const auto texMapId = reader.read<u8>();
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    trace_hash::stream_pointer(reader.offset());
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const u32 newWidth = reader.read<u32>();
    const u32 newHeight = reader.read<u32>();
    const auto newFormat = static_cast<GXTexFmt>(reader.read<u32>());
    const auto newTlut = static_cast<GXTlut>(reader.read<u32>());
    u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (reader.read<u8>() != 0) {
      newFlags |= 1u;
    } else {
      newFlags &= ~1u;
    }
    trace_hash::stream_skip(reader.offset(), 2 * sizeof(u32));
    const u32 newTexObjId = reader.read<u32>();
    const u32 newTexDataVersion = reader.read<u32>();
    if (slot.data != newData || slot.mWidth != newWidth || slot.mHeight != newHeight ||
        slot.mFormat != static_cast<u32>(newFormat) || slot.tlut != newTlut || slot.flags != newFlags ||
        slot.texObjId != newTexObjId || slot.texDataVersion != newTexDataVersion) {
      slot.data = newData;
      slot.mWidth = newWidth;
      slot.mHeight = newHeight;
      slot.mFormat = newFormat;
      slot.tlut = newTlut;
      slot.flags = newFlags;
      slot.texObjId = newTexObjId;
      slot.texDataVersion = newTexDataVersion;
      g_gxState.dirty |= DirtyTextures;
    }
    if (slot.has_data()) {
      replay::note_read(slot.data, texture::texture_source_size(slot.format(), slot.width(), slot.height(),
                                                                slot.mip_count()));
    }
  } else if (subCmd == GX_AURORA_LOAD_TLUT) {
    const auto idx = reader.read<u8>();
    CHECK(idx < MaxTluts, "invalid tlut slot {}", idx);
    auto& slot = g_gxState.loadedTluts[idx];
    trace_hash::stream_pointer(reader.offset());
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const auto newFormat = static_cast<GXTlutFmt>(reader.read<u32>());
    const u16 newNumEntries = reader.read<u16>();
    trace_hash::stream_skip(reader.offset(), 2 * sizeof(u32));
    const u32 newTlutObjId = reader.read<u32>();
    const u32 newTlutDataVersion = reader.read<u32>();
    const u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (slot.data != newData || slot.format != newFormat || slot.numEntries != newNumEntries ||
        slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion || slot.flags != newFlags) {
      if (slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion) {
        texture::invalidate_bindings();
      }
      slot.data = newData;
      slot.format = newFormat;
      slot.numEntries = newNumEntries;
      slot.tlutObjId = newTlutObjId;
      slot.tlutDataVersion = newTlutDataVersion;
      slot.flags = newFlags;
      g_gxState.dirty |= DirtyTextures;
    }
    replay::note_read(slot.data, texture::tlut_source_size(slot.numEntries));
  } else if (subCmd == GX2_SET_POLYGON_OFFSET) {
    const f32 frontOffset = reader.read<f32>();
    const f32 frontScale = reader.read<f32>();
    const f32 backOffset = reader.read<f32>();
    const f32 backScale = reader.read<f32>();
    const f32 clamp = reader.read<f32>();
    if (g_gxState.frontOffset != frontOffset || g_gxState.frontScale != frontScale ||
        g_gxState.backOffset != backOffset || g_gxState.backScale != backScale || g_gxState.clamp != clamp) {
      g_gxState.frontOffset = frontOffset;
      g_gxState.frontScale = frontScale;
      g_gxState.backOffset = backOffset;
      g_gxState.backScale = backScale;
      g_gxState.clamp = clamp;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_LOAD_COPY_SRC) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    g_gxState.texCopySrc = {left, top, width, height};
  } else if (subCmd == GX_AURORA_LOAD_COPY_DST) {
    g_gxState.texCopyDstWidth = reader.read<u32>();
    g_gxState.texCopyDstHeight = reader.read<u32>();
    g_gxState.texCopyFmt = static_cast<GXTexFmt>(reader.read<u32>());
    reader.skip(1); // mipmap is not implemented, but remains part of the command payload
    g_gxState.texCopyDstWide = true;
  } else if (subCmd == GX_AURORA_LOAD_COPY_DEST) {
    trace_hash::stream_pointer(reader.offset());
    g_gxState.texCopyDest = reinterpret_cast<const void*>(reader.read<u64>());
  } else if (subCmd == GX_AURORA_REQUEST_DEPTH_SNAPSHOT) {
    if (!replay::replaying()) {
      gfx::depth_peek::request_snapshot();
    }
  } else if (subCmd == GX_AURORA_BEGIN_OFFSCREEN) {
    const u32 width = reader.read<u32>();
    const u32 height = reader.read<u32>();
    gfx::begin_offscreen(width, height);
  } else if (subCmd == GX_AURORA_END_OFFSCREEN) {
    if (replay::replaying() && !gfx::is_offscreen()) {
      // The pass was opened outside the stream (aurora::gfx::create_pass), so the replay
      // never saw it begin: stop the replay rather than close a pass that is not open.
      replay::fail("an offscreen pass ends that the stream did not open");
      return;
    }
    gfx::end_offscreen();
  } else if (subCmd == GX_AURORA_DESTROY_TEXOBJ) {
    trace_hash::stream_skip(reader.offset(), sizeof(u32));
    const u32 id = reader.read<u32>();
    if (!replay::replaying()) { // the first decode evicted it
      evict_texture_object(id);
    }
  } else if (subCmd == GX_AURORA_DESTROY_TLUT) {
    trace_hash::stream_skip(reader.offset(), sizeof(u32));
    const u32 id = reader.read<u32>();
    if (!replay::replaying()) {
      evict_tlut_object(id);
    }
  } else if (subCmd == GX_AURORA_DESTROY_COPY_TEX) {
    trace_hash::stream_pointer(reader.offset());
    const auto* dest = reinterpret_cast<const void*>(reader.read<u64>());
    if (!replay::replaying()) {
      evict_copy_texture(dest);
    }
  } else if (subCmd == GX_AURORA_DRAW_SIZED) {
    const u8 cmd = reader.read<u8>();
    const u32 byteLen = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    if (byteLen != 0) {
      u32 vtxSize;
      if (g_gxState.lastVtxFmt == fmt) {
        vtxSize = g_gxState.lastVtxSize;
      } else {
        vtxSize = calc_vtx_size(fmt);
      }
      AURORA_ASSERT(vtxSize != 0 && byteLen % vtxSize == 0,
                    "GX_AURORA_DRAW_SIZED: {} bytes is not a whole number of size-{} vertices", byteLen, vtxSize);
      u32 vtxCount = byteLen / vtxSize;
      AURORA_ASSERT(vtxCount <= 0xFFFF, "GX_AURORA_DRAW_SIZED: too many vertices ({})", vtxCount);
      draw_prim(prim, fmt, static_cast<u16>(vtxCount), reader);
    }
  } else if (subCmd == GX_AURORA_DRAW_INDEXED) {
    ZoneScopedN("DRAW_INDEXED");
    const u8 cmd = reader.read<u8>();
    const u16 vtxCount = reader.read<u16>();
    const u32 indexCount = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    AURORA_ASSERT(prim == GX_TRIANGLES, "GX_AURORA_DRAW_INDEXED: primitive must be GX_TRIANGLES, got {}",
                  static_cast<u32>(prim));
    const size_t idxBytes = static_cast<size_t>(indexCount) * sizeof(u16);
    if (replay::posing()) {
      reader.take(idxBytes);
      const u32 size = g_gxState.lastVtxFmt == fmt ? g_gxState.lastVtxSize : calc_vtx_size(fmt);
      replay::pose_draw(prim, fmt, vtxCount, size, reader.take(static_cast<size_t>(vtxCount) * size).data());
      return;
    }
    // Index data is always host-endian; push it to the GPU buffer as-is
    const auto indexData = reader.take(idxBytes);
    const gfx::Range idxRange = gfx::push_indices(indexData.data(), indexData.size(), 4);
    u32 vtxSize;
    if (g_gxState.lastVtxFmt == fmt) {
      vtxSize = g_gxState.lastVtxSize;
    } else {
      vtxSize = calc_vtx_size(fmt);
    }
    const u32 totalVtxBytes = vtxCount * vtxSize;
    const auto vertexData = reader.take(totalVtxBytes);
    if (trace_2d::enabled() && !replay::replaying())
      UNLIKELY { trace_2d::draw(prim, fmt, vtxCount, vtxSize, vertexData.data()); }
    const u8* vertices = replay::vertices(prim, fmt, vtxCount, vtxSize, vertexData.data());
    const gfx::Range vertRange = gfx::push_verts(vertices, vertexData.size(), 4);
    note_glow_stack();
    if (indexCount != 0) {
      push_gx_draw(prim, fmt, vtxCount, vertRange, idxRange, indexCount);
    }
    replay::note_draw_textures();
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_PUSH) {
    auto label = reader.read_string();
    gfx::push_debug_group(std::move(label));
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_POP) {
    pop_debug_group();
  } else if (subCmd == GX_AURORA_DEBUG_MARKER_INSERT) {
    auto label = reader.read_string();
    gfx::insert_debug_marker(std::move(label));
  } else if (subCmd == GX_AURORA_REPLAY_VIEW) {
    std::array<f32, 12> view{};
    const bool has = reader.read<u8>() != 0;
    if (has) {
      for (auto& v : view) {
        v = reader.read<f32>();
      }
    }
    replay::on_view(has ? view.data() : nullptr);
  } else if (subCmd == GX_AURORA_REPLAY_TASK) {
    trace_hash::stream_pointer(reader.offset());
    replay::on_task(reader.read<u64>());
  } else if (subCmd == GX_AURORA_REPLAY_ITEM) {
    const u32 item = reader.read<u32>();
    std::array<f32, 12> matrix{};
    const bool has = reader.read<u8>() != 0;
    if (has) {
      for (auto& v : matrix) {
        v = reader.read<f32>();
      }
    }
    replay::on_item(item, has ? matrix.data() : nullptr);
  } else if (subCmd == GX_AURORA_REPLAY_PART) {
    trace_hash::stream_pointer(reader.offset());
    const u64 part = reader.read<u64>();
    replay::on_part(part, reader.read<u32>());
  } else if (subCmd == GX_AURORA_REPLAY_POSE) {
    const u8 what = reader.read<u8>();
    if (what == AURORA_REPLAY_POSE_WITH) {
      replay::on_pose_with(reader.read<u32>());
    } else {
      replay::on_pose(what);
    }
  } else if (subCmd == GX_AURORA_REPLAY_FACING) {
    const u8 facing = reader.read<u8>();
    std::array<f32, 3> pivot{};
    for (auto& v : pivot) {
      v = reader.read<f32>();
    }
    replay::on_facing(facing, pivot.data());
  } else if (subCmd == GX_AURORA_REPLAY_NAME) {
    // Left out of the stream's hash whole, opcode and all: it is no part of what the game drew.
    constexpr size_t opcode = sizeof(u8) + sizeof(u16);
    trace_hash::stream_skip(reader.offset() - opcode, opcode + sizeof(u64) + sizeof(u32));
    const u64 name = reader.read<u64>();
    replay::on_name(name, reader.read<u32>());
  } else if (subCmd == GX_AURORA_BREAK_PASS) {
    gfx::break_efb_pass();
  } else if (subCmd == GX_AURORA_SET_BACKDROP_HINT) {
    const bool backdrop = reader.read<u8>() != 0;
    if (g_gxState.backdropHint != backdrop) {
      g_gxState.backdropHint = backdrop;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_SET_DISSOLVE) {
    // A value that isn't above 0 is none, whatever its bits.
    const f32 share = std::min(reader.read<f32>(), 1.f);
    const u32 dissolve = share > 0.f ? std::bit_cast<u32>(share) : 0;
    if (g_gxState.dissolve != dissolve) {
      g_gxState.dirty |= DirtyImmediates;
      if ((g_gxState.dissolve != 0) != (dissolve != 0)) {
        g_gxState.dirty |= DirtyPipeline;
      }
      g_gxState.dissolve = dissolve;
    }
  }

  else {
    Log.error("Unknown Aurora subcommand: {:04X}", subCmd);
  }
}

void clear_draw_cache() noexcept {
  settle_owed();
  sPipelineMemoCount = 0;
  sDrawCache.bindGeneration = 0;
  sDrawCache.uniformRange = {};
  sDrawCache.uniformPending = false;
  sDrawCache.fogRange = {};
  sDrawCache.hasFogRange = false;
}

namespace {
std::array<DrawCache, 3> sSavedDrawCache; // a kept tick's start and end, and a frame a replay is drawn into
} // namespace

void set_merge_small_draws(bool enabled) noexcept { sMergeSmallDrawsSetting.store(enabled, std::memory_order_relaxed); }

void forget_array_uploads() noexcept {
  sMergeSmallDraws = sMergeSmallDrawsSetting.load(std::memory_order_relaxed);
  for (auto& upload : sArrayUploads) {
    upload.range = {};
  }
}

void save_draw_cache(int slot) noexcept {
  settle_owed();
  auto& saved = sSavedDrawCache[slot];
  saved = sDrawCache;
  // As clear_draw_cache leaves it between frames: nothing points into a frame's buffers.
  saved.bindGeneration = 0;
  saved.uniformRange = {};
  saved.uniformPending = false;
  saved.fogRange = {};
  saved.hasFogRange = false;
}

void restore_draw_cache(int slot) noexcept {
  sOwed.active = false;
  sDrawCache = sSavedDrawCache[slot];
  if (sDrawCache.hasPipeline) {
    gfx::note_pipeline_use(sDrawCache.pipelineRef); // the first draw may take it without looking it up
  }
}

} // namespace aurora::gx::fifo

void aurora_gx_merge_small_draws(bool enabled) { aurora::gx::fifo::set_merge_small_draws(enabled); }
