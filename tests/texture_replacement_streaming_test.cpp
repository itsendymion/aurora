#include "gfx/dds_io.hpp"
#include "gfx/texture_replacement.hpp"

#include <aurora/texture.hpp>
#include <dolphin/gx.h>
#include <fmt/format.h>
#include <gtest/gtest.h>
#include <xxhash.h>

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <string>
#include <vector>

namespace aurora::gfx::texture_replacement {
namespace {
using namespace std::chrono_literals;

constexpr const char* VirtualPathA = "tex1_4x4_0000000000000001_6.dds";
constexpr const char* VirtualPathB = "tex1_4x4_0000000000000002_6.dds";
constexpr const char* VirtualPngPath = "tex1_4x4_0000000000000001_6.png";

struct BlockingSource {
  std::mutex mutex;
  std::condition_variable cv;
  bool entered = false;
  bool release = false;
  std::atomic<uint32_t> reads = 0;

  static bool read(void* userData, const char*, std::vector<uint8_t>&) {
    auto& source = *static_cast<BlockingSource*>(userData);
    ++source.reads;
    std::unique_lock lock{source.mutex};
    source.entered = true;
    source.cv.notify_all();
    source.cv.wait(lock, [&] { return source.release; });
    return false;
  }
};

struct RecordingSource {
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<std::string> paths;

  static bool read(void* userData, const char* path, std::vector<uint8_t>&) {
    auto& source = *static_cast<RecordingSource*>(userData);
    {
      std::lock_guard lock{source.mutex};
      source.paths.emplace_back(path);
    }
    source.cv.notify_all();
    return false;
  }
};

class ReplacementStreamingTest : public ::testing::Test {
protected:
  void SetUp() override {
    shutdown();
    testing::set_worker_count(1);
  }

  void TearDown() override { shutdown(); }
};

TEST_F(ReplacementStreamingTest, UnregisterWaitsForInFlightVirtualRead) {
  BlockingSource source;
  const auto registration =
      texture::register_virtual_replacement(VirtualPathA, {.read = &BlockingSource::read, .userData = &source});
  ASSERT_NE(registration.id, 0u);
  {
    std::unique_lock lock{source.mutex};
    ASSERT_TRUE(source.cv.wait_for(lock, 2s, [&] { return source.entered; }));
  }

  auto unregister = std::async(std::launch::async, [&] { texture::unregister_replacement(registration); });
  EXPECT_EQ(unregister.wait_for(50ms), std::future_status::timeout);
  {
    std::lock_guard lock{source.mutex};
    source.release = true;
  }
  source.cv.notify_all();

  EXPECT_EQ(unregister.wait_for(2s), std::future_status::ready);
  EXPECT_EQ(source.reads.load(), 1u);
}

TEST_F(ReplacementStreamingTest, CancelledQueuedVirtualJobNeverReads) {
  RecordingSource source;
  testing::set_workers_paused(true);
  const auto registration =
      texture::register_virtual_replacement(VirtualPathA, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(registration.id, 0u);

  texture::unregister_replacement(registration);
  testing::set_workers_paused(false);
  shutdown();

  EXPECT_TRUE(source.paths.empty());
}

TEST_F(ReplacementStreamingTest, HighPriorityFullLoadRunsBeforeThumbnailQueue) {
  RecordingSource source;
  testing::set_workers_paused(true);
  const auto low =
      texture::register_virtual_replacement(VirtualPathA, {.read = &RecordingSource::read, .userData = &source});
  const auto high =
      texture::register_virtual_replacement(VirtualPathB, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(low.id, 0u);
  ASSERT_NE(high.id, 0u);

  GXTexObj_ obj{};
  const auto key = std::get<texture::TextureSourceKey>(high.key);
  ASSERT_TRUE(find_source_replacement(obj, key).has_value());
  testing::set_workers_paused(false);
  {
    std::unique_lock lock{source.mutex};
    ASSERT_TRUE(source.cv.wait_for(lock, 2s, [&] { return !source.paths.empty(); }));
    EXPECT_EQ(source.paths.front(), VirtualPathB);
  }
  const std::array registrations{low, high};
  texture::unregister_replacements(registrations);
}

TEST_F(ReplacementStreamingTest, StaleFailureDoesNotPoisonNewRegistration) {
  RecordingSource source;
  testing::set_workers_paused(true);
  const auto oldRegistration =
      texture::register_virtual_replacement(VirtualPngPath, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(oldRegistration.id, 0u);
  GXTexObj_ obj{};
  const auto key = std::get<texture::TextureSourceKey>(oldRegistration.key);
  ASSERT_TRUE(find_source_replacement(obj, key).has_value());
  testing::set_workers_paused(false);
  ASSERT_TRUE(testing::wait_for_completions(oldRegistration.id, 1, 2000));
  texture::unregister_replacement(oldRegistration);

  testing::set_workers_paused(true);
  const auto newRegistration =
      texture::register_virtual_replacement(VirtualPngPath, {.read = &RecordingSource::read, .userData = &source});
  process_streaming();

  ASSERT_TRUE(find_source_replacement(obj, key).has_value());
  testing::set_workers_paused(false);
  EXPECT_TRUE(testing::wait_for_completions(newRegistration.id, 1, 2000));
  texture::unregister_replacement(newRegistration);
}

TEST_F(ReplacementStreamingTest, PrefetchQueuesALoadBeforeAnyBind) {
  RecordingSource source;
  testing::set_workers_paused(true);
  const auto registration =
      texture::register_virtual_replacement(VirtualPngPath, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(registration.id, 0u);
  const auto key = std::get<texture::TextureSourceKey>(registration.key);

  // Nothing is registered under another key; nothing loads before a bind or a prefetch.
  auto other = key;
  other.textureHash = 3;
  EXPECT_FALSE(texture::prefetch_replacement(other));
  EXPECT_TRUE(source.paths.empty());

  EXPECT_TRUE(texture::prefetch_replacement(key));
  testing::set_workers_paused(false);
  {
    std::unique_lock lock{source.mutex};
    ASSERT_TRUE(source.cv.wait_for(lock, 2s, [&] { return !source.paths.empty(); }));
    EXPECT_EQ(source.paths.front(), VirtualPngPath);
  }
  texture::unregister_replacement(registration);
}

TEST_F(ReplacementStreamingTest, NotLoadedWithoutAReplacement) {
  std::array<uint8_t, 64> data{};
  GXTexObj_ obj{};
  obj.data = data.data();
  EXPECT_FALSE(replacement_loaded(obj, nullptr));

  // Registered under another key: still none for this texture, and asking loads nothing.
  RecordingSource source;
  testing::set_workers_paused(true);
  const auto registration =
      texture::register_virtual_replacement(VirtualPngPath, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(registration.id, 0u);
  EXPECT_FALSE(replacement_loaded(obj, nullptr));
  testing::set_workers_paused(false);
  shutdown();
  EXPECT_TRUE(source.paths.empty());
}

template <typename T>
void write_u32(std::vector<uint8_t>& bytes, size_t offset, T value) {
  const uint32_t word = static_cast<uint32_t>(value);
  std::memcpy(bytes.data() + offset, &word, sizeof(word));
}

// A 16x8 C4 texture is 64 bytes: such a name hashes the 32-byte palette and the first half of the texels.
TEST_F(ReplacementStreamingTest, MatchesANameThatHashesThePaletteWithTheTexels) {
  std::array<uint8_t, 64> texels{};
  std::array<uint8_t, 32> palette{};
  for (size_t i = 0; i < texels.size(); ++i) {
    texels[i] = static_cast<uint8_t>(i * 7 + 1);
  }
  for (size_t i = 0; i < palette.size(); ++i) {
    palette[i] = static_cast<uint8_t>(0x80 + i);
  }
  std::array<uint8_t, 64> image{};
  std::copy(palette.begin(), palette.end(), image.begin());
  std::copy_n(texels.begin(), 32, image.begin() + 32);

  GXTexObj_ obj{};
  GXInitTexObjCI(reinterpret_cast<GXTexObj*>(&obj), texels.data(), 16, 8, GX_TF_C4, GX_CLAMP, GX_CLAMP, GX_FALSE,
                 GX_TLUT0);
  GXTlutObj_ tlut{};
  GXInitTlutObj(reinterpret_cast<GXTlutObj*>(&tlut), palette.data(), GX_TL_RGB5A3, 16);

  RecordingSource source;
  testing::set_workers_paused(true);
  EXPECT_FALSE(has_replacement(obj, tlut));

  const auto name = fmt::format("tex1_16x8_m_{:016x}_8.dds", XXH64(image.data(), image.size(), 0));
  const auto prefixed =
      texture::register_virtual_replacement(name, {.read = &RecordingSource::read, .userData = &source});
  ASSERT_NE(prefixed.id, 0u);
  EXPECT_TRUE(has_replacement(obj, tlut));

  // Another palette is another texture.
  auto otherPalette = palette;
  otherPalette[3] ^= 0xff;
  GXTlutObj_ otherTlut{};
  GXInitTlutObj(reinterpret_cast<GXTlutObj*>(&otherTlut), otherPalette.data(), GX_TL_RGB5A3, 16);
  EXPECT_FALSE(has_replacement(obj, otherTlut));

  // A name with the right hashes goes first.
  const texture::TextureSourceKey rightKey{
      .textureHash = XXH64(texels.data(), texels.size(), 0),
      .tlutHash = XXH64(palette.data(), palette.size(), 0),
      .width = 16,
      .height = 8,
      .format = GX_TF_C4,
      .hasTlut = true,
  };
  const auto viaPrefixed = find_source_replacement(obj, rightKey, &tlut);
  ASSERT_TRUE(viaPrefixed.has_value());
  EXPECT_EQ(viaPrefixed->id, prefixed.id);
  EXPECT_FALSE(find_source_replacement(obj, rightKey).has_value());
  const auto rightName = fmt::format("tex1_16x8_{:016x}_{:016x}_8.dds", rightKey.textureHash, rightKey.tlutHash);
  const auto right =
      texture::register_virtual_replacement(rightName, {.read = &RecordingSource::read, .userData = &source});
  const auto viaRight = find_source_replacement(obj, rightKey, &tlut);
  ASSERT_TRUE(viaRight.has_value());
  EXPECT_EQ(viaRight->id, right.id);

  const std::array registrations{prefixed, right};
  texture::unregister_replacements(registrations);
}

TEST(ReplacementNameTest, TakesTheArbMarkWithAPaletteHash) {
  const auto key = texture::parse_replacement_filename("tex1_64x32_m_00000000000000ab_00000000000000cd_8_arb.dds");
  ASSERT_TRUE(key.has_value());
  EXPECT_EQ(key->textureHash, 0xabu);
  EXPECT_EQ(key->tlutHash, 0xcdu);
  EXPECT_EQ(key->format, 8u);
  EXPECT_TRUE(key->hasTlut);

  const auto plain = texture::parse_replacement_filename("tex1_64x32_00000000000000ab_14_arb.dds");
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(plain->format, 14u);
  EXPECT_FALSE(plain->hasTlut);
}

TEST(DdsMipTailTest, SlicesTheSameTailAsFullDecode) {
  std::vector<uint8_t> base(8 * 8 * 4);
  auto encoded = dds::encode_rgba8_dds(8, 8, base);
  std::vector<uint8_t> bytes(encoded.data(), encoded.data() + encoded.size());
  bytes.resize(128 + (8 * 8 + 4 * 4 + 2 * 2 + 1) * 4);
  for (size_t i = 128; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i);
  }
  write_u32(bytes, 8, 0x1u | 0x2u | 0x4u | 0x8u | 0x1000u | 0x20000u);
  write_u32(bytes, 28, 4u);
  write_u32(bytes, 108, 0x1000u | 0x8u | 0x400000u);

  const auto full = dds::parse_dds_bytes({bytes.data(), bytes.size()});
  const auto tail = dds::parse_dds_mip_tail({bytes.data(), bytes.size()}, 2);
  const auto path =
      std::filesystem::temp_directory_path() /
      ("aurora-dds-tail-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".dds");
  {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  const auto fileTail = dds::load_dds_mip_tail(path, 2);
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  ASSERT_TRUE(full.has_value());
  ASSERT_TRUE(tail.has_value());
  ASSERT_TRUE(fileTail.has_value());
  EXPECT_FALSE(tail->includesBase);
  EXPECT_EQ(tail->texture.width, 2u);
  EXPECT_EQ(tail->texture.height, 2u);
  EXPECT_EQ(tail->texture.mips, 2u);
  ASSERT_EQ(tail->texture.data.size(), 20u);
  EXPECT_TRUE(std::equal(tail->texture.data.data(), tail->texture.data.data() + tail->texture.data.size(),
                         full->data.data() + full->data.size() - 20));
  ASSERT_EQ(fileTail->texture.data.size(), tail->texture.data.size());
  EXPECT_TRUE(std::equal(fileTail->texture.data.data(), fileTail->texture.data.data() + fileTail->texture.data.size(),
                         tail->texture.data.data()));
}

TEST(DdsMipTailTest, RejectsMiplessLargeTextureButKeepsSmallWholeTexture) {
  std::vector<uint8_t> largePixels(128 * 128 * 4);
  const auto large = dds::encode_rgba8_dds(128, 128, largePixels);
  EXPECT_FALSE(dds::parse_dds_mip_tail(large, 64).has_value());

  std::vector<uint8_t> smallPixels(32 * 16 * 4);
  const auto small = dds::encode_rgba8_dds(32, 16, smallPixels);
  const auto tail = dds::parse_dds_mip_tail(small, 64);
  ASSERT_TRUE(tail.has_value());
  EXPECT_TRUE(tail->includesBase);
  ASSERT_EQ(tail->texture.data.size(), smallPixels.size());
  EXPECT_TRUE(
      std::equal(tail->texture.data.data(), tail->texture.data.data() + tail->texture.data.size(), smallPixels.data()));
}
} // namespace
} // namespace aurora::gfx::texture_replacement
