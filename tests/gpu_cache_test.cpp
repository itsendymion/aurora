#include "io.hpp"
#include "webgpu/gpu.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <filesystem>
#include <string>

namespace aurora {
AuroraConfig g_config{};
void log_internal(AuroraLogLevel, const char*, const char*, unsigned int) noexcept {}
} // namespace aurora

namespace aurora::webgpu {
void cache_shutdown();

namespace {

class GpuCacheTest : public testing::Test {
protected:
  void SetUp() override {
    static std::atomic_uint64_t counter{0};
    m_directory = std::filesystem::temp_directory_path() /
                  ("aurora-gpu-cache-test-" +
                   std::to_string(testing::UnitTest::GetInstance()->random_seed()) + "-" + std::to_string(++counter));
    std::filesystem::remove_all(m_directory);
    std::filesystem::create_directories(m_directory);
    m_path = io::fs_path_to_string(m_directory);
    g_config.cachePath = m_path.c_str();
  }

  void TearDown() override {
    cache_shutdown();
    g_config.cachePath = nullptr;
    std::filesystem::remove_all(m_directory);
  }

  // A pipeline the launch needs: true when the cache had it, stored when not.
  static bool use(const std::string& key) {
    std::array<char, 4> value{};
    if (load_from_cache(key.data(), key.size(), value.data(), value.size(), nullptr) == value.size()) {
      return true;
    }
    store_to_cache(key.data(), key.size(), "data", value.size(), nullptr);
    return false;
  }

  std::filesystem::path m_directory;
  std::string m_path;
};

// The launcher's layout empties the queue first, then the game's layout rebuilds every pipeline.
TEST_F(GpuCacheTest, KeepsWhatTheLaunchUsesAfterTheFirstPrune) {
  for (int launch = 0; launch < 100; ++launch) {
    EXPECT_EQ(use("launcher"), launch > 0) << launch;
    cache_prune();
    EXPECT_EQ(use("game"), launch > 0) << launch;
    cache_prune();
    cache_shutdown();
  }
}

TEST_F(GpuCacheTest, PrunesWhatManyLaunchesLeftUnused) {
  use("old");
  use("current");
  cache_prune();
  cache_shutdown();
  for (int launch = 0; launch < 30; ++launch) {
    use("current");
    cache_prune();
    cache_shutdown();
  }
  EXPECT_TRUE(use("old")); // 30 launches away: still there
  cache_prune();
  cache_shutdown();
  for (int launch = 0; launch < 31; ++launch) {
    use("current");
    cache_prune();
    cache_shutdown();
  }
  EXPECT_FALSE(use("old"));
  EXPECT_TRUE(use("current"));
}

// A launch that ends before its queue empties records nothing; its entries still get their turn.
TEST_F(GpuCacheTest, KeepsEntriesOfAnInterruptedLaunch) {
  use("interrupted");
  cache_shutdown();
  use("current");
  cache_prune();
  cache_shutdown();
  EXPECT_TRUE(use("interrupted"));
}

} // namespace
} // namespace aurora::webgpu
