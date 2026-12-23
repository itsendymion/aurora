// The pairing of the rows of a surface drawn a row at a time (lib/gx/replay.cpp, match_draws). Each
// scene is also paired with sheets=0, as it was until 2026-12-22, where it must go wrong: a scene
// that is right either way does not test the rule.
#include "../lib/gx/replay.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <ostream>
#include <vector>

namespace {
using aurora::gx::replay::testing::pair_rows;
using aurora::gx::replay::testing::Row;

// A surface of `rows` rows of 32 squares, each a strip of 66 vertices to and fro between its two
// edges. `at` places a corner: the column (0 to 32) and the edge (0 to rows).
std::vector<Row> surface(int rows, const std::function<std::array<float, 3>(int, int)>& at) {
  std::vector<Row> found(rows);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c <= 32; ++c) {
      found[r].push_back(at(c, r));
      found[r].push_back(at(c, r + 1));
    }
  }
  return found;
}

struct Count {
  int own = 0;   // rows paired with themselves
  int other = 0; // ... with another row
  int alone = 0; // ... with none: drawn as the tick has it
  bool operator==(const Count&) const = default;
};
void PrintTo(const Count& c, std::ostream* os) {
  *os << c.own << " with themselves, " << c.other << " with another, " << c.alone << " alone";
}
// `on`: how many rows on a row was the tick before.
Count count(const std::vector<Row>& before, const std::vector<Row>& now, bool sheets, int on = 0) {
  const auto pairs = pair_rows(before, now, sheets);
  Count found;
  for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
    ++(pairs[i] < 0 ? found.alone : pairs[i] == i + on ? found.own : found.other);
  }
  return found;
}

// The picture a battle starts with, bent toward the camera: 24 rows 20 units apart, their depth
// growing with the square of their height (the opening's first battle, ticks 8856 to 8859).
std::vector<Row> bent(float bend, float depth) {
  return surface(24, [=](int c, int e) {
    const float y = static_cast<float>(e) * 20.f - 240.f;
    return std::array{static_cast<float>(c) * 20.f - 320.f, y, bend * y * y + depth};
  });
}

TEST(ReplaySheets, ABendingPicturesRowsPairWithThemselves) {
  const std::vector<std::vector<Row>> ticks{bent(0.00222f, -460.5f), bent(0.00444f, -356.8f), bent(0.00667f, -253.f)};
  for (size_t k = 1; k < ticks.size(); ++k) {
    EXPECT_EQ(count(ticks[k - 1], ticks[k], true), (Count{24, 0, 0}));
    EXPECT_GT(count(ticks[k - 1], ticks[k], false).other, 12);
  }
}

// Its middle near its last place and its edges too far off: drawn as the tick has it, every row.
TEST(ReplaySheets, ASurfaceThatJumpedIsNotTorn) {
  const auto before = bent(0.00222f, -460.5f);
  const auto now = bent(0.0111f, -420.f);
  EXPECT_EQ(count(before, now, true), (Count{0, 0, 24}));
  EXPECT_LT(count(before, now, false).alone, 24);
}

// A sea whose rows step along under the camera: a row in its place is the next of the tick before,
// but for its waves.
TEST(ReplaySheets, AGridThatStepsAlongIsLeftToTheRuns) {
  const auto sea = [](int step) {
    return surface(16, [=](int c, int e) {
      const float x = static_cast<float>(c) * 100.f - 1600.f;
      const float z = static_cast<float>(e + step) * -100.f - 500.f;
      return std::array{x, -200.f + 3.f * std::sin(x * 0.01f + z * 0.02f + static_cast<float>(step)), z};
    });
  };
  const auto found = count(sea(0), sea(1), true, 1);
  EXPECT_EQ(found, count(sea(0), sea(1), false, 1));
  EXPECT_EQ(found.own, 15);
}

// A wheel of alike wedges, each sharing an edge with the next and the last with the first, turned by
// `turn` wedges.
std::vector<Row> wheel(int wedges, float turn) {
  return surface(wedges, [=](int c, int e) {
    const float a = (static_cast<float>(e) + turn) * 6.2831853f / static_cast<float>(wedges);
    const float r = 20.f + static_cast<float>(c) * 10.f;
    return std::array{r * std::cos(a), r * std::sin(a), -500.f};
  });
}

// However far it turns, a wedge never gets a neighbour's last place that it would not get without the
// rule: where a turn by whole wedges fits as well as the order does, the runs decide as before.
TEST(ReplaySheets, AWheelThatTurnsNeverPairsWorse) {
  for (const int wedges : {6, 12, 24}) {
    for (const float turn : {0.1f, 0.25f, 0.4f, 0.6f, 0.75f, 0.9f, 1.f, 1.1f, 1.5f, 2.f, 2.5f, 3.f}) {
      SCOPED_TRACE(testing::Message() << wedges << " wedges turned by " << turn);
      const auto with = count(wheel(wedges, 0.f), wheel(wedges, turn), true);
      const auto without = count(wheel(wedges, 0.f), wheel(wedges, turn), false);
      EXPECT_LE(with.other, without.other);
      if (turn > 0.5f) {
        EXPECT_EQ(with, without);
      }
    }
  }
}

// A flat grid slid along its rows by part of one, up to a few: from half a row on, nothing tells a row
// that slid from the next one stepping in, so it pairs as it would without the rule.
TEST(ReplaySheets, AGridThatSlidesPairsAsBeforeWhenUnclear) {
  const auto grid = [](float slid) {
    return surface(16, [=](int c, int e) {
      return std::array{static_cast<float>(c) * 20.f - 320.f, (static_cast<float>(e) + slid) * 20.f, -600.f};
    });
  };
  for (const float slid : {0.1f, 0.25f, 0.4f, 0.5f, 0.6f, 0.75f, 0.9f, 1.f, 1.1f, 1.5f, 2.f, 3.f, 6.f}) {
    SCOPED_TRACE(testing::Message() << "slid by " << slid);
    const auto with = count(grid(0.f), grid(slid), true);
    const auto without = count(grid(0.f), grid(slid), false);
    EXPECT_LE(with.other, without.other);
    if (slid >= 0.5f) {
      EXPECT_EQ(with, without);
    }
  }
}
} // namespace
