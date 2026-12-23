// The pairs frame replay gives draws the game named (aurora_replay_name, lib/gx/replay.cpp match_draws).
// Scenes are ones the game showed; each fault is also paired without names, where it must go wrong.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "gx/replay.hpp"

namespace {
using aurora::gx::replay::testing::Draw;
using aurora::gx::replay::testing::pair_draws;

// Six solid things far from the rest, to start the runs.
std::vector<Draw> scenery() {
  std::vector<Draw> draws;
  for (int i = 0; i < 6; ++i) {
    draws.push_back({{static_cast<float>(i) * 40.f - 100.f, -60.f, -300.f}, 15.f, 100u + static_cast<u64>(i)});
  }
  return draws;
}

// Rings on one centre, the newest first: the ring born at tick `born` is `size` less 4 for each tick since.
constexpr float Size = 120.f;
std::vector<Draw> rings(int tick, const std::vector<int>& born, u64 life = 1) {
  auto draws = scenery();
  for (const int b : born) {
    const float r = Size - 4.f * static_cast<float>(tick - b);
    draws.push_back({{0.f, 10.f, -260.f}, r, 1, true, (static_cast<u64>(b) + 1000) * 100 + life});
  }
  return draws;
}

// How many of this tick's named draws have a pair that is neither their own nor none when they are new.
int wrong(const std::vector<Draw>& before, const std::vector<Draw>& now, bool names = true) {
  const auto pairs = pair_draws(before, now, names);
  int count = 0;
  for (size_t i = 0; i < now.size(); ++i) {
    s32 own = -1;
    for (size_t j = 0; j < before.size(); ++j) {
      if (now[i].name != 0 && before[j].name == now[i].name && before[j].part == now[i].part) {
        own = static_cast<s32>(j);
      }
    }
    count += now[i].name != 0 && pairs[i] != own;
  }
  return count;
}

// The MoonStone Cannon's rings (session 37, tick 43698): one more comes in at the front.
TEST(ReplayNames, ARingThatComesInLeavesTheRest) {
  const auto before = rings(20, {15, 10, 5, 0});
  const auto now = rings(21, {20, 15, 10, 5, 0});
  EXPECT_EQ(wrong(before, now), 0);
  EXPECT_GT(wrong(before, now, false), 0);
}

// Pyri's fireball (session 37, tick 4987): one goes from the middle.
TEST(ReplayNames, ARingThatGoesLeavesTheRest) {
  const auto before = rings(20, {15, 10, 5, 0});
  EXPECT_EQ(wrong(before, rings(21, {15, 5, 0})), 0);
  EXPECT_EQ(wrong(before, rings(21, {10, 5, 0})), 0);
  EXPECT_EQ(wrong(before, rings(21, {15, 10, 5})), 0);
  EXPECT_GT(wrong(before, rings(21, {10, 5, 0}), false) + wrong(before, rings(21, {15, 5, 0}), false), 0);
}

// A puff of the opening's smoke whose place in memory another emitter's puff took over (tick 4606), and a
// finished one started again in place: the same thing by address, another life, so another name.
TEST(ReplayNames, ANewLifeInAnOldPlaceIsNew) {
  auto before = scenery();
  auto now = scenery();
  before.push_back({{0.f, 0.f, -260.f}, 20.f, 1, true, 0x6C4801});
  now.push_back({{9.f, 4.f, -260.f}, 19.f, 1, true, 0x6C4802});
  EXPECT_EQ(pair_draws(before, now).back(), -1);
  EXPECT_EQ(pair_draws(before, now, false).back(), 6);
}

// The cannon's glow (session 37, tick 43745): eight alike wedges of one model round one centre, turned 40
// degrees, so each lies where its neighbour was.
std::vector<Draw> wheel(float turn, u64 name) {
  auto draws = scenery();
  for (int w = 0; w < 8; ++w) {
    const auto at = [&](float r, float along) {
      const float a = turn + (static_cast<float>(w) + along) * 0.7854f;
      return std::array{r * std::cos(a), r * std::sin(a), -200.f};
    };
    Draw d{{}, 40.f, 1, true, name, static_cast<u32>(w)};
    d.corners = {at(5.f, 0.f), at(80.f, 0.f), at(5.f, 1.f), at(80.f, 1.f)};
    for (int c = 0; c < 3; ++c) {
      d.at[c] = (d.corners[0][c] + d.corners[1][c] + d.corners[2][c] + d.corners[3][c]) / 4.f;
    }
    draws.push_back(d);
  }
  return draws;
}
TEST(ReplayNames, AWheelOfWedgesTurnsWhole) {
  const auto pairs = pair_draws(wheel(0.f, 7), wheel(0.698f, 7));
  for (size_t i = 6; i < pairs.size(); ++i) {
    EXPECT_EQ(pairs[i], static_cast<s32>(i));
  }
}

// A blade's trail that whips round (the sirens route, tick 17889): its pieces are filed apart and come in any
// order, and the tip goes further in the tick than a jump may. It goes with the rest.
TEST(ReplayNames, ATrailBlendsWhole) {
  const auto trail = [](float step, bool backwards) {
    std::vector<Draw> pieces;
    for (int k = 0; k < 10; ++k) {
      const auto far = static_cast<float>(k);
      pieces.push_back({{far * 8.f, step * far * far, -120.f}, 6.f, 1, true, 7, static_cast<u32>(k)});
    }
    if (backwards) {
      std::reverse(pieces.begin(), pieces.end());
    }
    auto draws = scenery();
    draws.insert(draws.end(), pieces.begin(), pieces.end());
    return draws;
  };
  EXPECT_EQ(wrong(trail(0.f, false), trail(1.5f, true)), 0);
  // One that all jumped is drawn where the tick has it, whole.
  auto jumped = trail(0.f, false);
  for (size_t i = 6; i < jumped.size(); ++i) {
    jumped[i].at[1] += 900.f;
  }
  const auto pairs = pair_draws(trail(0.f, false), jumped);
  EXPECT_EQ(std::count(pairs.begin() + 6, pairs.end(), -1), 10);
}

// Two sirens that pass each other in depth, and so in the order drawn.
TEST(ReplayNames, TwoSirensThatChangePlaces) {
  const auto siren = [](float x, u64 name) { return Draw{{x, 0.f, -200.f}, 30.f, 1, true, name}; };
  auto before = scenery();
  before.push_back(siren(0.f, 1));
  before.push_back(siren(45.f, 2));
  auto now = scenery();
  now.push_back(siren(41.f, 2));
  now.push_back(siren(-4.f, 1));
  EXPECT_EQ(wrong(before, now), 0);
}

// One name said for two things, in either tick, or a thing with another number of pieces: no name at all.
TEST(ReplayNames, AClashOrAChangedThingPairsAsUnnamed) {
  const auto plain = [](std::vector<Draw> draws) {
    for (auto& d : draws) {
      d.name = 0;
    }
    return draws;
  };
  auto before = rings(20, {15, 10, 5});
  auto now = rings(21, {15, 10, 5});
  now[7].name = now[6].name;
  before[7].name = before[6].name;
  EXPECT_EQ(pair_draws(before, now), pair_draws(plain(before), plain(now)));
  before = wheel(0.f, 7);
  now = wheel(0.1f, 7);
  now.pop_back();
  EXPECT_EQ(pair_draws(before, now), pair_draws(plain(before), plain(now)));
}

// A camera cut is found by how many pairs went too far, and shows the tick as it is. Names must not hide one: the
// same things on both sides of the cut pair by name whatever the distance, or not at all, and count as before.
TEST(ReplayNames, ACutIsACutWithNames) {
  const auto scene = [](float x) {
    auto draws = scenery();
    for (auto& d : draws) {
      d.at[0] += x;
    }
    for (int k = 0; k < 8; ++k) {
      draws.push_back({{x + static_cast<float>(k) * 45.f, 0.f, -200.f}, 30.f, 1, true, 1u + static_cast<u64>(k)});
    }
    return draws;
  };
  using aurora::gx::replay::testing::Moved;
  for (const float x : {4.f, 900.f}) {
    Moved with;
    Moved without;
    pair_draws(scene(0.f), scene(x), true, &with);
    pair_draws(scene(0.f), scene(x), false, &without);
    EXPECT_EQ(with.near, without.near) << x;
    EXPECT_EQ(with.far, without.far) << x;
    EXPECT_GT(x > 100.f ? with.far : with.near, 0u) << x;
    EXPECT_EQ(x > 100.f ? with.near : with.far, 0u) << x;
  }
}

// Naming some draws changes no other's pair: a soldier's pieces between two lights (session 37's rule before
// this one tore them when the lights were taken out of the runs; the sirens route, tick 17512).
TEST(ReplayNames, TheUnnamedKeepTheirPairs) {
  const auto scene = [](float x, bool named) {
    auto draws = scenery();
    for (int k = 0; k < 12; ++k) {
      const bool light = k % 4 == 1;
      Draw d{{x + static_cast<float>(k) * 6.f, 0.f, -150.f}, 8.f, light ? 2u : 3u, light};
      if (light && named) {
        d.name = 50u + static_cast<u64>(k);
      }
      draws.push_back(d);
    }
    return draws;
  };
  const auto with = pair_draws(scene(0.f, true), scene(5.f, true));
  const auto without = pair_draws(scene(0.f, true), scene(5.f, true), false);
  const auto now = scene(5.f, true);
  for (size_t i = 0; i < now.size(); ++i) {
    if (now[i].name == 0) {
      EXPECT_EQ(with[i], without[i]) << i;
    }
  }
}
} // namespace
