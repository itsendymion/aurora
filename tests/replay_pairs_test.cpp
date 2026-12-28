// The pairs frame replay gives draws the game named (aurora_replay_name, lib/gx/replay.cpp match_draws).
// Scenes are ones the game showed; each fault is also paired without names, where it must go wrong.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <aurora/gfx.h>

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

// A sword's trail in a fast swing (session 37, tick 9005): twenty samples of a curve, the newest at the blade, each of
// which lies two further along a tick later. By its place a piece blends with what lay two nearer the blade, across
// the bend. By its number it finds itself, and the two new ones come out of the edge the trail began at.
constexpr int TrailPieces = 19;
std::vector<Draw> swing(int tick, bool items, bool byNumber) {
  const auto edge = [&](int sample) {
    const float a = 0.12f * static_cast<float>(2 * tick - sample);
    return std::array{std::array{4.f * std::cos(a), 4.f * std::sin(a), -20.f},
                      std::array{9.f * std::cos(a), 9.f * std::sin(a), -20.f}};
  };
  auto draws = scenery();
  for (int j = 0; j < TrailPieces; ++j) {
    Draw d{{}, 2.f, 1, true};
    const auto front = edge(j);
    const auto back = edge(j + 1);
    d.corners = {front[1], back[1], front[0], back[0]}; // the strip the game draws
    for (int c = 0; c < 3; ++c) {
      d.at[c] = (d.corners[0][c] + d.corners[1][c] + d.corners[2][c] + d.corners[3][c]) / 4.f;
    }
    if (items) {
      d.item = static_cast<u32>(j) + 1;
      if (byNumber && tick > 0) {
        d.was = j < 2 ? 1u | AURORA_REPLAY_ITEM_GROWS : static_cast<u32>(j) - 1;
      }
    } else {
      d.name = 7;
      d.part = static_cast<u32>(byNumber ? 100 + j - 2 * tick : j);
      d.slides = byNumber;
    }
    draws.push_back(d);
  }
  return draws;
}
TEST(ReplayTrails, APieceGoesAlongTheTrail) {
  using aurora::gx::replay::testing::Moved;
  for (const bool items : {false, true}) {
    const auto before = swing(0, items, true);
    const auto now = swing(1, items, true);
    Moved moved;
    const auto pairs = pair_draws(before, now, true, &moved);
    for (size_t i = 8; i + 1 < pairs.size(); ++i) {
      EXPECT_EQ(pairs[i], static_cast<s32>(i) - 2) << items;
    }
    // The last goes from its own front edge to where the trail ended, which two pieces have left (`sirens`, tick 10873).
    ASSERT_GE(pairs.back(), static_cast<s32>(before.size())) << items;
    for (int v = 0; v < 4; ++v) {
      const auto& from = before[before.size() - (v % 2 == 0 ? 3 : 1)];
      for (int c = 0; c < 3; ++c) {
        EXPECT_EQ(moved.then[static_cast<size_t>(pairs.back()) * 12 + static_cast<size_t>(v * 3 + c)], from.corners[v][c]);
      }
    }
    for (size_t i = 6; i < 8; ++i) { // the new ones, folded onto the front edge
      ASSERT_GE(pairs[i], static_cast<s32>(before.size())) << items;
      for (int v = 0; v < 4; ++v) {
        for (int c = 0; c < 3; ++c) {
          EXPECT_EQ(moved.then[static_cast<size_t>(pairs[i]) * 12 + static_cast<size_t>(v * 3 + c)],
                    before[6].corners[v < 2 ? 0 : 2][c]);
        }
      }
    }
    // By their places, as it was: every piece with the one that stood there.
    const auto placed = pair_draws(swing(0, items, false), swing(1, items, false));
    EXPECT_EQ(placed[10], 10) << items;
  }
}

// A trail that begins has nothing to grow from, and one whose blade stands still keeps its pieces.
TEST(ReplayTrails, ANewTrailAndAStillOne) {
  const auto first = pair_draws(scenery(), swing(0, false, true));
  EXPECT_EQ(std::count(first.begin() + 6, first.end(), -1), TrailPieces);
  const auto still = pair_draws(swing(0, false, true), swing(0, false, true));
  for (size_t i = 6; i < still.size(); ++i) {
    EXPECT_EQ(still[i], static_cast<s32>(i));
  }
}

// A sheet of light that goes past the lens is held where it covers least of the picture: a wall of light the eye goes
// through (Rain of Swords' shaft, moves 0,1,4,5, tick 30838), whichever way it goes. A solid wall, one that stays clear
// of the lens and one that barely moves there blend as ever.
TEST(ReplayLens, ASheetOfLightThatPassesTheLensIsHeld) {
  // Across the view and up out of it, leaning to a side, z units before the eye (behind it when negative).
  const auto wall = [](float z, bool light) {
    Draw d{{0.f, 40.f, -z}, 90.f, 1, light};
    d.corners = {{{-60.f, -20.f, -z - 20.f}, {60.f, -20.f, -z + 20.f}, {-60.f, 100.f, -z - 20.f}, {60.f, 100.f, -z + 20.f}}};
    d.nearPlane = 1.1f;
    return d;
  };
  const auto held = [&](float from, float to, bool light) {
    auto before = scenery();
    auto now = scenery();
    before.push_back(wall(from, light));
    now.push_back(wall(to, light));
    std::vector<int> holds;
    const auto pairs = pair_draws(before, now, true, nullptr, &holds);
    EXPECT_EQ(pairs.back(), 6);
    return holds.back();
  };
  EXPECT_EQ(held(3.f, -0.5f, true), 1); // it covered the picture, and goes behind the eye
  EXPECT_EQ(held(-1.f, 3.f, true), 2);  // it covers the picture now, and nothing before or half way
  EXPECT_EQ(held(-0.5f, 3.f, true), 0); // half way it covers what it covers now
  EXPECT_EQ(held(3.f, -0.5f, false), 0);
  EXPECT_EQ(held(9.f, 5.f, true), 0);
  EXPECT_EQ(held(1.17f, 1.13f, true), 0);
}

// A puff of cloud that goes past the lens, either way, is held where the tick has it (the opening, tick 6834). Not one
// that is before the lens in both ticks or behind it in both, one that writes depth, or a sheet that lies along the view.
TEST(ReplayLens, APuffThatPassesTheLensIsHeld) {
  // `lean`: how much deeper its right side is; `was`, `is`: how far its middle is to the side.
  const auto held = [&](float from, float to, float puffs, bool sheer = true, float lean = 0.f, float was = 40.f,
                        float is = 40.f) {
    const auto puff = [&](float z, float off) {
      Draw d{{off, 0.f, -z}, 250.f, 1};
      d.corners = {{{off - 175.f, -175.f, -z + lean},
                    {off + 175.f, -175.f, -z - lean},
                    {off - 175.f, 175.f, -z + lean},
                    {off + 175.f, 175.f, -z - lean}}};
      d.nearPlane = 1.1f;
      d.sheer = sheer;
      return d;
    };
    auto before = scenery();
    auto now = scenery();
    before.push_back(puff(from, was));
    now.push_back(puff(to, is));
    std::vector<int> holds;
    const auto pairs = pair_draws(before, now, true, nullptr, &holds, 0.f, nullptr, puffs);
    EXPECT_EQ(pairs.back(), 6);
    return holds.back();
  };
  EXPECT_EQ(held(-0.5f, 8.3f, 1.f), 1); // comes out from behind the lens
  EXPECT_EQ(held(8.3f, -0.5f, 1.f), 1); // goes behind it
  EXPECT_EQ(held(-0.5f, 8.3f, 0.f), 0);
  EXPECT_EQ(held(8.3f, 17.6f, 1.f), 0);
  EXPECT_EQ(held(-9.f, -1.f, 1.f), 0);
  EXPECT_EQ(held(-0.5f, 8.3f, 1.f, false), 0);
  EXPECT_EQ(held(36.f, 45.f, 1.f, true, 40.f), 0);
  // The milder form holds only one that covers much more of the picture half way: here its edge is in the picture in the tick.
  EXPECT_EQ(held(-0.5f, 8.3f, 2.f), 0);
  EXPECT_EQ(held(-0.5f, 8.3f, 2.f, true, 0.f, 145.f, 177.f), 1);
}

// A flash that begins while another fades (Rain of Swords, moves 0,1,4,5, tick 30956): half of the one and all of the
// other is brighter than either tick. One alone fades between the ticks, and so do two that both stay.
TEST(ReplayOverlays, AFlashOverAnotherIsNotBlended) {
  const auto flashes = [](int count) {
    auto draws = scenery();
    for (int i = 0; i < count; ++i) {
      Draw d{{320.f, 240.f, 100.f}, 400.f, 1, true};
      d.flat = true;
      draws.push_back(d);
    }
    return draws;
  };
  const auto blended = [&](int before, int now) {
    const auto pairs = pair_draws(flashes(before), flashes(now));
    return std::count_if(pairs.begin() + 6, pairs.end(), [](s32 p) { return p >= 0; });
  };
  EXPECT_EQ(blended(1, 1), 1);
  EXPECT_EQ(blended(1, 2), 0);
  EXPECT_EQ(blended(2, 2), 2);
  EXPECT_EQ(blended(2, 1), 0);
}

// A list of paper tiles, columns of three with an edge piece above and below, at x: the crew list sliding in (Change
// Crew, tick 2560). It slides 83 units in a tick, so a column's nearest is another column's last place.
TEST(ReplayPairs, AWindowThatSlidPastItsTilesIsNotBlended) {
  const auto list = [](float x, int above) {
    std::vector<Draw> draws;
    const auto piece = [&](float px, float py, u64 model) {
      Draw d{{px, py, 100.f}, 34.f, model};
      d.flat = true;
      draws.push_back(d);
    };
    for (int i = 0; i < above; ++i) {
      piece(600.f, 20.f + 70.f * static_cast<float>(i), 50 + static_cast<u64>(i));
    }
    for (int c = 0; c < 4; ++c) {
      const float at = x + 96.f * static_cast<float>(c);
      piece(at, 107.f, 2);
      for (int row = 0; row < 3; ++row) {
        piece(at, 155.f + 48.f * static_cast<float>(row), 1);
      }
      piece(at, 299.f, 3);
    }
    return draws;
  };
  // No tile takes another column's place.
  const auto slid = pair_draws(list(100.f, 1), list(183.f, 1));
  for (size_t i = 1; i < slid.size(); ++i) {
    EXPECT_EQ(slid[i], -1) << i;
  }
  // A slide of less than half a column is followed, and so is one while a draw ahead of the list goes.
  const auto slow = pair_draws(list(100.f, 1), list(112.f, 1));
  const auto shifted = pair_draws(list(100.f, 2), list(112.f, 1));
  for (size_t i = 1; i < slow.size(); ++i) {
    EXPECT_EQ(slow[i], static_cast<s32>(i));
    EXPECT_EQ(shifted[i], static_cast<s32>(i) + 1);
  }
}

// A shape with no end has no neighbours to look among. The search for a still draw's own place took every place for
// near it, found them all taken, and read on past the last.
TEST(ReplayPairs, AShapeWithoutAnEndIsPassedOver) {
  auto before = scenery();
  for (int i = 0; i < 40; ++i) {
    before.push_back({{static_cast<float>(i) * 9.f, 0.f, -150.f}, 4.f, 1});
  }
  auto now = before;
  for (auto& d : now) {
    d.at[1] += 0.01f; // it stood still but for rounding: found by place, not as the very same
  }
  now.push_back({{400.f, 0.f, -150.f}, INFINITY, 1});
  now.back().corners = {{{396.f, -4.f, -150.f}, {404.f, -4.f, -150.f}, {396.f, 4.f, -150.f}, {404.f, 4.f, -150.f}}};
  const auto pairs = pair_draws(before, now);
  for (size_t i = 0; i < before.size(); ++i) {
    EXPECT_EQ(pairs[i], static_cast<s32>(i));
  }
  EXPECT_EQ(pairs.back(), -1);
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

using aurora::gx::replay::testing::pair_sets;
using aurora::gx::replay::testing::Set;

// Antonio's fire (the opening, ticks 28961 to 28971): flames in front of him and behind him, each with its own
// matrices, each showing the next picture of one flipbook every tick.
constexpr int Flames = 8;
constexpr int Pictures = 4;
std::vector<Set> flames(int tick) {
  std::vector<Set> sets;
  for (int k = 0; k < Flames; ++k) {
    const bool front = k % 2 == 0;
    const float x = static_cast<float>(k) * 3.f - 10.f;
    sets.push_back({{x, 0.3f * static_cast<float>(tick), front ? -56.f : -74.f},
                    100u + static_cast<u64>((k + tick) % Pictures),
                    1u + static_cast<u64>(k)});
  }
  return sets;
}

TEST(ReplayNamedSets, AFlameKeepsItsMatricesThroughAFlipbook) {
  const auto before = flames(10);
  const auto now = flames(11);
  const auto with = pair_sets(before, now);
  const auto without = pair_sets(before, now, false);
  int crossed = 0; // front to back or back to front: half way it stands in the man between them
  for (int i = 0; i < Flames; ++i) {
    EXPECT_EQ(with[i], i);
    crossed += without[i] >= 0 && before[static_cast<size_t>(without[i])].at[2] != now[static_cast<size_t>(i)].at[2];
  }
  EXPECT_GT(crossed, 0);
}

// A flame that was not there a tick ago blends from none, and one that went leaves the rest.
TEST(ReplayNamedSets, ANewFlameIsNew) {
  auto before = flames(10);
  const auto now = flames(11);
  before.erase(before.begin() + 2);
  const auto pairs = pair_sets(before, now);
  EXPECT_EQ(pairs[2], -1);
  for (int i = 0; i < Flames; ++i) {
    if (i != 2) {
      EXPECT_EQ(pairs[i], i < 2 ? i : i - 1);
    }
  }
  const auto back = pair_sets(now, before);
  for (size_t i = 0; i < before.size(); ++i) {
    EXPECT_EQ(back[i], static_cast<s32>(i < 2 ? i : i + 1));
  }
}

// A thing drawn with more matrices than it had, or one that went across the view, pairs as if it had no name.
TEST(ReplayNamedSets, AThingThatChangedKeepsTheOldPairs) {
  auto before = flames(10);
  auto now = flames(11);
  now[1].name = now[0].name;
  before[1].name = 90;
  now[5].at[0] += 400.f;
  const auto with = pair_sets(before, now);
  const auto without = pair_sets(before, now, false);
  for (const size_t i : {0u, 1u, 5u}) {
    EXPECT_EQ(with[i], without[i]) << i;
  }
}

// Naming one thing changes no other's pair while it does not claim it: here those with names pair alike without.
TEST(ReplayNamedSets, TheUnnamedKeepTheirPairs) {
  auto before = flames(10);
  auto now = flames(11);
  for (size_t i = 0; i < now.size(); ++i) {
    before[i].name = now[i].name = 0;
  }
  const Set apart{{60.f, 0.f, -90.f}, 300u, 50u};
  before.push_back(apart);
  now.push_back(apart);
  const auto with = pair_sets(before, now);
  EXPECT_EQ(with, pair_sets(before, now, false));
  EXPECT_NE(with[0], 0);
}

// The flames without names had blended from ones that have one: each then gets its own back.
TEST(ReplayNamedSets, TheUnnamedBesideTheNamedGetTheirOwn) {
  auto before = flames(10);
  auto now = flames(11);
  for (size_t i = 0; i < now.size(); i += 3) {
    before[i].name = now[i].name = 0;
  }
  const auto with = pair_sets(before, now);
  const auto without = pair_sets(before, now, false);
  for (size_t i = 0; i < now.size(); i += 3) {
    EXPECT_NE(without[i], static_cast<s32>(i)) << i;
    EXPECT_EQ(with[i], static_cast<s32>(i)) << i;
  }
}

// Drachma's Tackle (tick 39054): sprites round an orb that has no name, all swapping textures every tick. The orb
// had blended from the sprite above it; when that sprite's name takes its own matrices back, the orb takes its own.
TEST(ReplayNamedSets, TheUnnamedGivesBackWhatANameClaims) {
  const auto tackle = [](u64 tick) {
    std::vector<Set> sets{{{-4.6f, -3.1f, -38.8f}, 100u + tick % 3, 0u}};
    const float at[3][3] = {{-4.6f, 11.7f, -27.f}, {-15.6f, -13.f, -26.9f}, {6.3f, 6.7f, -51.3f}};
    for (u64 k = 0; k < 3; ++k) {
      sets.push_back({{at[k][0], at[k][1], at[k][2]}, 100u + (tick + 2 - k % 2) % 3, k + 1});
    }
    return sets;
  };
  const auto before = tackle(0);
  const auto now = tackle(1);
  EXPECT_NE(pair_sets(before, now, false)[0], 0);
  EXPECT_EQ(pair_sets(before, now), (std::vector<s32>{0, 1, 2, 3}));
}

// The same ring with no names at all: the textures go round the sprites, the sprites hardly move.
std::vector<Set> ring(int tick, float turn, bool flipbook) {
  std::vector<Set> sets;
  for (int k = 0; k < 8; ++k) {
    const float a = static_cast<float>(k) * 0.785398f + turn * static_cast<float>(tick);
    sets.push_back({{12.f * std::cos(a), 12.f * std::sin(a), -40.f}, 100u + static_cast<u64>(flipbook ? (k + tick) % 8 : k), 0u});
  }
  return sets;
}

TEST(ReplaySetsByPlace, SpritesThatSwapTexturesStayPut) {
  const auto by = pair_sets(ring(0, 0.05f, true), ring(1, 0.05f, true), true, true);
  const auto as = pair_sets(ring(0, 0.05f, true), ring(1, 0.05f, true));
  for (int i = 0; i < 8; ++i) {
    EXPECT_NE(as[i], i);
    EXPECT_EQ(by[i], i);
  }
}

// Sprites that keep their textures and move are followed by them, near or not much nearer to another's place.
TEST(ReplaySetsByPlace, SpritesThatKeepTexturesAreFollowed) {
  for (const float turn : {0.05f, 0.3f, 0.5f}) {
    const auto by = pair_sets(ring(0, turn, false), ring(1, turn, false), true, true);
    for (int i = 0; i < 8; ++i) {
      EXPECT_EQ(by[i], i) << turn;
    }
  }
}

// The Judgement: rings of one texture, each stepping into the next one's place, look still and pair so.
TEST(ReplaySetsByPlace, ATrainOfRingsLooksStill) {
  const auto train = [](int tick) {
    std::vector<Set> sets;
    for (int k = 0; k < 10; ++k) {
      sets.push_back({{static_cast<float>(k + tick) * 6.f, 0.f, -40.f}, 100u, 0u});
    }
    return sets;
  };
  const auto pairs = pair_sets(train(0), train(1), true, true);
  for (int i = 0; i < 9; ++i) {
    EXPECT_EQ(pairs[i], i + 1);
  }
}

// A trail's pieces are sorted by depth, and the camera turns that order round: each keeps its own.
TEST(ReplayNamedSets, PartsKeepTheirOwnInAnyOrder) {
  std::vector<Set> before;
  for (u32 k = 0; k < 4; ++k) {
    before.push_back({{static_cast<float>(k) * 2.f, 0.f, -60.f}, 100u, 7u, k + 1});
  }
  auto now = before;
  std::reverse(now.begin(), now.end());
  EXPECT_EQ(pair_sets(before, now), (std::vector<s32>{3, 2, 1, 0}));
}

// A thing whose matrices something else drew with a tick ago was there all the same: it is not new.
TEST(ReplayNamedSets, AThingThatSharedIsNotNew) {
  auto before = flames(10);
  const auto now = flames(11);
  before[3].shared = true;
  EXPECT_EQ(pair_sets(before, now)[3], pair_sets(before, now, false)[3]);
  EXPECT_GE(pair_sets(before, now)[3], 0);
}
using aurora::gx::replay::testing::Uniform;
using aurora::gx::replay::testing::uniform_records;

// The world map's cloud sheets (tick 4,229 of the map tour's card-crash): strips of many lengths in one state, drawn
// with the first one's uniform. Those with blended coordinates build their own on a replay, and take the first one's.
TEST(ReplayUniforms, AStripTakesTheRecordOfItsRun) {
  const std::vector<Uniform> draws{{1.f, 18, true}, {1.f, 4, false, true}, {1.f, 14, false, true}, {1.f, 5},
                                   {1.f, 7, false, true}, {2.f, 7, true}, {2.f, 18, false, true}, {1.f, 18, true},
                                   {1.f, 7, false, true}};
  EXPECT_EQ(uniform_records(draws), (std::vector<s32>{0, 0, 0, 0, 1, 1, 0, 0}));
  EXPECT_EQ(uniform_records(draws, false), (std::vector<s32>{0, -1, -1, -1, 1, -1, 0, -1}));
}

// A draw that built its own uniform keeps its own record, whatever stood before it.
TEST(ReplayUniforms, ADrawThatBuiltItsOwnKeepsIt) {
  const std::vector<Uniform> draws{{1.f, 18, true}, {1.f, 4, true}, {1.f, 9, false, true}};
  EXPECT_EQ(uniform_records(draws), (std::vector<s32>{0, 1, 1}));
}

// A bird enemy leaps out of the picture (zone 2 of the late game, tick 2738). How far a draw may go and be blended
// grows with its distance from the camera, and the limit falls in the middle of the bird: it is blended whole, unless
// next to none of its strips is near enough.
TEST(ReplayItems, ABodyIsBlendedWholeOrNotAtAll) {
  constexpr int Strips = 12;
  const auto bird = [](float up, float nearest) {
    std::vector<Draw> draws = scenery();
    for (int k = 0; k < Strips; ++k) {
      Draw d{{static_cast<float>(k) * 0.5f, up, -nearest - static_cast<float>(k)}, 2.f, 200u + static_cast<u64>(k)};
      d.item = 1;
      draws.push_back(d);
    }
    return draws;
  };
  const auto blended = [](const std::vector<s32>& pairs) {
    int count = 0;
    for (size_t i = 6; i < pairs.size(); ++i) {
      count += pairs[i] == static_cast<s32>(i);
      EXPECT_TRUE(pairs[i] == static_cast<s32>(i) || pairs[i] == -1) << i;
    }
    return count;
  };
  // Up by 10: a strip within 17.3 of the camera's plane goes too far.
  EXPECT_EQ(blended(pair_draws(bird(0.f, 18.f), bird(10.f, 18.f))), Strips);
  EXPECT_EQ(blended(pair_draws(bird(0.f, 16.f), bird(10.f, 16.f))), Strips); // two of twelve
  EXPECT_EQ(blended(pair_draws(bird(0.f, 10.f), bird(10.f, 10.f))), Strips); // eight
  EXPECT_EQ(blended(pair_draws(bird(0.f, 5.6f), bird(10.f, 5.6f))), 0);      // eleven
  EXPECT_EQ(blended(pair_draws(bird(0.f, 4.f), bird(10.f, 4.f))), 0);
}

// Vyse swings a sword (the late game's moves with 0,1,2,3, tick 35688): a sword's length nearer than his hand, 30 of
// its 32 strips go too far, 1.44 times at most, while he does not. Carried by him it goes where he goes.
TEST(ReplayItems, WhatAHandCarriesGoesWithIt) {
  constexpr int Body = 24;
  constexpr int Blade = 32;
  struct Scene {
    float body = 0.f;  // how far aside he is
    float blade = 0.f; // ... and the sword
    u32 with = 0;      // the sword's carrier
    float tip = 0.f;   // how much further one strip of it is
    u32 bodyItem = 1;
    u32 bladeItem = 2;
    float size = 2.f; // the sword's strips
    u32 bodyWith = 0; // his own carrier
  };
  const auto draw = [](const Scene& at) {
    std::vector<Draw> draws = scenery();
    for (int k = 0; k < Body; ++k) {
      Draw d{{at.body, static_cast<float>(k) * 0.3f, -20.f}, 2.f, 200u + static_cast<u64>(k)};
      d.item = at.bodyItem;
      d.with = at.bodyWith;
      draws.push_back(d);
    }
    for (int k = 0; k < Blade; ++k) {
      // Two strips lie far enough out to be near enough.
      Draw d{
          {at.blade, 0.f, k < 2 ? -45.f : -14.f - static_cast<float>(k) * 0.05f}, at.size, 300u + static_cast<u64>(k)};
      d.at[0] += k == Blade - 1 && at.blade != 0.f ? at.tip : 0.f;
      d.item = at.bladeItem;
      d.with = at.with;
      draws.push_back(d);
    }
    return draws;
  };
  struct Blended {
    int body = 0;
    int blade = 0;
  };
  const auto blended = [&](const Scene& then, const Scene& now) {
    const auto pairs = pair_draws(draw(then), draw(now));
    Blended own;
    for (int i = 6; i < 6 + Body + Blade; ++i) {
      const s32 j = pairs[static_cast<size_t>(i)];
      EXPECT_TRUE(j == i || j == -1) << i;
      (i < 6 + Body ? own.body : own.blade) += j == i;
    }
    return own;
  };
  const Scene still{.with = 1};
  auto got = blended(still, {.body = 3.f, .blade = 14.f, .with = 1});
  EXPECT_EQ(got.body, Body);
  EXPECT_EQ(got.blade, Blade);
  // Nobody carries it.
  got = blended(still, {.body = 3.f, .blade = 14.f});
  EXPECT_EQ(got.body, Body);
  EXPECT_EQ(got.blade, 0);
  // One strip of it goes further than a hand swings it.
  got = blended(still, {.body = 3.f, .blade = 14.f, .with = 1, .tip = 60.f});
  EXPECT_EQ(got.body, Body);
  EXPECT_EQ(got.blade, 0);
  // He is put somewhere else, and it with him.
  got = blended(still, {.body = 60.f, .blade = 14.f, .with = 1});
  EXPECT_EQ(got.body, 0);
  EXPECT_EQ(got.blade, 0);
  // It is the item before his, so it is found first.
  got = blended({.with = 2, .bodyItem = 2, .bladeItem = 1},
                {.body = 3.f, .blade = 14.f, .with = 2, .bodyItem = 2, .bladeItem = 1});
  EXPECT_EQ(got.body, Body);
  EXPECT_EQ(got.blade, Blade);
  // He goes as far as it does, on something that is put somewhere else (item 3 is not there): he stays, so it does.
  got = blended({.with = 2, .bodyItem = 2, .bladeItem = 1, .bodyWith = 3},
                {.body = 14.f, .blade = 14.f, .with = 2, .bodyItem = 2, .bladeItem = 1, .bodyWith = 3});
  EXPECT_EQ(got.body, 0);
  EXPECT_EQ(got.blade, 0);
}

// The glow before Enrique as the camera draws back (Justice Shield, the late game's moves with 0,1,4,5, tick 27565):
// two pieces drawn by their matrices stood still in the world and are blended as he is. A thing that went as far by
// itself is not, nor one that no item knows.
TEST(ReplayItems, AMatrixIsJudgedWithoutTheCamerasMove) {
  const auto glow = [](float z, u32 item) {
    std::vector<Set> sets(2, Set{{0.f, -0.7f, z}, 7});
    sets[1].direct = true;
    sets[0].item = item;
    sets[1].item = item == 0 ? 0 : item + 1;
    return sets;
  };
  const std::vector<s32> none{-1, -1};
  EXPECT_EQ(pair_sets(glow(-10.5f, 5), glow(-30.5f, 5), true, false, 20.f), (std::vector<s32>{0, 1}));
  EXPECT_EQ(pair_sets(glow(-10.5f, 5), glow(-30.5f, 5)), none);
  EXPECT_EQ(pair_sets(glow(-10.5f, 0), glow(-30.5f, 0), true, false, 20.f), none);
}

using aurora::gx::replay::testing::stood;

// Drachma swings his metal arm round as his guard begins (the late game's moves with 0,1,2,3, tick 26416): its strips
// turn as one body and the rest of him hardly moves. He is one item, so all of him is held in the tick's shape, and so
// is one who turns round altogether, the strips the turn does not explain included. A few strips of a
// stage that turn are held by themselves.
TEST(ReplayItems, ABodyThatTurnsRoundIsHeldWhole) {
  constexpr int Arm = 40;
  constexpr float Back = 6.f;
  // Strips round an axis 60 before the camera, so that none goes too far; `odd` of them stay where they are.
  const auto body = [](float turn, int still, int odd, u32 item, float back) {
    std::vector<Draw> draws = scenery();
    for (int k = 0; k < Arm + still; ++k) {
      const bool turns = k < Arm && (k % 8 != 7 || k / 8 >= odd);
      const float a = static_cast<float>(k) * 2.4f + (turns ? turn : 0.f);
      const float r = 1.f + static_cast<float>(k % 5) * 0.8f;
      const float x = k < Arm ? 0.f : 12.f;
      Draw d{
          {x + r * std::cos(a), static_cast<float>(k % 7), -60.f + r * std::sin(a)}, 1.f, 200u + static_cast<u64>(k)};
      d.item = item;
      draws.push_back(d);
    }
    for (auto& d : draws) {
      d.at[2] -= back;
    }
    return draws;
  };
  // How far it is blended from where it stands, as seen by the last tick's camera, when it flew so far besides; and how
  // many draws are blended from as far as the first of the arm is.
  const auto from = [&](int still, int odd, u32 item, float flew, int& count) {
    auto now = body(2.8f, still, odd, item, Back);
    for (size_t i = scenery().size(); i < now.size(); ++i) {
      now[i].at[0] += flew;
    }
    const auto then = stood(body(0.f, still, odd, item, 0.f), now, Back);
    const auto went = [&](size_t i) {
      return std::array<float, 2>{now[i].at[0] - then[i][0], now[i].at[2] + Back - then[i][2]};
    };
    const auto first = went(scenery().size());
    count = 0;
    for (size_t i = scenery().size(); i < now.size(); ++i) {
      count += std::abs(went(i)[0] - first[0]) < 1e-3f && std::abs(went(i)[1] - first[1]) < 1e-3f;
    }
    return first;
  };
  const auto held = [&](int still, int odd, u32 item) {
    int count = 0;
    from(still, odd, item, 0.f, count);
    return count;
  };
  EXPECT_EQ(held(150, 0, 1), Arm + 150);
  EXPECT_EQ(held(0, 5, 1), Arm);
  // Without the item, what turned has no last tick: it is drawn from the tick's camera, as before.
  EXPECT_LE(held(150, 0, 0), 150);
  // Of a great many, those that turned alone.
  EXPECT_LE(held(1000, 0, 1), 1000);
  // Hardly from elsewhere when it stays where it is, and from as far as it flew when it flies: Aika's boomerang turns
  // round in every tick of its flight (session 35 with the autopilot, ticks 12441 to 12455).
  int count = 0;
  const auto stays = from(0, 0, 1, 0.f, count);
  EXPECT_LT(std::hypot(stays[0], stays[1]), 0.5f);
  const auto flies = from(0, 0, 1, 7.f, count);
  EXPECT_EQ(count, Arm);
  EXPECT_NEAR(flies[0] - stays[0], 7.f, 1e-3f);
}

// Vyse turns round to strike (ja-battle tick 9317): his sword goes 11 units by its own draws and he 1.3, and it stays
// in his hand all the same, turned round itself or not.
TEST(ReplayItems, WhatABodyThatTurnsRoundCarriesGoesWithIt) {
  constexpr int Body = 40;
  constexpr int Blade = 12;
  constexpr float Back = 6.f;
  const auto draw = [](float turn, float blade, u32 carrier) {
    std::vector<Draw> draws = scenery();
    for (int k = 0; k < Body; ++k) {
      const float a = static_cast<float>(k) * 2.4f + turn;
      const float r = 1.f + static_cast<float>(k % 5) * 0.8f;
      draws.push_back(
          {{r * std::cos(a), static_cast<float>(k % 7), -60.f + r * std::sin(a)}, 1.f, 200u + static_cast<u64>(k)});
      draws.back().item = 1;
    }
    for (int k = 0; k < Blade; ++k) {
      draws.push_back({{14.f + blade, 2.f + static_cast<float>(k) * 0.3f, -58.f}, 1.f, 300u + static_cast<u64>(k)});
      draws.back().item = 2;
      draws.back().carried = carrier;
    }
    if (turn != 0.f) {
      for (auto& d : draws) {
        d.at[2] -= Back;
      }
    }
    return draws;
  };
  const auto went = [&](u32 carrier) {
    const auto now = draw(2.8f, 5.f, carrier);
    const auto then = stood(draw(0.f, 0.f, carrier), now, Back);
    const auto of = [&](size_t i) { return now[i].at[0] - then[i][0]; };
    return std::array<float, 2>{of(scenery().size()), of(now.size() - 1)};
  };
  const auto carried = went(1);
  EXPECT_NEAR(carried[1], carried[0], 1e-3f);
  EXPECT_NEAR(went(0)[1], 5.f, 1e-3f);
}

// Vyse begins to fade before the camera and is drawn twice, for the depth and for the colour, where the tick before
// drew him once (zone 2 with the cover policy, tick 31384): both go from the one place he had.
TEST(ReplayItems, ASecondDrawAtOnePlaceGoesWithTheFirst) {
  constexpr int Body = 12;
  const auto body = [](float x) {
    std::vector<Draw> draws;
    for (int k = 0; k < Body; ++k) {
      draws.push_back({{x + static_cast<float>(k), static_cast<float>(k % 4), -30.f}, 1.f, 200u + static_cast<u64>(k)});
      draws.back().item = 1;
    }
    return draws;
  };
  const auto with = [](std::vector<Draw> draws, const std::vector<Draw>& more) {
    draws.insert(draws.end(), more.begin(), more.end());
    return draws;
  };
  const auto before = with(scenery(), body(0.f));
  auto now = with(with(scenery(), body(2.f)), body(2.f));
  now.push_back({{8.f, 9.f, -30.f}, 1.f, 400}); // a piece he did not have
  now.back().item = 1;
  const auto pair = pair_draws(before, now);
  const size_t first = scenery().size();
  for (size_t k = 0; k < Body; ++k) {
    EXPECT_EQ(pair[first + k], static_cast<s32>(first + k));
    EXPECT_EQ(pair[first + Body + k], static_cast<s32>(first + k));
  }
  EXPECT_EQ(pair.back(), -1);
  // One beside each at most: a third is drawn where the tick has it.
  const auto thrice = pair_draws(before, with(with(with(scenery(), body(2.f)), body(2.f)), body(2.f)));
  for (size_t k = 0; k < Body; ++k) {
    int from = 0;
    for (size_t at = 0; at < 3; ++at) {
      from += thrice[first + at * Body + k] == static_cast<s32>(first + k);
    }
    EXPECT_EQ(from, 2);
  }
  // Solid again: one draw of him where there were two, and each goes from a place he had.
  const auto back = pair_draws(with(with(scenery(), body(0.f)), body(0.f)), with(scenery(), body(2.f)));
  for (size_t k = 0; k < Body; ++k) {
    EXPECT_TRUE(back[first + k] == static_cast<s32>(first + k) ||
                back[first + k] == static_cast<s32>(first + Body + k));
  }
  // A second sheet of light on the first is new light, not the same thing drawn again.
  const auto light = [&](float x) {
    auto draws = body(x);
    for (auto& d : draws) {
      d.additive = true;
    }
    return draws;
  };
  const auto lit = pair_draws(with(scenery(), light(0.f)), with(with(scenery(), light(2.f)), light(2.f)));
  for (size_t k = 0; k < Body; ++k) {
    EXPECT_EQ((lit[first + k] >= 0) + (lit[first + Body + k] >= 0), 1);
  }
}

// A spell begins while the camera swings (Crystales, the late game's moves with 0,1,2,3, tick 19255): its new pieces
// are drawn from the half-way camera, as what stood there is.
TEST(ReplayItems, ANewThingStoodStillInTheWorld) {
  constexpr float Back = 20.f;
  const auto spell = [](u32 item, u64 model) {
    std::vector<Draw> draws;
    for (int k = 0; k < 4; ++k) {
      // Upright pieces on the floor, edge on to the camera.
      const float x = static_cast<float>(k) * 6.f;
      Draw d{{x, -5.f, -60.f}, 3.f, model + static_cast<u64>(k)};
      d.corners = {{{x, -7.f, -58.f}, {x, -3.f, -58.f}, {x, -7.f, -62.f}, {x, -3.f, -62.f}}};
      d.item = item;
      d.nearPlane = 1.f;
      draws.push_back(d);
    }
    return draws;
  };
  const auto with = [](std::vector<Draw> draws, const std::vector<Draw>& more) {
    draws.insert(draws.end(), more.begin(), more.end());
    return draws;
  };
  auto before = scenery();
  before.push_back({{0.f, 0.f, -100.f}, 5.f, 50});
  before.back().item = 1;
  auto now = before;
  for (auto& d : now) {
    d.at[2] -= Back;
  }
  const auto from = [&](const std::vector<Draw>& then, const std::vector<Draw>& news) {
    return stood(then, with(now, news), Back).back()[2];
  };
  EXPECT_FLOAT_EQ(from(before, spell(2, 300)), -60.f + Back);
  // It was there under another number: not new.
  EXPECT_FLOAT_EQ(from(with(before, spell(3, 300)), spell(2, 300)), -60.f);
  // One like it ended far off, or at another size: another thing, as a spell's rings are that start and end in turn.
  auto far = spell(3, 300);
  auto small = far;
  for (auto& d : far) {
    d.at[0] += 40.f;
  }
  for (auto& d : small) {
    d.radius *= 0.3f;
  }
  EXPECT_FLOAT_EQ(from(with(before, far), spell(2, 300)), -60.f + Back);
  EXPECT_FLOAT_EQ(from(with(before, small), spell(2, 300)), -60.f + Back);
  // Its matrix set was paired with one that several things shared: that says nothing of it.
  s32 partner = 0;
  EXPECT_FLOAT_EQ(stood(before, with(now, spell(2, 300)), Back, &partner).back()[2], -60.f + Back);
  EXPECT_EQ(partner, -1);
  // At a gun of a ship that flies along with the camera it goes with the ship (the battle with Blackbeard, tick 5468),
  // and at one that lies still it does not. What is seen through tells nothing: a spell's glow before the lens.
  const auto at_a_ship = [&](float along, bool solid) {
    std::vector<Draw> ship;
    for (int k = 0; k < 3; ++k) {
      Draw d{{9.f + static_cast<float>(k), -5.f, -61.f}, 12.f, 70 + static_cast<u64>(k)};
      d.item = 4;
      d.solid = solid;
      ship.push_back(d);
    }
    auto moved = ship;
    for (auto& d : moved) {
      d.at[2] += along - Back;
    }
    // The gun fires where the ship is in this tick.
    for (auto& d : ship) {
      d.at[2] += Back - along;
    }
    for (auto& d : moved) {
      d.at[2] += Back - along;
    }
    return stood(with(before, ship), with(with(now, moved), spell(2, 300)), Back).back()[2];
  };
  EXPECT_FLOAT_EQ(at_a_ship(Back, true), -60.f);
  EXPECT_FLOAT_EQ(at_a_ship(0.72f * Back, true), -60.f); // the camera follows loosely
  EXPECT_FLOAT_EQ(at_a_ship(0.6f * Back, true), -60.f + Back);
  EXPECT_FLOAT_EQ(at_a_ship(Back, false), -60.f + Back);
  EXPECT_FLOAT_EQ(at_a_ship(0.f, true), -60.f + Back);
  // One piece more of what is there: not a new thing.
  EXPECT_FLOAT_EQ(from(with(before, spell(2, 300)), with(spell(2, 300), {spell(2, 400).back()})), -60.f);
  // A white flash over the whole picture is the lens's, and so is all of its item.
  Draw flash{{0.f, 0.f, -2.f}, 3.f, 500};
  flash.corners = {{{-2.f, -2.f, -2.f}, {2.f, -2.f, -2.f}, {-2.f, 2.f, -2.f}, {2.f, 2.f, -2.f}}};
  flash.item = 2;
  flash.nearPlane = 1.f;
  EXPECT_FLOAT_EQ(from(before, with({flash}, spell(2, 300))), -60.f);
}

// A spell's shell of rings, all of one shape, grows from its middle (Aura of Denial, the late game's moves with 0,1,4,5,
// tick 24212): the rings by its pole more than double while the rest do not, and each stays itself.
TEST(ReplayItems, AShellThatGrowsKeepsItsRings) {
  constexpr int Rings = 8;
  struct Shell {
    float grown = 1.f; // the ring by the pole; the outermost grows by 1.2
    int rings = Rings;
    u64 shape = 200;
    float last = 0.f; // the outermost ring's size, if it is not its own
  };
  const auto draw = [](const Shell& at) {
    std::vector<Draw> draws = scenery();
    for (int k = 0; k < at.rings; ++k) {
      const float share = static_cast<float>(k) / (Rings - 1);
      const float size = (2.f + 1.5f * static_cast<float>(k)) * (at.grown == 1.f ? 1.f : at.grown + (1.2f - at.grown) * share);
      Draw d{{0.f, static_cast<float>(k), -40.f}, k == at.rings - 1 && at.last != 0.f ? at.last : size, at.shape};
      d.item = 1;
      draws.push_back(d);
    }
    return draws;
  };
  // How many rings are blended with themselves, or -1 when one is blended with another.
  const auto own = [&](const Shell& then, const Shell& now) {
    const auto pairs = pair_draws(draw(then), draw(now));
    int count = 0;
    for (size_t i = 6; i < pairs.size(); ++i) {
      if (pairs[i] >= 0 && pairs[i] != static_cast<s32>(i)) {
        return -1;
      }
      count += pairs[i] >= 0;
    }
    return count;
  };
  EXPECT_EQ(own({}, {.grown = 1.5f}), Rings); // none doubled
  EXPECT_EQ(own({}, {.grown = 2.4f}), Rings);
  EXPECT_EQ(own({}, {.grown = 3.9f}), Rings);
  EXPECT_NE(own({}, {.grown = 5.f}), Rings); // too much for one tick
  // It starts over: every ring is back at its first size.
  EXPECT_NE(own({.grown = 3.9f}, {}), Rings);
  // One ring got smaller while the others grew: it did not grow whole.
  EXPECT_NE(own({}, {.grown = 2.4f, .last = 10.f}), Rings);
  // As many draws of another shape, or one draw more: another thing.
  EXPECT_NE(own({}, {.grown = 3.9f, .shape = 300}), Rings);
  EXPECT_NE(own({.rings = Rings - 1}, {.grown = 2.4f}), Rings);
}

using aurora::gx::replay::testing::shared_partners;
using aurora::gx::replay::testing::SharedDraw;

// A scene change's tiles, each a new item, drawn through one record: with no tile paired it is seen through its own lens.
TEST(ReplayItems, ARecordOfNewThingsHasNoPartner) {
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0}, {0}, {0}}), (std::vector<s32>{-1}));
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0}, {0, true}, {0}}), (std::vector<s32>{0})); // one was there
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0, false, 7}}), (std::vector<s32>{-1})); // one new item alone
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0}, {0}}, false), (std::vector<s32>{0})); // only colours to blend
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0, false, 0, false}}), (std::vector<s32>{0})); // no positions
  // Each run of draws goes by its own record, one come back to included.
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0}, {1, true}, {1}, {0}, {2, false, 0, true, 1}, {0, true}}),
            (std::vector<s32>{0, 0, -1}));
  // Something new under the lens that the rest is still seen through goes with it.
  EXPECT_EQ(shared_partners(std::vector<SharedDraw>{{0}, {1, true}, {2, false, 0, true, 1}}),
            (std::vector<s32>{0, 0, -1}));
}

// It takes the lens from there and not the place: the glint of Sacrulen, cast where nothing was, came from half way to
// whatever had stood in its record.
TEST(ReplayItems, SomethingNewTakesOnlyTheLensOfItsPartner) {
  std::vector<aurora::gx::replay::testing::SharedFrom> from;
  shared_partners(std::vector<SharedDraw>{{0, false, 0, true, 0, 30.f}, {1, true, 0, true, 0, 5.f}}, true, &from);
  ASSERT_EQ(from.size(), 2u);
  EXPECT_EQ(from[0].at, 30.f);  // where it is
  EXPECT_EQ(from[0].lens, 0.f); // the last tick's
  EXPECT_EQ(from[1].at, 0.f);   // one that was there comes from where it was
  EXPECT_EQ(from[1].lens, 0.f);
  // Under a lens that nothing else is seen through it has no partner at all, wherever it stands.
  const auto none = shared_partners(std::vector<SharedDraw>{{0, false, 0, true, 1, 30.f}, {1, true}}, true, &from);
  EXPECT_EQ(none, (std::vector<s32>{-1, 0}));
}

using aurora::gx::replay::testing::camera_cuts;

// A guard steps through the camera, his front before it and his back behind: half way it looks at his back from inside.
TEST(ReplayCuts, TheCameraGoesThroughABody) {
  const auto body = [](float x, float z) {
    std::vector<Draw> draws;
    for (const float depth : {2.f, -2.f}) { // the wall nearer the eye, and the far one, each facing out
      Draw d{{x, 0.f, z + depth}, 8.f, 1};
      const float side = depth > 0.f ? -5.f : 5.f;
      d.corners = {{{x - side, -5.f, z + depth}, {x + side, -5.f, z + depth}, {x - side, 5.f, z + depth}, {x + side, 5.f, z + depth}}};
      d.item = 1;
      d.nearPlane = 1.f;
      draws.push_back(d);
    }
    return draws;
  };
  using aurora::gx::replay::testing::inside;
  EXPECT_GT(inside(body(-20.f, -3.f), body(20.f, -2.f)), 0.9f);
  EXPECT_GT(inside(body(-5.3f, -2.9f), body(20.f, -2.f)), 0.1f); // his side is at the lens in one tick already
  EXPECT_EQ(inside(body(-20.f, -14.f), body(20.f, -14.f)), 0.f); // before the camera
  EXPECT_EQ(inside(body(0.f, -2.f), body(0.f, -1.5f)), 0.f);     // inside him in both ticks, as the game has it
  EXPECT_EQ(inside(body(20.f, -4.f), body(24.f, -2.f)), 0.f);    // to one side
}

// In a camera's own move the floor stands still, whoever walks on it; put in another place, nothing does.
TEST(ReplayCuts, NothingStoodStillInAnotherPlace) {
  using aurora::gx::replay::testing::stood_still;
  const std::vector<Draw> before{{{0.f, 0.f, -50.f}, 5.f, 1}, {{10.f, 0.f, -60.f}, 5.f, 1}};
  const std::vector<Draw> walked{{{-57.f, 0.f, -50.f}, 5.f, 1}, {{-40.f, 0.f, -60.f}, 5.f, 1}};
  const std::vector<Draw> placed{{{30.f, 0.f, -50.f}, 5.f, 1}, {{-20.f, 0.f, -40.f}, 5.f, 1}};
  EXPECT_TRUE(stood_still(before, walked, 57.f));
  EXPECT_FALSE(stood_still(before, placed, 57.f));
  auto held = walked; // a sword that goes with its fighter, who stood on his spot: no floor
  held.resize(1);
  held[0].item = 2;
  held[0].with = 1;
  EXPECT_FALSE(stood_still({before.begin(), 1}, held, 57.f));
}

// Aika comes into the picture, and the last tick drew half of her (the opening, tick 22124): the pieces it did not draw
// go half way with her, by their poses or by her own move.
TEST(ReplayPoses, PiecesWithoutAPartnerGoWithTheirBody) {
  const auto half = aurora::gx::replay::testing::filled(8.f);
  ASSERT_EQ(half.size(), 3u);
  EXPECT_NEAR(half[0][0], 4.f, 1e-4f);
  EXPECT_NEAR(half[1][0], 4.f, 1e-4f);
  EXPECT_NEAR(half[1][1], 3.f, 1e-4f);
  EXPECT_NEAR(half[2][0], 4.f, 1e-4f);
  EXPECT_NEAR(half[2][2], -50.f, 1e-4f);
}

// The scene after a special move: the fighter stands in his place again, on the other side of the deck (the late game's
// moves with 0,1,2,3, tick 17717).
TEST(ReplayCuts, ABodyPutElsewhereWentSeveralTimesItsSize) {
  using aurora::gx::replay::testing::body_went;
  const auto body = [](float x) {
    std::vector<Draw> draws{{{x, 4.f, -50.f}, 2.f, 1}, {{x, -4.f, -50.f}, 2.f, 2}};
    draws[0].item = draws[1].item = 1;
    return draws;
  };
  // The camera goes 57 to the side.
  EXPECT_NEAR(body_went(body(10.f), body(-47.f), 57.f), 0.f, 1e-4f);  // he stood
  EXPECT_NEAR(body_went(body(10.f), body(-44.f), 57.f), 0.5f, 1e-4f); // he ran 3, half his size
  EXPECT_NEAR(body_went(body(10.f), body(13.f), 57.f), 10.f, 1e-4f);  // he was put 60 away
  auto blade = body(13.f);                                            // what he carries is not asked
  blade[0].with = blade[1].with = 2;
  EXPECT_EQ(body_went(body(10.f), blade, 57.f), 0.f);
  // Far for its size and in units both, whoever else went further for his size alone.
  using aurora::gx::replay::testing::body_jumped;
  EXPECT_TRUE(body_jumped(body(10.f), body(13.f), 57.f));
  // A room that comes back round a camera that stands, and the tick after a cut; a shell in flight has neither.
  EXPECT_TRUE(body_jumped(body(10.f), body(70.f), 0.f, 0.3f, false));
  EXPECT_TRUE(body_jumped(body(10.f), body(70.f), 0.f, 0.f, false, true));
  EXPECT_FALSE(body_jumped(body(10.f), body(70.f), 0.f, 0.08f, false));
  EXPECT_TRUE(body_jumped(body(10.f), body(13.f), 57.f, 0.08f));
  EXPECT_FALSE(body_jumped(body(10.f), body(13.f), 57.f, 0.f));
  EXPECT_FALSE(body_jumped(body(10.f), body(-39.f), 57.f)); // 8 units, 1.3 of his size
  // A large one goes 25 units, 0.6 of its size: only in the tick after a cut is it put elsewhere.
  const auto worm = [](float x) {
    Draw draw{{x, 0.f, -90.f}, 40.f, 1};
    draw.item = 1;
    return std::vector<Draw>{draw};
  };
  EXPECT_NEAR(body_went(worm(0.f), worm(25.f), 0.f), 0.625f, 1e-4f);
  EXPECT_TRUE(body_jumped(worm(0.f), worm(25.f), 0.f, 0.f, false, true));
  EXPECT_FALSE(body_jumped(worm(0.f), worm(25.f), 0.f, 0.3f, true, false));
  const auto with_a_guard = [&](std::vector<Draw> bodies, float x) {
    Draw guard{{x, 0.f, -90.f}, 25.f, 3};
    guard.item = 2;
    bodies.push_back(guard);
    return bodies;
  };
  EXPECT_TRUE(body_jumped(with_a_guard(body(10.f), 0.f), with_a_guard(body(-37.f), -27.f), 57.f));
}

using aurora::gx::replay::testing::new_shot_cuts;

// Another shot of things that were not drawn before, after a flash that left little to go: none has a last place.
TEST(ReplayCuts, APictureOfNewThingsIsACutWhenTheCameraMoves) {
  const std::vector<u32> flash{1, 2};
  const std::vector<u32> shot{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  EXPECT_TRUE(new_shot_cuts(flash, shot, 5.f, 0.f));
  EXPECT_TRUE(new_shot_cuts(flash, shot, 0.f, 100.f));
  EXPECT_FALSE(new_shot_cuts(flash, shot, 0.5f, 3.f)); // a large spell begins
  EXPECT_FALSE(new_shot_cuts(shot, shot, 15.f, 300.f)); // a sweep
  EXPECT_FALSE(new_shot_cuts(flash, std::vector<u32>{1, 3, 4, 5}, 5.f, 0.f)); // too few to tell
}

// A battle's quarter turn at 25 to 30 degrees a tick, six ticks running, is a swing, unless the scene comes apart
// (Veltarn's floor). Out of nowhere, or past 30 degrees, it is a cut either way.
TEST(ReplayCuts, AFastSwingIsNoCut) {
  for (const float turn : {25.1f, 27.f, 28.5f}) {
    EXPECT_FALSE(camera_cuts(turn, turn, 100.f, 100.f)) << turn;
    EXPECT_TRUE(camera_cuts(turn, turn, 100.f, 100.f, true)) << turn;
    EXPECT_TRUE(camera_cuts(turn, 0.f, 0.f, 0.f)) << turn;
    EXPECT_FALSE(camera_cuts(turn, 12.f, 100.f, 100.f)) << turn;
  }
  EXPECT_TRUE(camera_cuts(31.f, 29.f, 100.f, 100.f));
}

// The tunnel of session 35 (tick 23,859): the camera is elsewhere, turned the same way.
TEST(ReplayCuts, AFarJumpWithoutATurnIsACut) {
  EXPECT_TRUE(camera_cuts(0.f, 0.f, 2857.71f, 0.f));
  EXPECT_FALSE(camera_cuts(0.f, 0.f, 1500.f, 1400.f)); // fast, but as fast as before
  EXPECT_FALSE(camera_cuts(0.f, 0.f, 400.f, 0.f));
}

// Quake's puffs (tick 52,960 of the zone 2 run): more sprites than every one can be tried against every other, which
// take the texture of the one beside them as they rise. Each keeps its own place.
TEST(ReplaySetsByPlace, ACrowdOfSpritesStaysPut) {
  constexpr int Count = 400; // ten rows of forty round the camera, 23 units from one to the next
  const auto crowd = [](int tick) {
    std::vector<Set> sets;
    for (int k = 0; k < Count; ++k) {
      const float a = static_cast<float>(k % 40) * 0.157080f;
      const float up = static_cast<float>(k / 40) * 20.f - 90.f + 5.f * static_cast<float>(tick);
      sets.push_back({{150.f * std::cos(a), up, 150.f * std::sin(a)}, 100u + static_cast<u64>((k + tick) % 21), 0u});
    }
    return sets;
  };
  const auto wrong = [](const std::vector<s32>& pairs) {
    int count = 0;
    for (size_t i = 0; i < pairs.size(); ++i) {
      count += pairs[i] != static_cast<s32>(i);
    }
    return count;
  };
  EXPECT_EQ(wrong(pair_sets(crowd(0), crowd(1), true, true)), 0);
  EXPECT_GT(wrong(pair_sets(crowd(0), crowd(1))), Count / 2);
  // One goes and another comes 50 units off: the new one is not blended from the place of the one that went.
  auto after = crowd(1);
  after[5].at[1] -= 50.f;
  const auto pairs = pair_sets(crowd(0), after, true, true);
  EXPECT_EQ(pairs[5], -1);
  EXPECT_EQ(wrong(pairs), 1);
}

using aurora::gx::replay::testing::turn_held;

// Eternes' ice (moves 0,1,4,5 with Riselem, tick 16569): shards pointed at both ends, some turned end for end from
// one tick to the next. The caller holds such a one at this tick's turn in the pose, only its place half way.
TEST(ReplayPoses, AShardTurnedEndForEndIsHeldAtItsTurn) {
  // A side of a shard 40 long, its middle at x, turned by `turn` about the axis towards us.
  const auto shard = [](float x, float turn) {
    std::vector<float> at;
    for (const auto& c : {std::array{0.f, 20.f}, std::array{-3.f, 0.f}, std::array{3.f, 0.f}}) {
      at.push_back(x + c[0] * std::cos(turn) - c[1] * std::sin(turn));
      at.push_back(c[0] * std::sin(turn) + c[1] * std::cos(turn));
      at.push_back(-60.f);
    }
    return at;
  };
  constexpr float Half = 3.14159265f;
  EXPECT_TRUE(turn_held(shard(0.f, Half), shard(5.f, 0.f), shard(10.f, 0.f)));
  // Without a pair (its tip went too far for one) the pose alone tells.
  EXPECT_TRUE(turn_held({}, shard(5.f, 0.f), shard(10.f, 0.f)));
  // An arm that swings has its pose on the way: it takes the curve through all three.
  EXPECT_FALSE(turn_held(shard(0.f, 1.f), shard(5.f, 0.5f), shard(10.f, 0.f)));
  EXPECT_FALSE(turn_held({}, shard(5.f, 0.5f), shard(10.f, 0.f)));
  // One that only moved, or hardly turned, does as well.
  EXPECT_FALSE(turn_held(shard(0.f, 0.f), shard(5.f, 0.f), shard(10.f, 0.f)));
}

} // namespace
