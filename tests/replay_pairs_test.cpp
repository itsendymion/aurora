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

using aurora::gx::replay::testing::camera_cuts;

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

} // namespace
