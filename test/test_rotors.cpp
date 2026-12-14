#include <gtest/gtest.h>

#include <cmath>

#include <mrs_uav_flightforge_simulator/rotors.h>

using namespace mrs_uav_flightforge_simulator;

namespace
{

// the x500 of mrs_multirotor_simulator: motors FR, RL, FL, RR
const std::vector<MotorAllocation> kX500 = {{-0.707, -0.707, -1.0}, {0.707, 0.707, -1.0}, {0.707, -0.707, 1.0}, {-0.707, 0.707, 1.0}};

// FlightForge's x500 joints prop_rl, prop_rr, prop_fl, prop_fr
const std::vector<std::array<double, 2>> kJoints = {{{-0.188, 0.188}}, {{-0.188, -0.188}}, {{0.188, 0.188}}, {{0.188, -0.188}}};

}  // namespace

TEST(Rotors, X500MotorsLandOnTheirCorners) {
  const auto map = mapRotors(kX500, kJoints);
  ASSERT_TRUE(map);
  EXPECT_EQ(map->joint, (std::vector<size_t>{3, 0, 2, 1}));
}

TEST(Rotors, FrontRightAndRearLeftTurnCounterclockwise) {
  const auto map = mapRotors(kX500, kJoints);
  ASSERT_TRUE(map);
  EXPECT_EQ(map->sense, (std::vector<double>{1.0, 1.0, -1.0, -1.0}));
}

TEST(Rotors, RpmBecomesSignedRadiansPerSecondPerJoint) {
  const auto map = mapRotors(kX500, kJoints);
  ASSERT_TRUE(map);
  const auto w = jointVelocities(*map, {6000.0, 3000.0, 1200.0, 600.0});
  ASSERT_EQ(w.size(), 4u);
  EXPECT_NEAR(w[3], 6000.0 * 2.0 * M_PI / 60.0, 1e-9);
  EXPECT_NEAR(w[0], 3000.0 * 2.0 * M_PI / 60.0, 1e-9);
  EXPECT_NEAR(w[2], -1200.0 * 2.0 * M_PI / 60.0, 1e-9);
  EXPECT_NEAR(w[1], -600.0 * 2.0 * M_PI / 60.0, 1e-9);
}

TEST(Rotors, HoverRpmMatchesTheThrustEquation) {
  // force_constant 2.7087e-7 N per rpm^2 holds a 2 kg x500 at about 4255 rpm, 446 rad/s
  const double rpm = std::sqrt(2.0 * 9.81 / (4.0 * 0.00000027087));
  EXPECT_NEAR(rpm * kRpmToRadS, 445.6, 0.5);
}

TEST(Rotors, HexacopterOnAQuadFrameDoesNotPair) {
  const std::vector<MotorAllocation> hexa = {{1, 0, 1}, {-1, 0, -1}, {-0.5, -0.87, 1}, {0.5, 0.87, -1}, {0.5, -0.87, -1}, {-0.5, 0.87, 1}};
  EXPECT_FALSE(mapRotors(hexa, kJoints));
}

TEST(Rotors, PlusConfigurationIsAmbiguousOnAnXFrame) {
  const std::vector<MotorAllocation> plus = {{0, -1, -1}, {0, 1, -1}, {1, 0, 1}, {-1, 0, 1}};
  EXPECT_FALSE(mapRotors(plus, kJoints));
}

TEST(Rotors, MissingRpmsLeaveTheirJointsStill) {
  const auto map = mapRotors(kX500, kJoints);
  ASSERT_TRUE(map);
  const auto w = jointVelocities(*map, {6000.0});
  EXPECT_EQ(w[0], 0.0);
  EXPECT_NE(w[3], 0.0);
}
