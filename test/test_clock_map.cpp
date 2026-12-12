#include <gtest/gtest.h>

#include <random>
#include <vector>

#include <mrs_uav_flightforge_simulator/clock_map.h>

using namespace mrs_uav_flightforge_simulator;

namespace
{

// FlightForge renders at 30 Hz of its own time; the ROS clock runs at `ratio` of it; samples once a second with jitter.
// Returns the ROS stamps of the frames in [from, to) s of FlightForge time and the largest error against the true ROS time.
struct Run
{
  std::vector<double> stamps;
  double              max_error = 0;
};

Run simulate(double ratio, double from, double to, double jitter = 0.0, unsigned seed = 1) {
  std::mt19937                     rng(seed);
  std::uniform_real_distribution<> noise(-jitter, jitter);
  ClockMap                         map;
  Run                              run;
  const double                     ros0 = 100.0, ff0 = 3.0;
  for (int k = 0; k < int(to * 30); k++) {
    const double ff = ff0 + k / 30.0;
    if (k % 30 == 0) {
      map.sample(ros0 + ratio * (ff - ff0) + noise(rng), ff);
    }
    if (k / 30.0 >= from) {
      const double ros = map.toRos(ff);
      run.stamps.push_back(ros);
      run.max_error = std::max(run.max_error, std::abs(ros - (ros0 + ratio * (ff - ff0))));
    }
  }
  return run;
}

bool increasing(const std::vector<double>& v) {
  for (size_t i = 1; i < v.size(); i++) {
    if (!(v[i] > v[i - 1])) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST(ClockMap, SameRateIsAnOffset) {
  const auto run = simulate(1.0, 0, 30);
  EXPECT_TRUE(increasing(run.stamps));
  EXPECT_LT(run.max_error, 1e-9);
}

TEST(ClockMap, SlowRosClockStaysIncreasing) {
  // the node at half of FlightForge's rate: an offset alone stepped back 0.5 s every second
  for (const double ratio : {0.5, 0.7, 0.9, 1.3}) {
    const auto run = simulate(ratio, 0, 90);
    EXPECT_TRUE(increasing(run.stamps)) << ratio;
    const auto late = simulate(ratio, 20, 90);
    EXPECT_LT(late.max_error, 0.01) << ratio;
  }
}

TEST(ClockMap, JitteryRoundTripsStayIncreasing) {
  for (unsigned seed = 1; seed <= 5; seed++) {
    const auto run = simulate(0.6, 0, 90, 0.01, seed);
    EXPECT_TRUE(increasing(run.stamps)) << seed;
    EXPECT_LT(simulate(0.6, 20, 90, 0.01, seed).max_error, 0.03) << seed;
  }
}

TEST(ClockMap, JumpsReset) {
  ClockMap map;
  EXPECT_FALSE(map.valid());
  map.sample(10.0, 1.0);
  EXPECT_TRUE(map.valid());
  EXPECT_DOUBLE_EQ(map.toRos(1.5), 10.5);
  map.sample(50.0, 2.0);  // ROS time jumped
  EXPECT_DOUBLE_EQ(map.toRos(2.0), 50.0);
  map.sample(51.0, 0.5);  // FlightForge time went back: a new world
  EXPECT_DOUBLE_EQ(map.toRos(0.5), 51.0);
  EXPECT_DOUBLE_EQ(map.drift(), 0.0);
}

TEST(ClockMap, PausedSamplesKeepTheMap) {
  ClockMap map;
  map.sample(10.0, 1.0);
  map.sample(11.0, 2.0);
  const double before = map.toRos(2.5);
  map.sample(11.05, 2.05);  // 50 ms later: no rate information
  EXPECT_DOUBLE_EQ(map.toRos(2.5), before);
}

TEST(ClockMap, LockstepSetIsExact) {
  ClockMap map;
  map.sample(10.0, 1.0);
  map.sample(10.5, 2.0);
  map.set(20.0, 3.0);
  EXPECT_DOUBLE_EQ(map.toRos(3.0), 20.0);
  EXPECT_DOUBLE_EQ(map.drift(), 0.0);
}
