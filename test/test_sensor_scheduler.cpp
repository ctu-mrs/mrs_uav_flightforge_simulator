#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <thread>

#include <mrs_uav_flightforge_simulator/sensor_scheduler.h>

using namespace mrs_uav_flightforge_simulator;

namespace
{

std::vector<ScheduledSensor> rates(std::initializer_list<double> hz) {
  std::vector<ScheduledSensor> out;
  for (double r : hz) {
    out.push_back(ScheduledSensor{r, 0.0, false});
  }
  return out;
}

}  // namespace

TEST(Scheduler, ExactCountsOverTenSeconds) {
  auto             sensors = rates({5.0, 10.0, 30.0, 100.0});
  std::vector<int> counts(4, 0);
  for (int step = 0; step <= 1000; step++) {
    for (size_t i : dueSensors(step * 0.01, sensors)) {
      counts[i]++;
    }
  }
  EXPECT_EQ(counts[0], 51);
  EXPECT_EQ(counts[1], 101);
  EXPECT_EQ(counts[2], 301);
  EXPECT_EQ(counts[3], 1001);
}

TEST(Scheduler, StallYieldsOneDispatch) {
  auto sensors = rates({10.0});
  dueSensors(0.0, sensors);
  const auto due = dueSensors(1.0, sensors);
  ASSERT_EQ(due.size(), 1u);
  EXPECT_NEAR(sensors[0].next_due, 1.1, 1e-9);
  EXPECT_TRUE(dueSensors(1.05, sensors).empty());
}

TEST(Scheduler, BusySensorSkipsSlot) {
  auto sensors    = rates({10.0});
  sensors[0].busy = true;
  EXPECT_TRUE(dueSensors(0.0, sensors).empty());
  EXPECT_NEAR(sensors[0].next_due, 0.1, 1e-9);
  sensors[0].busy = false;
  EXPECT_TRUE(dueSensors(0.05, sensors).empty());
  EXPECT_EQ(dueSensors(0.1, sensors).size(), 1u);
}

TEST(Scheduler, NotDueBeforeItsTime) {
  auto sensors = rates({30.0});
  EXPECT_EQ(dueSensors(0.0, sensors).size(), 1u);
  EXPECT_TRUE(dueSensors(0.01, sensors).empty());
  EXPECT_TRUE(dueSensors(0.02, sensors).empty());
  EXPECT_EQ(dueSensors(0.04, sensors).size(), 1u);
}

TEST(Barrier, WaitsForEveryFetchInAnyOrder) {
  FetchBarrier barrier;
  barrier.add();
  barrier.add();
  barrier.add();

  std::atomic<int> finished{0};

  std::vector<std::thread> workers;
  for (int delay_ms : {30, 5, 15}) {
    workers.emplace_back([&, delay_ms]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      finished++;
      barrier.done();
    });
  }

  EXPECT_TRUE(barrier.wait(2.0));
  EXPECT_EQ(finished.load(), 3);

  for (auto& w : workers) {
    w.join();
  }
}

TEST(Barrier, EmptyDoesNotBlock) {
  FetchBarrier barrier;
  EXPECT_TRUE(barrier.wait(0.0));
}

TEST(Barrier, TimesOutOnAStuckFetch) {
  FetchBarrier barrier;
  barrier.add();
  EXPECT_FALSE(barrier.wait(0.02));
  barrier.done();
  EXPECT_TRUE(barrier.wait(0.0));
}

TEST(Stride, FollowsTheFastestSensorWithARenderFloor) {
  EXPECT_EQ(lockstepStride(100.0, 0.0), 3);
  EXPECT_EQ(lockstepStride(100.0, 10.0), 3);
  EXPECT_EQ(lockstepStride(100.0, 30.0), 3);
  EXPECT_EQ(lockstepStride(100.0, 50.0), 2);
  EXPECT_EQ(lockstepStride(100.0, 100.0), 1);
  EXPECT_EQ(lockstepStride(100.0, 200.0), 1);
  EXPECT_EQ(lockstepStride(400.0, 100.0), 4);
  EXPECT_EQ(lockstepStride(10.0, 0.0), 1);
}

TEST(Stride, SensorRateHoldsOnACoarserGrid) {
  auto sensors = rates({30.0});
  int  count   = 0;
  for (int step = 0; step <= 3333; step++) {
    count += dueSensors(step * 0.03, sensors).size();
  }
  EXPECT_NEAR(count, 3000, 1);
}

TEST(ClockGrid, NeedsAWholeNumberOfTicksPerPhysicsStep) {
  EXPECT_TRUE(lockstepClockValid(400.0, 100.0));
  EXPECT_TRUE(lockstepClockValid(300.0, 100.0));
  EXPECT_TRUE(lockstepClockValid(100.0, 100.0));
  EXPECT_FALSE(lockstepClockValid(250.0, 100.0));
  EXPECT_FALSE(lockstepClockValid(150.0, 100.0));
}

namespace
{

// the node's lockstep loop: a 1600 Hz timer, a tick costs one timer period, a Step every `ticks` ticks costs cost(wall);
// returns the sim time per wall time over 1 s windows (after the first second)
std::vector<double> paceRun(const std::function<double(double)>& cost, double rtf = 1.0, double seconds = 20.0) {
  const double  clock = 400, timer = 1.0 / 1600;
  const int     ticks = 12;  // 100 Hz physics, a Step every 3 steps
  LockstepPacer pacer;
  double        wall = 0, sim = 0;
  int           n    = 0;
  std::vector<std::pair<double, double>> trace;
  while (wall < seconds) {
    if (!pacer.tryTick(wall, clock, rtf, ticks)) {
      wall += timer;
      continue;
    }
    sim += 1.0 / clock;
    wall += timer;
    if (++n % ticks == 0) {
      const double c = cost(wall);
      wall += c;
      pacer.stepped(c);
    }
    trace.emplace_back(wall, sim);
  }
  std::vector<double> rates;
  size_t              j = 0;
  for (double t = 1.0; t + 1.0 < seconds; t += 1.0) {
    while (j < trace.size() && trace[j].first < t) j++;
    size_t k = j;
    while (k < trace.size() && trace[k].first < t + 1.0) k++;
    if (k < trace.size() && j > 0) {
      rates.push_back((trace[k].second - trace[j].second) / (trace[k].first - trace[j].first));
    }
  }
  return rates;
}

}  // namespace

TEST(LockstepPacer, FastStepsRunAtTheRtf) {
  for (const double rtf : {1.0, 0.5}) {
    for (const double r : paceRun([](double) { return 0.01; }, rtf)) {
      EXPECT_NEAR(r, rtf, 0.03 * rtf);
    }
  }
}

TEST(LockstepPacer, VaryingStepsNeverRaceAhead) {
  // Steps of 10-60 ms: the old pacing replayed its backlog at up to 1.34x
  for (const double r : paceRun([](double w) { return 0.035 + 0.025 * std::sin(3 * w); })) {
    EXPECT_LT(r, 1.03);
  }
}

TEST(LockstepPacer, AStallIsNotCaughtUp) {
  // a 0.3 s Step every 2 s, 60 ms otherwise (slower than real time): never above what 60 ms Steps alone allow
  double steady = 0;
  for (const double r : paceRun([](double) { return 0.06; })) {
    steady = std::max(steady, r);
  }
  for (const double r : paceRun([](double w) { return 0.06 + (std::fmod(w, 2.0) < 0.07 ? 0.3 : 0.0); })) {
    EXPECT_LE(r, 1.03 * steady);  // the windows split the cycles a little differently around a stall
  }
}
