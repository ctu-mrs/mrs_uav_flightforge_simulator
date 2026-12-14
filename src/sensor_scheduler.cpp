#include <mrs_uav_flightforge_simulator/sensor_scheduler.h>

#include <algorithm>
#include <cmath>

namespace mrs_uav_flightforge_simulator
{

/* lockstepStride() //{ */

int lockstepStride(double simulation_rate, double highest_sensor_rate) {
  return std::max(1, int(std::floor(simulation_rate / std::max(highest_sensor_rate, 30.0))));
}

//}

/* lockstepClockValid() //{ */

bool lockstepClockValid(double clock_rate, double simulation_rate) {
  const double ticks = clock_rate / simulation_rate;
  return ticks >= 1.0 && std::abs(ticks - std::round(ticks)) < 1e-6;
}

//}

/* LockstepPacer //{ */

bool LockstepPacer::tryTick(double wall, double clock_rate, double rtf, int ticks_per_cycle) {

  const int    ticks  = std::max(1, ticks_per_cycle);
  const double target = ticks / (clock_rate * std::max(rtf, 1e-3));  // a cycle's real-time length

  if (cycle_start_) {
    if (wall < cycle_started_ + target) {
      return false;
    }
    // a cycle only a tick late keeps the grid (timer granularity would otherwise slow the clock); a later one restarts it
    const double due = cycle_started_ + target;
    cycle_start_     = false;
    cycle_started_   = wall - due < target / ticks ? due : wall;
    next_            = wall;
  } else if (wall < next_) {
    return false;
  }

  next_ = std::max(next_ + std::max(0.0, target - cost_) / ticks, wall);
  return true;
}

void LockstepPacer::stepped(double cost) {
  cost_        = 0.8 * cost_ + 0.2 * std::max(0.0, cost);
  cycle_start_ = true;
}

//}

/* dueSensors() //{ */

std::vector<size_t> dueSensors(double sim_time, std::vector<ScheduledSensor>& sensors) {

  std::vector<size_t> due;

  for (size_t i = 0; i < sensors.size(); i++) {

    ScheduledSensor& s = sensors[i];

    if (s.rate <= 0) {
      continue;
    }

    const double period = 1.0 / s.rate;

    if (sim_time - s.next_due > period) {
      s.next_due = sim_time;
    }

    if (sim_time + 1e-9 < s.next_due) {
      continue;
    }

    s.next_due += period;

    if (!s.busy) {
      due.push_back(i);
    }
  }

  return due;
}

//}

}  // namespace mrs_uav_flightforge_simulator
