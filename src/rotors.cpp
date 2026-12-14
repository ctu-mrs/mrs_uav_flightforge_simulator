#include <mrs_uav_flightforge_simulator/rotors.h>

#include <cmath>

namespace mrs_uav_flightforge_simulator
{

/* mapRotors() //{ */

std::optional<RotorMap> mapRotors(const std::vector<MotorAllocation>& motors, const std::vector<std::array<double, 2>>& joints) {

  if (motors.empty() || motors.size() != joints.size()) {
    return std::nullopt;
  }

  RotorMap map;
  map.joints = joints.size();

  std::vector<bool> taken(joints.size(), false);
  const double      tolerance = M_PI / static_cast<double>(motors.size());

  for (const auto& motor : motors) {

    // thrust along +z at (x, y) gives roll torque y * f and pitch torque -x * f
    const double bearing = std::atan2(motor.roll, -motor.pitch);

    size_t best     = 0;
    double best_off = M_PI;

    for (size_t j = 0; j < joints.size(); j++) {
      const double off = std::abs(std::remainder(std::atan2(joints[j][1], joints[j][0]) - bearing, 2.0 * M_PI));
      if (off < best_off) {
        best     = j;
        best_off = off;
      }
    }

    if (best_off >= tolerance || taken[best] || motor.yaw == 0.0) {
      return std::nullopt;
    }

    taken[best] = true;
    map.joint.push_back(best);
    // the body takes the reaction torque, opposite to the rotor's spin
    map.sense.push_back(motor.yaw > 0.0 ? -1.0 : 1.0);
  }

  return map;
}

//}

/* jointVelocities() //{ */

std::vector<double> jointVelocities(const RotorMap& map, const std::vector<double>& motor_rpm) {

  std::vector<double> out(map.joints, 0.0);

  for (size_t m = 0; m < map.joint.size() && m < motor_rpm.size(); m++) {
    out[map.joint[m]] = map.sense[m] * motor_rpm[m] * kRpmToRadS;
  }

  return out;
}

//}

}  // namespace mrs_uav_flightforge_simulator
