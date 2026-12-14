#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace mrs_uav_flightforge_simulator
{

// the MRS models' force_constant multiplies the square of revolutions per minute
constexpr double kRpmToRadS = 2.0 * 3.14159265358979323846 / 60.0;

// a motor's column of the MRS allocation matrix, the rows that carry roll, pitch and yaw torque
struct MotorAllocation
{
  double roll;
  double pitch;
  double yaw;
};

struct RotorMap
{
  std::vector<size_t> joint;  // per motor, its propeller joint
  std::vector<double> sense;  // per motor, +1 counterclockwise seen from above
  size_t              joints = 0;
};

// pairs motors with propeller joints (x, y in the body frame, FLU) by bearing; empty when they do not pair one to one
std::optional<RotorMap> mapRotors(const std::vector<MotorAllocation>& motors, const std::vector<std::array<double, 2>>& joints);

// rad/s per joint, counterclockwise seen from above
std::vector<double> jointVelocities(const RotorMap& map, const std::vector<double>& motor_rpm);

}  // namespace mrs_uav_flightforge_simulator
