#pragma once

#include <algorithm>
#include <cmath>

namespace mrs_uav_flightforge_simulator
{

// FlightForge's world time -> ROS sim time, free running: ros = ff + offset + drift * (ff - anchor).
//
// The two clocks need not run at the same rate (the node may not reach the RTF FlightForge is dilated to). An offset
// alone, re-estimated once a second, then steps back by a second's drift at every sample, and the frames after the step
// stamp older than ones already published (the node drops those: bursts of frames, then gaps). The drift term follows
// the rate difference, and the sample's error is folded into the drift over the next interval instead of stepping, so
// the map stays continuous and increasing.
class ClockMap {

public:
  // lockstep: the step's stamps, exactly
  void set(double ros, double ff) {
    anchor_ff_ = ff;
    offset_    = ros - ff;
    drift_     = 0.0;
    rate_      = 0.0;
    have_rate_ = false;
    prev_ros_  = ros;
    prev_ff_   = ff;
    valid_     = true;
  }

  // a (ROS, FlightForge) time pair, about once a second; ros is the ROS time at the moment ff was read
  void sample(double ros, double ff) {

    if (!valid_ || ff < prev_ff_ || std::abs(ros - toRos(ff)) > max_error_) {  // the first, a world reload, a jump
      set(ros, ff);
      return;
    }

    const double dff = ff - prev_ff_;

    if (dff < min_interval_) {  // paused, or too close to the last sample to say anything about the rate
      return;
    }

    const double measured = ((ros - prev_ros_) - dff) / dff;  // d(offset) / d(ff)
    rate_                 = have_rate_ ? (1.0 - rate_gain_) * rate_ + rate_gain_ * measured : measured;
    have_rate_            = true;
    prev_ros_             = ros;
    prev_ff_              = ff;

    // continue from where the map is now, and steer the error away over the next interval
    const double here  = toRos(ff);
    const double error = ros - here;

    anchor_ff_ = ff;
    offset_    = here - ff;
    drift_     = std::clamp(rate_ + error_gain_ * error / dff, -0.9, 10.0);
  }

  double toRos(double ff) const {
    return ff + offset_ + drift_ * (ff - anchor_ff_);
  }

  bool valid() const {
    return valid_;
  }

  // ROS seconds per FlightForge second, minus one
  double drift() const {
    return drift_;
  }

private:
  static constexpr double max_error_    = 1.0;  // [s]
  static constexpr double min_interval_ = 0.2;  // [s] of FlightForge time
  static constexpr double rate_gain_    = 0.3;
  static constexpr double error_gain_   = 0.5;

  bool   valid_     = false;
  bool   have_rate_ = false;
  double anchor_ff_ = 0.0;
  double offset_    = 0.0;
  double drift_     = 0.0;
  double rate_      = 0.0;
  double prev_ros_  = 0.0;
  double prev_ff_   = 0.0;
};

}  // namespace mrs_uav_flightforge_simulator
