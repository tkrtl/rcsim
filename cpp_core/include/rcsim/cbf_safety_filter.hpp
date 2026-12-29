#pragma once

#include <cstddef>

#include "rcsim/types.hpp"

namespace rcsim {

class CBFSafetyFilter {
public:
    explicit CBFSafetyFilter(const CBFConfigC& cfg);

    CBFResultC filter(
        double steer_nom,
        double accel_nom,
        double speed_mps,
        double s_min,
        double s_max,
        double dt,
        double mu_est,
        double d_left_wall,
        double d_right_wall,
        double d_front_obs,
        double rival_dx,      // ego-frame forward distance (<= 0 disables)
        double rival_dy,      // ego-frame lateral distance
        double rival_vx_rel,  // ego-frame relative vx (rival - ego)
        int32_t has_rival);

private:
    CBFConfigC cfg_;
};

}  // namespace rcsim
