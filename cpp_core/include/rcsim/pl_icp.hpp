#pragma once

#include <cstdint>

#include "rcsim/types.hpp"

namespace rcsim {

// Compiled C++17 2D hybrid point-to-line / point-to-point Huber Gauss-Newton ICP
// matching slam_graph.py's ScanMatcher2D.match.
PLICPResultC pl_icp_match_2d(
    const double* src_xy,          // [n_src * 2]
    int32_t n_src,
    const double* dst_xy,          // [n_dst * 2]
    int32_t n_dst,
    const double* dst_normals,     // optional [n_dst * 2]
    const uint8_t* dst_has_normal, // optional [n_dst]
    double init_x,
    double init_y,
    double init_theta,
    const PLICPConfigC& cfg,
    double max_corr_override = -1.0,
    int32_t enforce_gate = 1);

}  // namespace rcsim
