cmake_minimum_required(VERSION 3.16)
project(rcsim_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(rcsim_core SHARED
    src/ekf_6state.cpp
    src/dare_lqr_4state.cpp
    src/safety_shield.cpp
    src/sqp_mpcc_7state.cpp
    src/cbf_safety_filter.cpp
    src/amcl_localizer.cpp
    src/pl_icp.cpp
    src/c_api.cpp
)

target_include_directories(rcsim_core PUBLIC include)
target_compile_options(rcsim_core PRIVATE -O3 -Wall -Wextra)
