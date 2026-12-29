cmake_minimum_required(VERSION 3.16)
project(rcsim_f1tenth_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(ackermann_msgs REQUIRED)

add_executable(f1tenth_race_node
    ${CMAKE_CURRENT_SOURCE_DIR}/src/f1tenth_race_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ekf_6state.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/safety_shield.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/sqp_mpcc_7state.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cbf_safety_filter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/amcl_localizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/pl_icp.cpp
)
target_include_directories(f1tenth_race_node PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_compile_options(f1tenth_race_node PRIVATE -O3 -Wall -Wextra)
ament_target_dependencies(f1tenth_race_node rclcpp sensor_msgs nav_msgs ackermann_msgs)

install(TARGETS f1tenth_race_node DESTINATION lib/${PROJECT_NAME})
ament_package()
