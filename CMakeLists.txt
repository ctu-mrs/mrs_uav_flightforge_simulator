cmake_minimum_required(VERSION 3.20)
project(mrs_uav_flightforge_simulator)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# set the compile options to show code warnings
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

add_compile_options(-Wno-missing-braces)

# 1 == use rclcpp::Timer implementation
# 0 == use MRS's thread timer implementation
set(USE_ROS_TIMER 0)

if(${USE_ROS_TIMER})
  MESSAGE(WARNING "[mrs_uav_flightforge_simulator]: Compiling with ROS Timers. This can cause high CPU load in runtime.")
endif()

if(ENABLE_COVERAGE)
  message(WARNING "building for coverage, the performance might be limited")

  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} --coverage -fprofile-arcs")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --coverage -fprofile-arcs")

  add_definitions("-O1")
  add_definitions("-g")
endif()

set(DEPENDENCIES
  rclcpp
  rclcpp_components
  Eigen3
  mrs_lib
  mrs_msgs
  mrs_uav_hw_api
  mrs_multirotor_simulator
  nav_msgs
  rosgraph_msgs
  sensor_msgs
  std_msgs
  std_srvs
  diagnostic_msgs
  image_transport
  cv_bridge
  pcl_ros
  pcl_conversions
  geometry_msgs
  backward_ros
  rosidl_default_generators
  event_camera_msgs
  event_camera_codecs
)

set(TARGETS
  rclcpp::rclcpp
  rclcpp_components::component
  Eigen3::Eigen
  mrs_lib::mrs_lib
  ${mrs_msgs_TARGETS}
  mrs_uav_hw_api::mrs_uav_hw_api
  mrs_multirotor_simulator::MrsMultirotorSimulator_Simulator
  ${nav_msgs_TARGETS}
  ${rosgraph_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  image_transport::image_transport
  cv_bridge::cv_bridge
  pcl_ros::pcl_ros_tf
  pcl_conversions::pcl_conversions
  ${geometry_msgs_TARGETS}
  # Backward::Backward
  # rosidl_default_generators
)

set(LIBRARIES
  MrsUavFlightforgeSimulator_FlightforgeConnector
  MrsUavFlightforgeSimulator_Sensors
  MrsUavFlightforgeSimulator_FlightforgeSimulator
  MrsUavFlightforgeSimulator_HwApiPlugin
)

foreach(DEP IN LISTS DEPENDENCIES)
  find_package(${DEP} REQUIRED)
endforeach()

find_package(yaml-cpp REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/SetOrientation.srv"
  "msg/InstanceMap.msg"
  DEPENDENCIES geometry_msgs std_msgs
)

rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

include_directories(
  include
  ${rclcpp_INCLUDE_DIRS}
  ${mrs_lib_INCLUDE_DIRS}
  ${mrs_multirotor_simulator_INCLUDE_DIRS}
  ${mrs_uav_hw_api_INCLUDE_DIRS}
)

# Backwards compatibility fix for ROS2 Jazzy
if(NOT TARGET pcl_conversions::pcl_conversions AND pcl_conversions_FOUND)
  add_library(pcl_conversions::pcl_conversions INTERFACE IMPORTED)
  set_target_properties(pcl_conversions::pcl_conversions PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${pcl_conversions_INCLUDE_DIRS}"
    INTERFACE_LINK_LIBRARIES "${pcl_conversions_LIBRARIES}"
  )
endif()

## | --------------------- FlightForge connector --------------------- |

add_library(MrsUavFlightforgeSimulator_FlightforgeConnector SHARED
  src/flight_forge_connector/connection.cpp
  src/flight_forge_connector/robot_client.cpp
  src/flight_forge_connector/simulator_client.cpp
)

## | ------------------------- Sensors ------------------------ |

add_library(MrsUavFlightforgeSimulator_Sensors SHARED
  src/sensor_config.cpp
  src/sensor_conversions.cpp
  src/sensor_scheduler.cpp
  src/ground.cpp
  src/world.cpp
)

target_link_libraries(MrsUavFlightforgeSimulator_Sensors
  ${cpp_typesupport_target}
  yaml-cpp
)

target_link_libraries(MrsUavFlightforgeSimulator_Sensors
  rclcpp::rclcpp
  rclcpp_components::component
  Eigen3::Eigen
  mrs_lib::mrs_lib
  ${mrs_msgs_TARGETS}
  mrs_uav_hw_api::mrs_uav_hw_api
  mrs_multirotor_simulator::MrsMultirotorSimulator_Simulator
  ${nav_msgs_TARGETS}
  ${rosgraph_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  image_transport::image_transport
  cv_bridge::cv_bridge
  pcl_ros::pcl_ros_tf
  pcl_conversions::pcl_conversions
  ${geometry_msgs_TARGETS}
  ${event_camera_msgs_TARGETS}
  event_camera_codecs::codec
)

## | ------------------------ FlightForge Simulator ----------------------- |

add_library(MrsUavFlightforgeSimulator_FlightforgeSimulator SHARED
  src/flightforge_simulator.cpp
)

target_link_libraries(MrsUavFlightforgeSimulator_FlightforgeSimulator
  MrsUavFlightforgeSimulator_FlightforgeConnector
  MrsUavFlightforgeSimulator_Sensors
  ${cpp_typesupport_target}
)

target_link_libraries(MrsUavFlightforgeSimulator_FlightforgeSimulator
  ${TARGETS}
)

rclcpp_components_register_nodes(MrsUavFlightforgeSimulator_FlightforgeSimulator PLUGIN "mrs_uav_flightforge_simulator::FlightforgeSimulator" EXECUTABLE MrsUavFlightforgeSimulator_FlightforgeSimulator)

target_compile_definitions(MrsUavFlightforgeSimulator_FlightforgeSimulator PRIVATE USE_ROS_TIMER=${USE_ROS_TIMER})

## | ---------------------- HW Api Plugin --------------------- |

add_library(MrsUavFlightforgeSimulator_HwApiPlugin SHARED
  src/hw_api_plugin.cpp
)

target_link_libraries(MrsUavFlightforgeSimulator_HwApiPlugin
  ${TARGETS}
)

target_compile_definitions(MrsUavFlightforgeSimulator_HwApiPlugin PRIVATE USE_ROS_TIMER=${USE_ROS_TIMER})

## --------------------------------------------------------------
## |                       Export plugins                       |
## --------------------------------------------------------------

pluginlib_export_plugin_description_file(mrs_uav_hw_api plugins.xml)

## --------------------------------------------------------------
## |                           testing                          |
## --------------------------------------------------------------

if(ENABLE_TESTS)
  add_subdirectory(test)
endif()

## --------------------------------------------------------------
## |                           Install                          |
## --------------------------------------------------------------

ament_export_libraries(
  ${LIBRARIES}
)

install(
  TARGETS ${LIBRARIES}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include
  DESTINATION .
)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY tmux
  USE_SOURCE_PERMISSIONS
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY srv
  DESTINATION share/${PROJECT_NAME}
)

## --------------------------------------------------------------
## |                            Tests                           |
## --------------------------------------------------------------

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_sensors
    test/test_sensor_config.cpp
    test/test_image_conversions.cpp
    test/test_lidar_conversions.cpp
    test/test_event_conversions.cpp
    test/test_sensor_scheduler.cpp
    test/test_ground.cpp
    test/test_world.cpp
  )

  target_link_libraries(test_sensors
    MrsUavFlightforgeSimulator_Sensors
    yaml-cpp
  )

  target_link_libraries(test_sensors
    rclcpp::rclcpp
    rclcpp_components::component
    Eigen3::Eigen
    mrs_lib::mrs_lib
    ${mrs_msgs_TARGETS}
    mrs_uav_hw_api::mrs_uav_hw_api
    mrs_multirotor_simulator::MrsMultirotorSimulator_Simulator
    ${nav_msgs_TARGETS}
    ${rosgraph_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS}
    ${std_srvs_TARGETS}
    ${diagnostic_msgs_TARGETS}
    image_transport::image_transport
    cv_bridge::cv_bridge
    pcl_ros::pcl_ros_tf
    pcl_conversions::pcl_conversions
    ${geometry_msgs_TARGETS}
    ${event_camera_msgs_TARGETS}
    event_camera_codecs::codec
  )

  target_compile_definitions(test_sensors PRIVATE TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")
endif()

ament_export_include_directories(
  include
)

ament_export_targets(
  export_${PROJECT_NAME} HAS_LIBRARY_TARGET
)

ament_export_dependencies(
  ${DEPENDENCIES}
)

ament_package()
