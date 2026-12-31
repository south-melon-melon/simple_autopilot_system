cmake_minimum_required(VERSION 3.8)
project(autopilot_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

set(MSG_FILES
  "msg/Object3D.msg"
  "msg/Object3DArray.msg"
  "msg/BevGrid.msg"
  "msg/Lane.msg"
  "msg/LaneArray.msg"
  "msg/EgoState.msg"
  "msg/PlanState.msg"
  "msg/ControlCommand.msg"
  "msg/TrafficLight.msg"
  "msg/TrafficLightArray.msg"
  "msg/ModuleStatus.msg"
  "msg/WorldObject.msg"
  "msg/WorldObjects.msg"
  "msg/WorldLanes.msg"
  "msg/WorldBevGrid.msg"
  "msg/PredictedObject.msg"
  "msg/PredictionResult.msg"
  "msg/VehicleUiCommand.msg"
  "msg/DrivingIntent.msg"
  "msg/IntentSupport.msg"
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/msg/local_msgs.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/msg/local_msgs.cmake")
endif()
rosidl_generate_interfaces(${PROJECT_NAME} ${MSG_FILES}
  DEPENDENCIES std_msgs
)

ament_package()
