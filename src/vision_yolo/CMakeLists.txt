cmake_minimum_required(VERSION 3.10)
project(vision_yolo)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(arm_msg REQUIRED)
find_package(target_msg REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(OpenMP REQUIRED)

# ncnn 源码根目录 (静态链接, 无需 make install)
set(NCNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/ncnn"
    CACHE PATH "ncnn source root")
if(NOT EXISTS "${NCNN_ROOT}/build/src/libncnn.a")
  message(FATAL_ERROR "libncnn.a not found: ${NCNN_ROOT}/build/src/libncnn.a")
endif()

add_executable(yolo_detector_node src/yolo_detector_node.cpp)
target_include_directories(yolo_detector_node PRIVATE
  "${NCNN_ROOT}/src"
  "${NCNN_ROOT}/build/src"
)
target_link_libraries(yolo_detector_node
  "${NCNN_ROOT}/build/src/libncnn.a"
  ${OpenCV_LIBS}
  OpenMP::OpenMP_CXX
)
ament_target_dependencies(yolo_detector_node
  rclcpp sensor_msgs std_msgs cv_bridge arm_msg target_msg ament_index_cpp
)

install(TARGETS yolo_detector_node
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY model launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
