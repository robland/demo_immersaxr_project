cmake_minimum_required(VERSION 3.12)
project(POC_ImmersaXR_Project)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(POC_ImmersaXR main.cpp
        detector.h)

target_include_directories(POC_ImmersaXR PRIVATE ${OpenCV_INCLUDE_DIRS})

target_link_libraries(POC_ImmersaXR PRIVATE ${OpenCV_LIBS})
