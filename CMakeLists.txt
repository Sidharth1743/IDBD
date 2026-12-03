cmake_minimum_required(VERSION 4.5.1)

project(IDBD LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(IDBD STATIC idbd.cpp)
target_include_directories(IDBD PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(exp_tracking experiments/exp_tracking/exp_tracking.cpp)
target_link_libraries(exp_tracking PRIVATE IDBD)

add_executable(exp_optimal experiments/exp_optimal/exp_optimal.cpp)
target_link_libraries(exp_optimal PRIVATE IDBD)
