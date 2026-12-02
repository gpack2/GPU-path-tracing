cmake_minimum_required(VERSION 3.16)

project(GPU-path-tracing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(${PROJECT_NAME}
    src/main_cpu.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE include)
