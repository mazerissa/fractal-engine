cmake_minimum_required(VERSION 3.25) # yall need cmake 3.25 at minimum


project(
    FractalEngine
    VERSION 0.1.0
    DESCRIPTION "GPU-based Fractal Engine"
    LANGUAGES CXX
)


set(CMAKE_CXX_STANDARD 17) # C++17 is used here, cuz why not ?
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


add_executable(# main.cpp is the default executable
    FractalEngine
    src/main.cpp
)


target_include_directories(
    FractalEngine
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)
#header files 