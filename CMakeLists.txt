cmake_minimum_required(VERSION 3.28)

project(FractalEngine VERSION 0.2.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 5050: NVIDIA Blackwell architecture
set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING
    "CUDA architecture for RTX 5050 (Blackwell)")

include(FetchContent)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(glfw)

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(FractalEngine
    src/main.cpp
    src/fractal.cu
)

target_include_directories(FractalEngine PRIVATE
    include
)

target_link_libraries(FractalEngine PRIVATE
    glfw
    OpenGL::GL
    CUDA::cudart
)

target_compile_definitions(FractalEngine PRIVATE
    GLFW_INCLUDE_NONE
)

set_target_properties(FractalEngine PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

if(MSVC)
    target_compile_options(FractalEngine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
    )
else()
    target_compile_options(FractalEngine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    )
endif()