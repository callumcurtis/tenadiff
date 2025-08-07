cmake_minimum_required(VERSION 3.2 FATAL_ERROR)

project(NanoNetExamples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(NanoNet REQUIRED)

add_executable(line line.cpp)
target_link_libraries(line PRIVATE NanoNet::nanonet)
install(TARGETS line DESTINATION bin)
