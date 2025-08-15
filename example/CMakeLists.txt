cmake_minimum_required(VERSION 3.2 FATAL_ERROR)

project(TenaDiffExamples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(TenaDiff REQUIRED)

add_executable(line line/line.cpp)
target_link_libraries(line PRIVATE TenaDiff::tenadiff)
install(TARGETS line DESTINATION bin)

add_executable(heightmap heightmap/heightmap.cpp)
target_link_libraries(heightmap PRIVATE TenaDiff::tenadiff)
install(TARGETS heightmap DESTINATION bin)
install(FILES heightmap/scripts/png_to_pgm DESTINATION bin)
install(FILES heightmap/data/pgm/b42eb40cc0d4.pgm DESTINATION data/heightmap)
