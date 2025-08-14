add_library(tenodiff STATIC
  shape.cpp
)

add_library(TenoDiff::tenodiff ALIAS tenodiff)

target_include_directories(tenodiff PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
  $<INSTALL_INTERFACE:include>
)

install(TARGETS tenodiff EXPORT tenodiffTargets
  ARCHIVE DESTINATION lib
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../include/ DESTINATION include/tenodiff
  FILES_MATCHING PATTERN "*.hpp"
)

install(EXPORT tenodiffTargets
  FILE TenoDiffConfig.cmake
  NAMESPACE TenoDiff::
  DESTINATION lib/cmake/TenoDiff
)
