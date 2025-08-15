add_library(tenadiff STATIC
  shape.cpp
)

add_library(TenaDiff::tenadiff ALIAS tenadiff)

target_include_directories(tenadiff PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
  $<INSTALL_INTERFACE:include>
)

install(TARGETS tenadiff EXPORT tenadiffTargets
  ARCHIVE DESTINATION lib
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../include/ DESTINATION include/tenadiff
  FILES_MATCHING PATTERN "*.hpp"
)

install(EXPORT tenadiffTargets
  FILE TenaDiffConfig.cmake
  NAMESPACE TenaDiff::
  DESTINATION lib/cmake/TenaDiff
)
