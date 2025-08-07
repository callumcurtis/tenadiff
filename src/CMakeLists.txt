add_library(nanonet STATIC
  shape.cpp
)

add_library(NanoNet::nanonet ALIAS nanonet)

target_include_directories(nanonet PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
  $<INSTALL_INTERFACE:include>
)

install(TARGETS nanonet EXPORT nanonetTargets
  ARCHIVE DESTINATION lib
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../include/ DESTINATION include/nanonet
  FILES_MATCHING PATTERN "*.hpp"
)

install(EXPORT nanonetTargets
  FILE NanoNetConfig.cmake
  NAMESPACE NanoNet::
  DESTINATION lib/cmake/NanoNet
)
