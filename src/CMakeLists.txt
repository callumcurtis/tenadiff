add_library(nanonet_lib
  shape.cpp
)

target_include_directories(nanonet_lib
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

add_library(NanoNet::nanonet ALIAS nanonet_lib)
