add_library(nanonet_lib
  shape.cpp
  compute_graph.cpp
)

target_include_directories(nanonet_lib
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

add_library(NanoNet::nanonet ALIAS nanonet_lib)
