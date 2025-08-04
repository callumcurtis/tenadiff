find_package(Catch2 3 REQUIRED)

add_executable(test
  test_shape.cpp
  test_tensor.cpp
  test_linear.cpp
  test_loss.cpp
  test_network.cpp
  test_compute_graph.cpp
  test_optimizer.cpp
)

target_include_directories(test
  PRIVATE
  $<TARGET_PROPERTY:NanoNet::nanonet,INCLUDE_DIRECTORIES>
)

target_link_libraries(test
  PRIVATE
  NanoNet::nanonet
  Catch2::Catch2WithMain
)

install(TARGETS test DESTINATION bin)
