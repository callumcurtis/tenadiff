find_package(Catch2 3 REQUIRED)

add_executable(test
  # TODO: add test_*.cpp files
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
