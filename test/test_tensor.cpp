#include <catch2/catch_all.hpp>

#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("tensor with zero elements") {
  Shape shape({0});
  Tensor<int> tensor(shape);
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("tensor with one element") {
  Shape shape({1});
  Tensor<int> tensor(shape);
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("tensor with two elements") {
  Shape shape({2});
  Tensor<int> tensor(shape);
  REQUIRE(tensor.shape() == shape);
}
