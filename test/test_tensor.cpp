#include <catch2/catch_all.hpp>

#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("tensor with empty dimension") {
  Shape shape(std::vector<DimensionSize>{12, 0, 10});
  REQUIRE_THROWS_AS(Tensor<int>(shape), std::invalid_argument);
}

TEST_CASE("tensor with no dimensions") {
  Shape shape(std::vector<DimensionSize>{});
  REQUIRE_THROWS_AS(Tensor<int>(shape), std::invalid_argument);
}

TEST_CASE("tensor with one element") {
  Shape shape(std::vector<DimensionSize>{1});
  Tensor<int> tensor(shape);
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("tensor with two elements") {
  Shape shape(std::vector<DimensionSize>{2});
  Tensor<int> tensor(shape);
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("indexing a tensor using the wrong number of dimensions") {
  Shape shape(std::vector<DimensionSize>{2});
  Tensor<int> tensor(shape);
  std::vector<DimensionSize> index = {0, 0, 0};
  REQUIRE_THROWS_AS(tensor.at(index), std::invalid_argument);
}

TEST_CASE("indexing a one-dimensional tensor") {
  Shape shape(std::vector<DimensionSize>{6});
  Tensor<int> tensor(shape);
  std::vector<int> data = {1, 2, 3, 4, 5, 6};
  std::copy(data.begin(), data.end(), tensor.begin());
  std::vector<DimensionSize> index = {3};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a two-dimensional tensor") {
  Shape shape(std::vector<DimensionSize>{2, 3});
  Tensor<int> tensor(shape);
  std::vector<int> data = {1, 2, 3, 4, 5, 6};
  std::copy(data.begin(), data.end(), tensor.begin());
  std::vector<DimensionSize> index = {1, 0};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a three-dimensional tensor") {
  Shape shape(std::vector<DimensionSize>{2, 3, 4});
  Tensor<int> tensor(shape);
  std::vector<int> data = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                           13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  std::copy(data.begin(), data.end(), tensor.begin());
  std::vector<DimensionSize> index = {1, 0, 2};
  REQUIRE(tensor.at(index) == 15);
}
