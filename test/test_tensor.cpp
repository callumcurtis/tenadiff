#include <catch2/catch_all.hpp>

#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("tensor with empty dimension") {
  Shape shape(std::vector<dimension_size_t>{12, 0, 10});
  REQUIRE_THROWS_AS(Tensor<int>(std::move(shape)), std::invalid_argument);
}

TEST_CASE("tensor with no dimensions") {
  Shape shape(std::vector<dimension_size_t>{});
  REQUIRE_THROWS_AS(Tensor<int>(std::move(shape)), std::invalid_argument);
}

TEST_CASE("tensor with one element") {
  Shape shape(std::vector<dimension_size_t>{1});
  Tensor<int> tensor((Shape(shape)));
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("tensor with two elements") {
  Shape shape(std::vector<dimension_size_t>{2});
  Tensor<int> tensor((Shape(shape)));
  REQUIRE(tensor.shape() == shape);
}

TEST_CASE("indexing a tensor using the wrong number of dimensions") {
  Shape shape(std::vector<dimension_size_t>{2});
  Tensor<int> tensor(std::move(shape));
  std::vector<dimension_size_t> index = {0, 0, 0};
  REQUIRE_THROWS_AS(tensor.at(index), std::invalid_argument);
}

TEST_CASE("indexing a one-dimensional tensor") {
  Shape shape(std::vector<dimension_size_t>{6});
  std::vector<int> data = {1, 2, 3, 4, 5, 6};
  Tensor<int> tensor(std::move(shape), std::move(data));
  std::vector<dimension_size_t> index = {3};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a two-dimensional tensor") {
  Shape shape(std::vector<dimension_size_t>{2, 3});
  std::vector<int> data = {1, 2, 3, 4, 5, 6};
  Tensor<int> tensor(std::move(shape), std::move(data));
  std::vector<dimension_size_t> index = {1, 0};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a three-dimensional tensor") {
  Shape shape(std::vector<dimension_size_t>{2, 3, 4});
  std::vector<int> data = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                           13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  Tensor<int> tensor(std::move(shape), std::move(data));
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor.at(index) == 15);
}

TEST_CASE("indexing a constant tensor") {
  Shape shape(std::vector<dimension_size_t>{2, 3, 4});
  std::vector<int> data = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                           13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const Tensor<int> tensor(std::move(shape), std::move(data));
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor.at(index) == 15);
}

TEST_CASE("creating a tensor with data that does not match the shape") {
  Shape shape(std::vector<dimension_size_t>{2, 3, 4});
  std::vector<int> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  REQUIRE_THROWS_AS(Tensor<int>(std::move(shape), std::move(data)),
                    std::invalid_argument);
}

TEST_CASE("creating a tensor with data that is empty") {
  Shape shape(std::vector<dimension_size_t>{0});
  std::vector<int> data = {};
  REQUIRE_THROWS_AS(Tensor<int>(std::move(shape), std::move(data)),
                    std::invalid_argument);
}

TEST_CASE("matrix multiplication of two 2x2 tensors") {
  Shape shape(std::vector<dimension_size_t>{2, 2});

  std::vector<int> data = {11, 3, 7, 11};
  Tensor<int> a((Shape(shape)), std::move(data));

  data = {8, 2, 6, 4};
  Tensor<int> b((Shape(shape)), std::move(data));

  Tensor<int> c((Shape(shape)));
  a.matmul(b, c);

  REQUIRE(c.at(std::vector<dimension_size_t>{0, 0}) == 106);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 1}) == 34);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 0}) == 122);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 1}) == 58);
}

TEST_CASE("matrix multiplication of a 1x2 and 2x3 tensor") {
  std::vector<int> data = {3, 8};
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1, 2}), std::move(data));

  data = {8, 4, 7, 4, 1, 2};
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 3}), std::move(data));

  Tensor<int> c(Shape(std::vector<dimension_size_t>{1, 3}));
  a.matmul(b, c);

  REQUIRE(c.at(std::vector<dimension_size_t>{0, 0}) == 56);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 1}) == 20);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 2}) == 37);
}

TEST_CASE("matrix multiplication with 1 dimensional tensors") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{1}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{1}));
  REQUIRE_THROWS_AS(a.matmul(b, c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with 3 dimensional tensors") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2, 3}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 3, 2}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 2, 2}));
  REQUIRE_THROWS_AS(a.matmul(b, c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with incompatible dimensions") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 3}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 3}));
  REQUIRE_THROWS_AS(a.matmul(b, c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with incompatible output dimensions") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 3}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{3, 3}));
  REQUIRE_THROWS_AS(a.matmul(b, c), std::invalid_argument);
}

TEST_CASE(
    "matrix multiplication with output tensor as one of the input tensors") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE_THROWS_AS(a.matmul(b, a), std::invalid_argument);
  REQUIRE_THROWS_AS(a.matmul(b, b), std::invalid_argument);
}
