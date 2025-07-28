#include <catch2/catch_all.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("tensor with empty dimension") {
  REQUIRE_THROWS_AS(
      Tensor<int>(Shape(std::vector<dimension_size_t>{12, 0, 10})),
      std::invalid_argument);
}

TEST_CASE("tensor with no dimensions") {
  REQUIRE_THROWS_AS(Tensor<int>(Shape(std::vector<dimension_size_t>{})),
                    std::invalid_argument);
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
  Tensor<int> tensor(Shape(std::vector<dimension_size_t>{2}));
  std::vector<dimension_size_t> index = {0, 0, 0};
  REQUIRE_THROWS_AS(tensor.at(index), std::invalid_argument);
}

TEST_CASE("indexing a one-dimensional tensor") {
  Tensor<int> tensor(Shape(std::vector<dimension_size_t>{6}),
                     std::vector<int>{1, 2, 3, 4, 5, 6});
  std::vector<dimension_size_t> index = {3};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a two-dimensional tensor") {
  Tensor<int> tensor(Shape(std::vector<dimension_size_t>{2, 3}),
                     std::vector<int>{1, 2, 3, 4, 5, 6});
  std::vector<dimension_size_t> index = {1, 0};
  REQUIRE(tensor.at(index) == 4);
}

TEST_CASE("indexing a three-dimensional tensor") {
  Shape shape(std::vector<dimension_size_t>{2, 3, 4});
  std::vector<int> data = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                           13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  Tensor<int> tensor(Shape(std::vector<dimension_size_t>{2, 3, 4}),
                     std::vector<int>{1,  2,  3,  4,  5,  6,  7,  8,
                                      9,  10, 11, 12, 13, 14, 15, 16,
                                      17, 18, 19, 20, 21, 22, 23, 24});
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor.at(index) == 15);
}

TEST_CASE("indexing a constant tensor") {
  const Tensor<int> tensor(Shape(std::vector<dimension_size_t>{2, 3, 4}),
                           std::vector<int>{1,  2,  3,  4,  5,  6,  7,  8,
                                            9,  10, 11, 12, 13, 14, 15, 16,
                                            17, 18, 19, 20, 21, 22, 23, 24});
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor.at(index) == 15);
}

TEST_CASE("creating a tensor with data that does not match the shape") {
  REQUIRE_THROWS_AS(Tensor<int>(Shape(std::vector<dimension_size_t>{2, 3, 4}),
                                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                                 11, 12, 13, 14, 15}),
                    std::invalid_argument);
}

TEST_CASE("creating a tensor with data that is empty") {
  REQUIRE_THROWS_AS(
      Tensor<int>(Shape(std::vector<dimension_size_t>{0}), std::vector<int>{}),
      std::invalid_argument);
}

TEST_CASE("matrix multiplication of two 2x2 tensors") {
  Shape shape(std::vector<dimension_size_t>{2, 2});

  Tensor<int> a((Shape(shape)), std::vector<int>{11, 3, 7, 11});

  Tensor<int> b((Shape(shape)), std::vector<int>{8, 2, 6, 4});

  Tensor<int> c((Shape(shape)));
  a.matmul(b, c);

  REQUIRE(c.at(std::vector<dimension_size_t>{0, 0}) == 106);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 1}) == 34);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 0}) == 122);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 1}) == 58);
}

TEST_CASE("matrix multiplication of a 1x2 and 2x3 tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1, 2}),
                std::vector<int>{3, 8});

  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 3}),
                std::vector<int>{8, 4, 7, 4, 1, 2});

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

TEST_CASE("broadcasting a tensor from 1x3 to 3x3") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1, 3}),
                std::vector<int>{1, 2, 3});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{3, 3}));
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{3, 3}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 2}) == 3);
}

TEST_CASE("broadcasting a tensor from 2x1 to 2x3") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 1}),
                std::vector<int>{1, 2});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{2, 3}));
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{2, 3}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2}) == 2);
}

TEST_CASE("broadcasting a tensor from 2x1x3 to 2x2x3") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 1, 3}),
                std::vector<int>{1, 2, 3, 4, 5, 6});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{2, 2, 3}));
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{2, 2, 3}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 0}) == 4);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 1}) == 5);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 2}) == 6);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 0}) == 4);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 1}) == 5);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 2}) == 6);
}

TEST_CASE("broadcasting a tensor from 1x3x1 to 2x3x3") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1, 3, 1}),
                std::vector<int>{1, 2, 3});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{2, 3, 3}));
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{2, 3, 3}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 1}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0, 2}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 0}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1, 2}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2, 1}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 1}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0, 2}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 0}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1, 2}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2, 1}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2, 2}) == 3);
}

TEST_CASE("broadcasting a tensor from 1 to 8") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{1}), std::vector<int>{1});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{8}));
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{8}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{1}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{2}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{3}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{4}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{5}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{6}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{7}) == 1);
}

TEST_CASE("broadcasting a tensor from 3x2 to 3x3 fails") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{3, 2}),
                std::vector<int>(6));
  REQUIRE_THROWS_AS(
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{3, 3})),
      std::invalid_argument);
}

TEST_CASE("broadcasting a tensor to the same shape is a copy") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b =
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE(&b != &a);
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == 4);
}

TEST_CASE("broadcasting tensors to shape with different number of dimensions") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 1}),
                std::vector<int>{1, 2});
  REQUIRE_THROWS_AS(
      Tensor<int>::broadcast(a, Shape(std::vector<dimension_size_t>{2, 3, 1})),
      std::invalid_argument);
}

TEST_CASE("adding two tensors with compatible dimensions") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{5, 6, 7, 8});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 2}));
  a.add(b, c);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 0}) == 6);
  REQUIRE(c.at(std::vector<dimension_size_t>{0, 1}) == 8);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 0}) == 10);
  REQUIRE(c.at(std::vector<dimension_size_t>{1, 1}) == 12);
}

TEST_CASE("adding two tensors with incompatible dimensions") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 3}),
                std::vector<int>{5, 6, 7, 8, 9, 10});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE_THROWS_AS(a.add(b, c), std::invalid_argument);
}

TEST_CASE("adding two tensors into an incompatible output tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{5, 6, 7, 8});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 3}));
  REQUIRE_THROWS_AS(a.add(b, c), std::invalid_argument);
}

TEST_CASE("transpose a square-ish 2D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{4, 3}),
                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  Tensor<int> b = Tensor<int>::transpose(a);
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{3, 4}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 4);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2}) == 7);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 3}) == 10);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == 5);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 2}) == 8);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 3}) == 11);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 1}) == 6);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 2}) == 9);
  REQUIRE(b.at(std::vector<dimension_size_t>{2, 3}) == 12);
}

TEST_CASE("transpose a tall 2D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{4, 1}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b = Tensor<int>::transpose(a);
  REQUIRE(b.shape() == Shape(std::vector<dimension_size_t>{1, 4}));
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 2);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 2}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 3}) == 4);
}

TEST_CASE("transpose a 1D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2}),
                std::vector<int>{1, 2});
  REQUIRE_THROWS_AS(Tensor<int>::transpose(a), std::invalid_argument);
}

TEST_CASE("transpose a 3D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 1, 3}),
                std::vector<int>{1, 2, 3, 4, 5, 6});
  REQUIRE_THROWS_AS(Tensor<int>::transpose(a), std::invalid_argument);
}

TEST_CASE("applying the ReLU function to a tensor into an incompatible output "
          "tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  REQUIRE_THROWS_AS(a.relu(b), std::invalid_argument);
}

TEST_CASE("applying the ReLU function to a tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, -2, 3, -4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  a.relu(b);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == 1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == 0);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == 0);
}

TEST_CASE("applying the softmax function to a tensor into an incompatible "
          "output tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  REQUIRE_THROWS_AS(a.softmax(0, b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to a 1D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2}),
                std::vector<int>{1, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2}));
  REQUIRE_THROWS_AS(a.softmax(0, b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to a 3D tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 1, 3}),
                std::vector<int>{1, 2, 3, 4, 5, 6});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 1, 3}));
  REQUIRE_THROWS_AS(a.softmax(0, b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to an invalid dimension") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE_THROWS_AS(a.softmax(2, b), std::invalid_argument);
}

TEST_CASE(
    "applying the softmax function to a 1x3 tensor along the first dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{1, 3}),
                   std::vector<double>{1, 2, 3});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{1, 3}));
  a.softmax(0, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(1.0, margin));
}

TEST_CASE("applying the softmax function to a 1x3 tensor along the second "
          "dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{1, 3}),
                   std::vector<double>{1, 2, 3});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{1, 3}));
  a.softmax(1, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.09003057330846786, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(0.2447284758090973, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(0.6652409434318542, margin));
}

TEST_CASE(
    "applying the softmax function to a 3x1 tensor along the first dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{3, 1}),
                   std::vector<double>{1, 2, 3});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{3, 1}));
  a.softmax(0, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.09003057330846786, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(0.2447284758090973, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 0}),
               Catch::Matchers::WithinAbs(0.6652409434318542, margin));
}

TEST_CASE("applying the softmax function to a 3x1 tensor along the second "
          "dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{3, 1}),
                   std::vector<double>{1, 2, 3});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{3, 1}));
  a.softmax(1, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 0}),
               Catch::Matchers::WithinAbs(1.0, margin));
}

TEST_CASE(
    "applying the softmax function to a 4x6 tensor along the first dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{4, 6}),
                   std::vector<double>{1,  2,  3,  4,  -6,  8,  7,  2,
                                       9,  13, -5, 1,  0,   9,  15, -4,
                                       17, 5,  -6, 12, -16, 20, 16, -2});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{4, 6}));
  a.softmax(0, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.0024703708477318287, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(4.324305700720288e-05, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(6.128982477093814e-06, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 3}),
               Catch::Matchers::WithinAbs(1.1243264452787116e-07, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 4}),
               Catch::Matchers::WithinAbs(7.502035104245408e-11, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 5}),
               Catch::Matchers::WithinAbs(0.9517063498497009, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(0.9966186285018921, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 1}),
               Catch::Matchers::WithinAbs(4.324305700720288e-05, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 2}),
               Catch::Matchers::WithinAbs(0.0024726081173866987, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 3}),
               Catch::Matchers::WithinAbs(0.0009110511164180934, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 4}),
               Catch::Matchers::WithinAbs(2.0392647293032695e-10, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 5}),
               Catch::Matchers::WithinAbs(0.0008678438607603312, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 0}),
               Catch::Matchers::WithinAbs(0.0009087985963560641, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 1}),
               Catch::Matchers::WithinAbs(0.04742176830768585, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 2}),
               Catch::Matchers::WithinAbs(0.9975212216377258, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 3}),
               Catch::Matchers::WithinAbs(3.771694762066957e-11, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 4}),
               Catch::Matchers::WithinAbs(0.7310585975646973, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 5}),
               Catch::Matchers::WithinAbs(0.047382667660713196, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 0}),
               Catch::Matchers::WithinAbs(2.252686499559786e-06, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 1}),
               Catch::Matchers::WithinAbs(0.9524917006492615, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 2}),
               Catch::Matchers::WithinAbs(3.4339440741892185e-14, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 3}),
               Catch::Matchers::WithinAbs(0.9990888833999634, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 4}),
               Catch::Matchers::WithinAbs(0.2689414322376251, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 5}),
               Catch::Matchers::WithinAbs(4.320740117691457e-05, margin));
}

TEST_CASE("applying the softmax function to a 4x6 tensor along the second "
          "dimension") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{4, 6}),
                   std::vector<double>{1,  2,  3,  4,  -6,  8,  7,  2,
                                       9,  13, -5, 1,  0,   9,  15, -4,
                                       17, 5,  -6, 12, -16, 20, 16, -2});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{4, 6}));
  a.softmax(1, b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.0008866608841344714, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(0.0024101941380649805, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(0.006551587022840977, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 3}),
               Catch::Matchers::WithinAbs(0.017809059470891953, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 4}),
               Catch::Matchers::WithinAbs(8.085300464699685e-07, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 5}),
               Catch::Matchers::WithinAbs(0.9723417162895203, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(0.0024282035883516073, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 1}),
               Catch::Matchers::WithinAbs(1.6361105735995807e-05, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 2}),
               Catch::Matchers::WithinAbs(0.01794213242828846, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 3}),
               Catch::Matchers::WithinAbs(0.9796072244644165, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 4}),
               Catch::Matchers::WithinAbs(1.491939727316094e-08, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 5}),
               Catch::Matchers::WithinAbs(6.018914973537903e-06, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 0}),
               Catch::Matchers::WithinAbs(3.645347845804281e-08, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 1}),
               Catch::Matchers::WithinAbs(0.00029538560193032026, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 2}),
               Catch::Matchers::WithinAbs(0.11916705965995789, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 3}),
               Catch::Matchers::WithinAbs(6.676687536177894e-10, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 4}),
               Catch::Matchers::WithinAbs(0.8805320858955383, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{2, 5}),
               Catch::Matchers::WithinAbs(5.410176072473405e-06, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 0}),
               Catch::Matchers::WithinAbs(5.015543102365738e-12, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 1}),
               Catch::Matchers::WithinAbs(0.00032932040630839765, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 2}),
               Catch::Matchers::WithinAbs(2.277052996417522e-16, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 3}),
               Catch::Matchers::WithinAbs(0.9816903471946716, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 4}),
               Catch::Matchers::WithinAbs(0.017980286851525307, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{3, 5}),
               Catch::Matchers::WithinAbs(2.738393956036589e-10, margin));
}

TEST_CASE("applying the log function to a tensor into an incompatible output "
          "tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, 3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  REQUIRE_THROWS_AS(a.log(b), std::invalid_argument);
}

TEST_CASE("applying the log function to a tensor") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{2, 4}),
                   std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{2, 4}));
  a.log(b);
  const double margin = 1e-6;
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(0.6931471824645996, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(1.0986123085021973, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{0, 3}),
               Catch::Matchers::WithinAbs(1.3862943649291992, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(1.6094379425048828, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 1}),
               Catch::Matchers::WithinAbs(1.7917594909667969, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 2}),
               Catch::Matchers::WithinAbs(1.945910096168518, margin));
  REQUIRE_THAT(b.at(std::vector<dimension_size_t>{1, 3}),
               Catch::Matchers::WithinAbs(2.079441547393799, margin));
}

TEST_CASE(
    "applying the multiply function to a tensor into an incompatible output "
    "tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{3, 2}));
  REQUIRE_THROWS_AS(a.mul(b, c), std::invalid_argument);
}

TEST_CASE(
    "applying the multiply function to a tensor with an incompatible shape") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 2}));
  REQUIRE_THROWS_AS(a.mul(b, c), std::invalid_argument);
}

TEST_CASE("applying the multiply function to a tensor") {
  Tensor<double> a(Shape(std::vector<dimension_size_t>{2, 4}),
                   std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  Tensor<double> b(Shape(std::vector<dimension_size_t>{2, 4}),
                   std::vector<double>{3, 4, -3, 2, 1, 0, 5, -6});
  Tensor<double> c(Shape(std::vector<dimension_size_t>{2, 4}));
  a.mul(b, c);
  const double margin = 1e-6;
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(3, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(8, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(-9, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{0, 3}),
               Catch::Matchers::WithinAbs(8, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(5, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{1, 1}),
               Catch::Matchers::WithinAbs(0, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{1, 2}),
               Catch::Matchers::WithinAbs(35, margin));
  REQUIRE_THAT(c.at(std::vector<dimension_size_t>{1, 3}),
               Catch::Matchers::WithinAbs(-48, margin));
}

TEST_CASE("negating a tensor into an incompatible output tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}));
  Tensor<int> b(Shape(std::vector<dimension_size_t>{3, 2}));
  REQUIRE_THROWS_AS(a.neg(b), std::invalid_argument);
}

TEST_CASE("negating a tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 2}),
                std::vector<int>{1, 2, -3, 4});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 2}));
  a.neg(b);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 0}) == -1);
  REQUIRE(b.at(std::vector<dimension_size_t>{0, 1}) == -2);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 0}) == 3);
  REQUIRE(b.at(std::vector<dimension_size_t>{1, 1}) == -4);
}

TEST_CASE("summing a tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{1}));
  a.sum(b);
  REQUIRE(b.at(std::vector<dimension_size_t>{0}) == 21);
}

TEST_CASE("summing a tensor into an incompatible output tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{1, 1}));
  REQUIRE_THROWS_AS(a.sum(b), std::invalid_argument);
}

TEST_CASE("setting a leaf tensor to require a gradient") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  a.set_requires_grad(true);
  REQUIRE(a.requires_grad());
}

TEST_CASE("setting an inner tensor to require a gradient") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 5}));
  a.add(b, c);
  REQUIRE(!a.requires_grad());
  REQUIRE(!b.requires_grad());
  REQUIRE_THROWS_AS(c.requires_grad(), std::logic_error);
  REQUIRE_NOTHROW(a.set_requires_grad(true));
  REQUIRE_NOTHROW(b.set_requires_grad(true));
  REQUIRE_THROWS_AS(c.set_requires_grad(true), std::logic_error);
  REQUIRE(a.requires_grad());
  REQUIRE(b.requires_grad());
}

TEST_CASE("backward pass after add") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> d(Shape(std::vector<dimension_size_t>{1}));
  a.set_requires_grad(true);
  b.set_requires_grad(true);
  a.add(b, c);
  c.sum(d);
  auto compute_graph = d.compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());
  auto &a_grad = a.grad();
  REQUIRE(a_grad.at({0, 0}) == 1);
  REQUIRE(a_grad.at({0, 1}) == 1);
  REQUIRE(a_grad.at({0, 2}) == 1);
  REQUIRE(a_grad.at({0, 3}) == 1);
  REQUIRE(a_grad.at({0, 4}) == 1);
  REQUIRE(a_grad.at({1, 0}) == 1);
  REQUIRE(a_grad.at({1, 1}) == 1);
  REQUIRE(a_grad.at({1, 2}) == 1);
  REQUIRE(a_grad.at({1, 3}) == 1);
  REQUIRE(a_grad.at({1, 4}) == 1);
  auto &b_grad = b.grad();
  REQUIRE(b_grad.at({0, 0}) == 1);
  REQUIRE(b_grad.at({0, 1}) == 1);
  REQUIRE(b_grad.at({0, 2}) == 1);
  REQUIRE(b_grad.at({0, 3}) == 1);
  REQUIRE(b_grad.at({0, 4}) == 1);
  REQUIRE(b_grad.at({1, 0}) == 1);
  REQUIRE(b_grad.at({1, 1}) == 1);
  REQUIRE(b_grad.at({1, 2}) == 1);
  REQUIRE(b_grad.at({1, 3}) == 1);
  REQUIRE(b_grad.at({1, 4}) == 1);
  REQUIRE_THROWS_AS(c.grad(), std::logic_error);
  REQUIRE_THROWS_AS(d.grad(), std::logic_error);
}

TEST_CASE("backward pass after add with two usages of leaf tensor") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> d(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> e(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> f(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  Tensor<int> g(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> h(Shape(std::vector<dimension_size_t>{1}));

  a.set_requires_grad(true);
  f.set_requires_grad(true);

  a.add(b, c);
  a.add(b, d);
  c.add(d, e);
  f.add(e, g);
  g.sum(h);

  auto compute_graph = h.compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());

  auto &a_grad = a.grad();
  REQUIRE(a_grad.at({0, 0}) == 2);
  REQUIRE(a_grad.at({0, 1}) == 2);
  REQUIRE(a_grad.at({0, 2}) == 2);
  REQUIRE(a_grad.at({0, 3}) == 2);
  REQUIRE(a_grad.at({0, 4}) == 2);
  REQUIRE(a_grad.at({1, 0}) == 2);
  REQUIRE(a_grad.at({1, 1}) == 2);
  REQUIRE(a_grad.at({1, 2}) == 2);
  REQUIRE(a_grad.at({1, 3}) == 2);
  REQUIRE(a_grad.at({1, 4}) == 2);

  auto &f_grad = f.grad();
  REQUIRE(f_grad.at({0, 0}) == 1);
  REQUIRE(f_grad.at({0, 1}) == 1);
  REQUIRE(f_grad.at({0, 2}) == 1);
  REQUIRE(f_grad.at({0, 3}) == 1);
  REQUIRE(f_grad.at({0, 4}) == 1);
  REQUIRE(f_grad.at({1, 0}) == 1);
  REQUIRE(f_grad.at({1, 1}) == 1);
  REQUIRE(f_grad.at({1, 2}) == 1);
  REQUIRE(f_grad.at({1, 3}) == 1);
  REQUIRE(f_grad.at({1, 4}) == 1);

  REQUIRE_THROWS_AS(b.grad(), std::logic_error);
  REQUIRE_THROWS_AS(c.grad(), std::logic_error);
  REQUIRE_THROWS_AS(d.grad(), std::logic_error);
  REQUIRE_THROWS_AS(e.grad(), std::logic_error);
  REQUIRE_THROWS_AS(g.grad(), std::logic_error);
  REQUIRE_THROWS_AS(h.grad(), std::logic_error);
}

TEST_CASE("compute graph with non-unit tensor throws") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}));
  REQUIRE_THROWS_AS(a.compute_graph(), std::invalid_argument);
}

TEST_CASE("checking the gradient before the backward pass throws") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}));
  a.set_requires_grad(true);
  REQUIRE_THROWS_AS(a.grad(), std::logic_error);
}

TEST_CASE("multiple forward and backward passes, resetting after each") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> d(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> e(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> f(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  Tensor<int> g(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> h(Shape(std::vector<dimension_size_t>{1}));

  a.set_requires_grad(true);
  f.set_requires_grad(true);

  for (int i = 0; i < 10; i++) {

    a.add(b, c);
    a.add(b, d);
    c.add(d, e);
    f.add(e, g);
    g.sum(h);

    auto compute_graph = h.compute_graph();
    REQUIRE_NOTHROW(compute_graph.backward());

    auto &a_grad = a.grad();
    REQUIRE(a_grad.at({0, 0}) == 2);
    REQUIRE(a_grad.at({0, 1}) == 2);
    REQUIRE(a_grad.at({0, 2}) == 2);
    REQUIRE(a_grad.at({0, 3}) == 2);
    REQUIRE(a_grad.at({0, 4}) == 2);
    REQUIRE(a_grad.at({1, 0}) == 2);
    REQUIRE(a_grad.at({1, 1}) == 2);
    REQUIRE(a_grad.at({1, 2}) == 2);
    REQUIRE(a_grad.at({1, 3}) == 2);
    REQUIRE(a_grad.at({1, 4}) == 2);

    auto &f_grad = f.grad();
    REQUIRE(f_grad.at({0, 0}) == 1);
    REQUIRE(f_grad.at({0, 1}) == 1);
    REQUIRE(f_grad.at({0, 2}) == 1);
    REQUIRE(f_grad.at({0, 3}) == 1);
    REQUIRE(f_grad.at({0, 4}) == 1);
    REQUIRE(f_grad.at({1, 0}) == 1);
    REQUIRE(f_grad.at({1, 1}) == 1);
    REQUIRE(f_grad.at({1, 2}) == 1);
    REQUIRE(f_grad.at({1, 3}) == 1);
    REQUIRE(f_grad.at({1, 4}) == 1);

    REQUIRE_THROWS_AS(b.grad(), std::logic_error);
    REQUIRE_THROWS_AS(c.grad(), std::logic_error);
    REQUIRE_THROWS_AS(d.grad(), std::logic_error);
    REQUIRE_THROWS_AS(e.grad(), std::logic_error);
    REQUIRE_THROWS_AS(g.grad(), std::logic_error);
    REQUIRE_THROWS_AS(h.grad(), std::logic_error);

    compute_graph.reset();
  }
}

TEST_CASE("zero grad before backward pass throws") {
  Tensor<int> a(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  Tensor<int> b(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  Tensor<int> c(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> d(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> e(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> f(Shape(std::vector<dimension_size_t>{2, 5}),
                std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  Tensor<int> g(Shape(std::vector<dimension_size_t>{2, 5}));
  Tensor<int> h(Shape(std::vector<dimension_size_t>{1}));

  a.set_requires_grad(true);
  f.set_requires_grad(true);

  a.add(b, c);
  a.add(b, d);
  c.add(d, e);
  f.add(e, g);
  g.sum(h);

  auto compute_graph = h.compute_graph();

  REQUIRE_THROWS_AS(compute_graph.reset(), std::logic_error);
  REQUIRE_THROWS_AS(a.zero_grad(), std::logic_error);
  REQUIRE_THROWS_AS(f.zero_grad(), std::logic_error);
}
