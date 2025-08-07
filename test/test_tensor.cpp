#include <catch2/catch_all.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <limits>

#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("tensor with empty dimension") {
  REQUIRE_THROWS_AS(Tensor<int>::create(Shape{12, 0, 10}),
                    std::invalid_argument);
}

TEST_CASE("tensor with no dimensions") {
  REQUIRE_THROWS_AS(Tensor<int>::create(Shape(std::vector<dimension_size_t>{})),
                    std::invalid_argument);
}

TEST_CASE("tensor with one element") {
  Shape shape{1};
  auto tensor = Tensor<int>::create((Shape(shape)));
  REQUIRE(tensor->shape() == shape);
}

TEST_CASE("tensor with two elements") {
  Shape shape{2};
  auto tensor = Tensor<int>::create((Shape(shape)));
  REQUIRE(tensor->shape() == shape);
}

TEST_CASE("indexing a tensor using the wrong number of dimensions") {
  auto tensor = Tensor<int>::create(Shape{2});
  std::vector<dimension_size_t> index = {0, 0, 0};
  REQUIRE_THROWS_AS(tensor->at(index), std::invalid_argument);
}

TEST_CASE("indexing a one-dimensional tensor") {
  auto tensor =
      Tensor<int>::create(Shape{6}, std::vector<int>{1, 2, 3, 4, 5, 6});
  std::vector<dimension_size_t> index = {3};
  REQUIRE(tensor->at(index) == 4);
}

TEST_CASE("indexing a two-dimensional tensor") {
  auto tensor =
      Tensor<int>::create(Shape{2, 3}, std::vector<int>{1, 2, 3, 4, 5, 6});
  std::vector<dimension_size_t> index = {1, 0};
  REQUIRE(tensor->at(index) == 4);
}

TEST_CASE("indexing a three-dimensional tensor") {
  auto tensor = Tensor<int>::create(
      Shape{2, 3, 4},
      std::vector<int>{1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                       13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor->at(index) == 15);
}

TEST_CASE("indexing a constant tensor") {
  auto tensor = Tensor<int>::create(
      Shape{2, 3, 4},
      std::vector<int>{1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                       13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  std::vector<dimension_size_t> index = {1, 0, 2};
  REQUIRE(tensor->at(index) == 15);
}

TEST_CASE("creating a tensor with data that does not match the shape") {
  REQUIRE_THROWS_AS(
      Tensor<int>::create(
          Shape{2, 3, 4},
          std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}),
      std::invalid_argument);
}

TEST_CASE("creating a tensor with data that is empty") {
  REQUIRE_THROWS_AS(Tensor<int>::create(Shape{0}, std::vector<int>{}),
                    std::invalid_argument);
}

TEST_CASE("matrix multiplication of two 2x2 tensors") {
  Shape shape{2, 2};

  auto a = Tensor<int>::create((Shape(shape)), std::vector<int>{11, 3, 7, 11});

  auto b = Tensor<int>::create((Shape(shape)), std::vector<int>{8, 2, 6, 4});

  auto c = Tensor<int>::create((Shape(shape)));
  a->matmul(*b, *c);

  REQUIRE(c->at({0, 0}) == 106);
  REQUIRE(c->at({0, 1}) == 34);
  REQUIRE(c->at({1, 0}) == 122);
  REQUIRE(c->at({1, 1}) == 58);
}

TEST_CASE("matrix multiplication of a 1x2 and 2x3 tensor") {
  auto a = Tensor<int>::create(Shape{1, 2}, std::vector<int>{3, 8});

  auto b = Tensor<int>::create(Shape{2, 3}, std::vector<int>{8, 4, 7, 4, 1, 2});

  auto c = Tensor<int>::create(Shape{1, 3});
  a->matmul(*b, *c);

  REQUIRE(c->at({0, 0}) == 56);
  REQUIRE(c->at({0, 1}) == 20);
  REQUIRE(c->at({0, 2}) == 37);
}

TEST_CASE("matrix multiplication with 1 dimensional tensors") {
  auto a = Tensor<int>::create(Shape{1});
  auto b = Tensor<int>::create(Shape{1});
  auto c = Tensor<int>::create(Shape{1});
  REQUIRE_THROWS_AS(a->matmul(*b, *c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with 3 dimensional tensors") {
  auto a = Tensor<int>::create(Shape{2, 2, 3});
  auto b = Tensor<int>::create(Shape{2, 3, 2});
  auto c = Tensor<int>::create(Shape{2, 2, 2});
  REQUIRE_THROWS_AS(a->matmul(*b, *c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with incompatible dimensions") {
  auto a = Tensor<int>::create(Shape{2, 3});
  auto b = Tensor<int>::create(Shape{2, 2});
  auto c = Tensor<int>::create(Shape{2, 3});
  REQUIRE_THROWS_AS(a->matmul(*b, *c), std::invalid_argument);
}

TEST_CASE("matrix multiplication with incompatible output dimensions") {
  auto a = Tensor<int>::create(Shape{2, 3});
  auto b = Tensor<int>::create(Shape{3, 2});
  auto c = Tensor<int>::create(Shape{3, 3});
  REQUIRE_THROWS_AS(a->matmul(*b, *c), std::invalid_argument);
}

TEST_CASE(
    "matrix multiplication with output tensor as one of the input tensors") {
  auto a = Tensor<int>::create(Shape{2, 2});
  auto b = Tensor<int>::create(Shape{2, 2});
  REQUIRE_THROWS_AS(a->matmul(*b, *a), std::invalid_argument);
  REQUIRE_THROWS_AS(a->matmul(*b, *b), std::invalid_argument);
}

TEST_CASE("broadcasting a tensor from 1x3 to 3x3") {
  auto a = Tensor<int>::create(Shape{1, 3}, std::vector<int>{1, 2, 3});
  auto b = Tensor<int>::create(Shape{3, 3});
  a->broadcast(*b);
  REQUIRE(b->shape() == Shape{3, 3});
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 2);
  REQUIRE(b->at({0, 2}) == 3);
  REQUIRE(b->at({1, 0}) == 1);
  REQUIRE(b->at({1, 1}) == 2);
  REQUIRE(b->at({1, 2}) == 3);
  REQUIRE(b->at({2, 0}) == 1);
  REQUIRE(b->at({2, 1}) == 2);
  REQUIRE(b->at({2, 2}) == 3);
}

TEST_CASE("broadcasting a tensor from 2x1 to 2x3") {
  auto a = Tensor<int>::create(Shape{2, 1}, std::vector<int>{1, 2});
  auto b = Tensor<int>::create(Shape{2, 3});
  a->broadcast(*b);
  REQUIRE(b->shape() == Shape{2, 3});
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 1);
  REQUIRE(b->at({0, 2}) == 1);
  REQUIRE(b->at({1, 0}) == 2);
  REQUIRE(b->at({1, 1}) == 2);
  REQUIRE(b->at({1, 2}) == 2);
}

TEST_CASE("broadcasting a tensor from 2x1x3 to 2x2x3") {
  auto a =
      Tensor<int>::create(Shape{2, 1, 3}, std::vector<int>{1, 2, 3, 4, 5, 6});
  auto b = Tensor<int>::create(Shape{2, 2, 3});
  a->broadcast(*b);
  REQUIRE(b->shape() == Shape{2, 2, 3});
  REQUIRE(b->at({0, 0, 0}) == 1);
  REQUIRE(b->at({0, 0, 1}) == 2);
  REQUIRE(b->at({0, 0, 2}) == 3);
  REQUIRE(b->at({0, 1, 0}) == 1);
  REQUIRE(b->at({0, 1, 1}) == 2);
  REQUIRE(b->at({0, 1, 2}) == 3);
  REQUIRE(b->at({1, 0, 0}) == 4);
  REQUIRE(b->at({1, 0, 1}) == 5);
  REQUIRE(b->at({1, 0, 2}) == 6);
  REQUIRE(b->at({1, 1, 0}) == 4);
  REQUIRE(b->at({1, 1, 1}) == 5);
  REQUIRE(b->at({1, 1, 2}) == 6);
}

TEST_CASE("broadcasting a tensor from 1x3x1 to 2x3x3") {
  auto a = Tensor<int>::create(Shape{1, 3, 1}, std::vector<int>{1, 2, 3});
  auto b = Tensor<int>::create(Shape{2, 3, 3});
  a->broadcast(*b);
  REQUIRE(b->shape() == Shape{2, 3, 3});
  REQUIRE(b->at({0, 0, 0}) == 1);
  REQUIRE(b->at({0, 0, 1}) == 1);
  REQUIRE(b->at({0, 0, 2}) == 1);
  REQUIRE(b->at({0, 1, 0}) == 2);
  REQUIRE(b->at({0, 1, 1}) == 2);
  REQUIRE(b->at({0, 1, 2}) == 2);
  REQUIRE(b->at({0, 2, 0}) == 3);
  REQUIRE(b->at({0, 2, 1}) == 3);
  REQUIRE(b->at({0, 2, 2}) == 3);
  REQUIRE(b->at({1, 0, 0}) == 1);
  REQUIRE(b->at({1, 0, 1}) == 1);
  REQUIRE(b->at({1, 0, 2}) == 1);
  REQUIRE(b->at({1, 1, 0}) == 2);
  REQUIRE(b->at({1, 1, 1}) == 2);
  REQUIRE(b->at({1, 1, 2}) == 2);
  REQUIRE(b->at({1, 2, 0}) == 3);
  REQUIRE(b->at({1, 2, 1}) == 3);
  REQUIRE(b->at({1, 2, 2}) == 3);
}

TEST_CASE("broadcasting a tensor from 1 to 8") {
  auto a = Tensor<int>::create(Shape{1}, std::vector<int>{1});
  auto b = Tensor<int>::create(Shape{8});
  a->broadcast(*b);
  REQUIRE(b->shape() == Shape{8});
  REQUIRE(b->at({0}) == 1);
  REQUIRE(b->at({1}) == 1);
  REQUIRE(b->at({2}) == 1);
  REQUIRE(b->at({3}) == 1);
  REQUIRE(b->at({4}) == 1);
  REQUIRE(b->at({5}) == 1);
  REQUIRE(b->at({6}) == 1);
  REQUIRE(b->at({7}) == 1);
}

TEST_CASE("broadcasting a tensor from 3x2 to 3x3 fails") {
  auto a = Tensor<int>::create(Shape{3, 2}, std::vector<int>(6));
  auto b = Tensor<int>::create(Shape{3, 3});
  REQUIRE_THROWS_AS(a->broadcast(*b), std::invalid_argument);
}

TEST_CASE("broadcasting a tensor to the same shape is a copy") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{2, 2});
  a->broadcast(*b);
  REQUIRE(&b != &a);
  REQUIRE(b->shape() == Shape{2, 2});
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 2);
  REQUIRE(b->at({1, 0}) == 3);
  REQUIRE(b->at({1, 1}) == 4);
}

TEST_CASE("broadcasting tensors to shape with different number of dimensions") {
  auto a = Tensor<int>::create(Shape{2, 1}, std::vector<int>{1, 2});
  auto b = Tensor<int>::create(Shape{2, 3, 1});
  REQUIRE_THROWS_AS(a->broadcast(*b), std::invalid_argument);
}

TEST_CASE("adding two tensors with compatible dimensions") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{2, 2}, std::vector<int>{5, 6, 7, 8});
  auto c = Tensor<int>::create(Shape{2, 2});
  a->add(*b, *c);
  REQUIRE(c->at({0, 0}) == 6);
  REQUIRE(c->at({0, 1}) == 8);
  REQUIRE(c->at({1, 0}) == 10);
  REQUIRE(c->at({1, 1}) == 12);
}

TEST_CASE("adding two tensors with incompatible dimensions") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b =
      Tensor<int>::create(Shape{2, 3}, std::vector<int>{5, 6, 7, 8, 9, 10});
  auto c = Tensor<int>::create(Shape{2, 2});
  REQUIRE_THROWS_AS(a->add(*b, *c), std::invalid_argument);
}

TEST_CASE("adding two tensors into an incompatible output tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{2, 2}, std::vector<int>{5, 6, 7, 8});
  auto c = Tensor<int>::create(Shape{2, 3});
  REQUIRE_THROWS_AS(a->add(*b, *c), std::invalid_argument);
}

TEST_CASE("transpose a square-ish 2D tensor") {
  auto a = Tensor<int>::create(
      Shape{4, 3}, std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto b = Tensor<int>::transpose(*a);
  REQUIRE(b->shape() == Shape{3, 4});
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 4);
  REQUIRE(b->at({0, 2}) == 7);
  REQUIRE(b->at({0, 3}) == 10);
  REQUIRE(b->at({1, 0}) == 2);
  REQUIRE(b->at({1, 1}) == 5);
  REQUIRE(b->at({1, 2}) == 8);
  REQUIRE(b->at({1, 3}) == 11);
  REQUIRE(b->at({2, 0}) == 3);
  REQUIRE(b->at({2, 1}) == 6);
  REQUIRE(b->at({2, 2}) == 9);
  REQUIRE(b->at({2, 3}) == 12);
}

TEST_CASE("transpose a tall 2D tensor") {
  auto a = Tensor<int>::create(Shape{4, 1}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::transpose(*a);
  REQUIRE(b->shape() == Shape{1, 4});
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 2);
  REQUIRE(b->at({0, 2}) == 3);
  REQUIRE(b->at({0, 3}) == 4);
}

TEST_CASE("transpose a 1D tensor") {
  auto a = Tensor<int>::create(Shape{2}, std::vector<int>{1, 2});
  REQUIRE_THROWS_AS(Tensor<int>::transpose(*a), std::invalid_argument);
}

TEST_CASE("transpose a 3D tensor") {
  auto a =
      Tensor<int>::create(Shape{2, 1, 3}, std::vector<int>{1, 2, 3, 4, 5, 6});
  REQUIRE_THROWS_AS(Tensor<int>::transpose(*a), std::invalid_argument);
}

TEST_CASE("applying the ReLU function to a tensor into an incompatible output "
          "tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{3, 2});
  REQUIRE_THROWS_AS(a->relu(*b), std::invalid_argument);
}

TEST_CASE("applying the ReLU function to a tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, -2, 3, -4});
  auto b = Tensor<int>::create(Shape{2, 2});
  a->relu(*b);
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 0);
  REQUIRE(b->at({1, 0}) == 3);
  REQUIRE(b->at({1, 1}) == 0);
}

TEST_CASE("applying the softmax function to a tensor into an incompatible "
          "output tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{3, 2});
  REQUIRE_THROWS_AS(a->softmax(0, *b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to a 1D tensor") {
  auto a = Tensor<int>::create(Shape{2}, std::vector<int>{1, 2});
  auto b = Tensor<int>::create(Shape{2});
  REQUIRE_THROWS_AS(a->softmax(0, *b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to a 3D tensor") {
  auto a =
      Tensor<int>::create(Shape{2, 1, 3}, std::vector<int>{1, 2, 3, 4, 5, 6});
  auto b = Tensor<int>::create(Shape{2, 1, 3});
  REQUIRE_THROWS_AS(a->softmax(0, *b), std::invalid_argument);
}

TEST_CASE("applying the softmax function to an invalid dimension") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{2, 2});
  REQUIRE_THROWS_AS(a->softmax(2, *b), std::invalid_argument);
}

TEST_CASE(
    "applying the softmax function to a 1x3 tensor along the first dimension") {
  auto a = Tensor<double>::create(Shape{1, 3}, std::vector<double>{1, 2, 3});
  auto b = Tensor<double>::create(Shape{1, 3});
  a->softmax(0, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b->at({0, 1}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b->at({0, 2}), Catch::Matchers::WithinAbs(1.0, margin));
}

TEST_CASE("applying the softmax function to a 1x3 tensor along the second "
          "dimension") {
  auto a = Tensor<double>::create(Shape{1, 3}, std::vector<double>{1, 2, 3});
  auto b = Tensor<double>::create(Shape{1, 3});
  a->softmax(1, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}),
               Catch::Matchers::WithinAbs(0.09003057330846786, margin));
  REQUIRE_THAT(b->at({0, 1}),
               Catch::Matchers::WithinAbs(0.2447284758090973, margin));
  REQUIRE_THAT(b->at({0, 2}),
               Catch::Matchers::WithinAbs(0.6652409434318542, margin));
}

TEST_CASE(
    "applying the softmax function to a 3x1 tensor along the first dimension") {
  auto a = Tensor<double>::create(Shape{3, 1}, std::vector<double>{1, 2, 3});
  auto b = Tensor<double>::create(Shape{3, 1});
  a->softmax(0, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}),
               Catch::Matchers::WithinAbs(0.09003057330846786, margin));
  REQUIRE_THAT(b->at({1, 0}),
               Catch::Matchers::WithinAbs(0.2447284758090973, margin));
  REQUIRE_THAT(b->at({2, 0}),
               Catch::Matchers::WithinAbs(0.6652409434318542, margin));
}

TEST_CASE("applying the softmax function to a 3x1 tensor along the second "
          "dimension") {
  auto a = Tensor<double>::create(Shape{3, 1}, std::vector<double>{1, 2, 3});
  auto b = Tensor<double>::create(Shape{3, 1});
  a->softmax(1, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b->at({1, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b->at({2, 0}), Catch::Matchers::WithinAbs(1.0, margin));
}

TEST_CASE(
    "applying the softmax function to a 4x6 tensor along the first dimension") {
  auto a = Tensor<double>::create(
      Shape{4, 6},
      std::vector<double>{1, 2, 3,  4,  -6, 8, 7,  2,  9,   13, -5, 1,
                          0, 9, 15, -4, 17, 5, -6, 12, -16, 20, 16, -2});
  auto b = Tensor<double>::create(Shape{4, 6});
  a->softmax(0, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}),
               Catch::Matchers::WithinAbs(0.0024703708477318287, margin));
  REQUIRE_THAT(b->at({0, 1}),
               Catch::Matchers::WithinAbs(4.324305700720288e-05, margin));
  REQUIRE_THAT(b->at({0, 2}),
               Catch::Matchers::WithinAbs(6.128982477093814e-06, margin));
  REQUIRE_THAT(b->at({0, 3}),
               Catch::Matchers::WithinAbs(1.1243264452787116e-07, margin));
  REQUIRE_THAT(b->at({0, 4}),
               Catch::Matchers::WithinAbs(7.502035104245408e-11, margin));
  REQUIRE_THAT(b->at({0, 5}),
               Catch::Matchers::WithinAbs(0.9517063498497009, margin));
  REQUIRE_THAT(b->at({1, 0}),
               Catch::Matchers::WithinAbs(0.9966186285018921, margin));
  REQUIRE_THAT(b->at({1, 1}),
               Catch::Matchers::WithinAbs(4.324305700720288e-05, margin));
  REQUIRE_THAT(b->at({1, 2}),
               Catch::Matchers::WithinAbs(0.0024726081173866987, margin));
  REQUIRE_THAT(b->at({1, 3}),
               Catch::Matchers::WithinAbs(0.0009110511164180934, margin));
  REQUIRE_THAT(b->at({1, 4}),
               Catch::Matchers::WithinAbs(2.0392647293032695e-10, margin));
  REQUIRE_THAT(b->at({1, 5}),
               Catch::Matchers::WithinAbs(0.0008678438607603312, margin));
  REQUIRE_THAT(b->at({2, 0}),
               Catch::Matchers::WithinAbs(0.0009087985963560641, margin));
  REQUIRE_THAT(b->at({2, 1}),
               Catch::Matchers::WithinAbs(0.04742176830768585, margin));
  REQUIRE_THAT(b->at({2, 2}),
               Catch::Matchers::WithinAbs(0.9975212216377258, margin));
  REQUIRE_THAT(b->at({2, 3}),
               Catch::Matchers::WithinAbs(3.771694762066957e-11, margin));
  REQUIRE_THAT(b->at({2, 4}),
               Catch::Matchers::WithinAbs(0.7310585975646973, margin));
  REQUIRE_THAT(b->at({2, 5}),
               Catch::Matchers::WithinAbs(0.047382667660713196, margin));
  REQUIRE_THAT(b->at({3, 0}),
               Catch::Matchers::WithinAbs(2.252686499559786e-06, margin));
  REQUIRE_THAT(b->at({3, 1}),
               Catch::Matchers::WithinAbs(0.9524917006492615, margin));
  REQUIRE_THAT(b->at({3, 2}),
               Catch::Matchers::WithinAbs(3.4339440741892185e-14, margin));
  REQUIRE_THAT(b->at({3, 3}),
               Catch::Matchers::WithinAbs(0.9990888833999634, margin));
  REQUIRE_THAT(b->at({3, 4}),
               Catch::Matchers::WithinAbs(0.2689414322376251, margin));
  REQUIRE_THAT(b->at({3, 5}),
               Catch::Matchers::WithinAbs(4.320740117691457e-05, margin));
}

TEST_CASE("applying the softmax function to a 4x6 tensor along the second "
          "dimension") {
  auto a = Tensor<double>::create(
      Shape{4, 6},
      std::vector<double>{1, 2, 3,  4,  -6, 8, 7,  2,  9,   13, -5, 1,
                          0, 9, 15, -4, 17, 5, -6, 12, -16, 20, 16, -2});
  auto b = Tensor<double>::create(Shape{4, 6});
  a->softmax(1, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}),
               Catch::Matchers::WithinAbs(0.0008866608841344714, margin));
  REQUIRE_THAT(b->at({0, 1}),
               Catch::Matchers::WithinAbs(0.0024101941380649805, margin));
  REQUIRE_THAT(b->at({0, 2}),
               Catch::Matchers::WithinAbs(0.006551587022840977, margin));
  REQUIRE_THAT(b->at({0, 3}),
               Catch::Matchers::WithinAbs(0.017809059470891953, margin));
  REQUIRE_THAT(b->at({0, 4}),
               Catch::Matchers::WithinAbs(8.085300464699685e-07, margin));
  REQUIRE_THAT(b->at({0, 5}),
               Catch::Matchers::WithinAbs(0.9723417162895203, margin));
  REQUIRE_THAT(b->at({1, 0}),
               Catch::Matchers::WithinAbs(0.0024282035883516073, margin));
  REQUIRE_THAT(b->at({1, 1}),
               Catch::Matchers::WithinAbs(1.6361105735995807e-05, margin));
  REQUIRE_THAT(b->at({1, 2}),
               Catch::Matchers::WithinAbs(0.01794213242828846, margin));
  REQUIRE_THAT(b->at({1, 3}),
               Catch::Matchers::WithinAbs(0.9796072244644165, margin));
  REQUIRE_THAT(b->at({1, 4}),
               Catch::Matchers::WithinAbs(1.491939727316094e-08, margin));
  REQUIRE_THAT(b->at({1, 5}),
               Catch::Matchers::WithinAbs(6.018914973537903e-06, margin));
  REQUIRE_THAT(b->at({2, 0}),
               Catch::Matchers::WithinAbs(3.645347845804281e-08, margin));
  REQUIRE_THAT(b->at({2, 1}),
               Catch::Matchers::WithinAbs(0.00029538560193032026, margin));
  REQUIRE_THAT(b->at({2, 2}),
               Catch::Matchers::WithinAbs(0.11916705965995789, margin));
  REQUIRE_THAT(b->at({2, 3}),
               Catch::Matchers::WithinAbs(6.676687536177894e-10, margin));
  REQUIRE_THAT(b->at({2, 4}),
               Catch::Matchers::WithinAbs(0.8805320858955383, margin));
  REQUIRE_THAT(b->at({2, 5}),
               Catch::Matchers::WithinAbs(5.410176072473405e-06, margin));
  REQUIRE_THAT(b->at({3, 0}),
               Catch::Matchers::WithinAbs(5.015543102365738e-12, margin));
  REQUIRE_THAT(b->at({3, 1}),
               Catch::Matchers::WithinAbs(0.00032932040630839765, margin));
  REQUIRE_THAT(b->at({3, 2}),
               Catch::Matchers::WithinAbs(2.277052996417522e-16, margin));
  REQUIRE_THAT(b->at({3, 3}),
               Catch::Matchers::WithinAbs(0.9816903471946716, margin));
  REQUIRE_THAT(b->at({3, 4}),
               Catch::Matchers::WithinAbs(0.017980286851525307, margin));
  REQUIRE_THAT(b->at({3, 5}),
               Catch::Matchers::WithinAbs(2.738393956036589e-10, margin));
}

TEST_CASE("applying the log function to a tensor into an incompatible output "
          "tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, 3, 4});
  auto b = Tensor<int>::create(Shape{3, 2});
  REQUIRE_THROWS_AS(a->log(*b), std::invalid_argument);
}

TEST_CASE("applying the log function to a tensor") {
  auto a = Tensor<double>::create(Shape{2, 4},
                                  std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<double>::create(Shape{2, 4});
  a->log(*b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(b->at({0, 1}),
               Catch::Matchers::WithinAbs(0.6931471824645996, margin));
  REQUIRE_THAT(b->at({0, 2}),
               Catch::Matchers::WithinAbs(1.0986123085021973, margin));
  REQUIRE_THAT(b->at({0, 3}),
               Catch::Matchers::WithinAbs(1.3862943649291992, margin));
  REQUIRE_THAT(b->at({1, 0}),
               Catch::Matchers::WithinAbs(1.6094379425048828, margin));
  REQUIRE_THAT(b->at({1, 1}),
               Catch::Matchers::WithinAbs(1.7917594909667969, margin));
  REQUIRE_THAT(b->at({1, 2}),
               Catch::Matchers::WithinAbs(1.945910096168518, margin));
  REQUIRE_THAT(b->at({1, 3}),
               Catch::Matchers::WithinAbs(2.079441547393799, margin));
}

TEST_CASE(
    "applying the multiply function to a tensor into an incompatible output "
    "tensor") {
  auto a = Tensor<int>::create(Shape{2, 2});
  auto b = Tensor<int>::create(Shape{2, 2});
  auto c = Tensor<int>::create(Shape{3, 2});
  REQUIRE_THROWS_AS(a->mul(*b, *c), std::invalid_argument);
}

TEST_CASE(
    "applying the multiply function to a tensor with an incompatible shape") {
  auto a = Tensor<int>::create(Shape{2, 2});
  auto b = Tensor<int>::create(Shape{3, 2});
  auto c = Tensor<int>::create(Shape{2, 2});
  REQUIRE_THROWS_AS(a->mul(*b, *c), std::invalid_argument);
}

TEST_CASE("applying the multiply function to a tensor") {
  auto a = Tensor<double>::create(Shape{2, 4},
                                  std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<double>::create(
      Shape{2, 4}, std::vector<double>{3, 4, -3, 2, 1, 0, 5, -6});
  auto c = Tensor<double>::create(Shape{2, 4});
  a->mul(*b, *c);
  const double margin = 1e-6;
  REQUIRE_THAT(c->at({0, 0}), Catch::Matchers::WithinAbs(3, margin));
  REQUIRE_THAT(c->at({0, 1}), Catch::Matchers::WithinAbs(8, margin));
  REQUIRE_THAT(c->at({0, 2}), Catch::Matchers::WithinAbs(-9, margin));
  REQUIRE_THAT(c->at({0, 3}), Catch::Matchers::WithinAbs(8, margin));
  REQUIRE_THAT(c->at({1, 0}), Catch::Matchers::WithinAbs(5, margin));
  REQUIRE_THAT(c->at({1, 1}), Catch::Matchers::WithinAbs(0, margin));
  REQUIRE_THAT(c->at({1, 2}), Catch::Matchers::WithinAbs(35, margin));
  REQUIRE_THAT(c->at({1, 3}), Catch::Matchers::WithinAbs(-48, margin));
}

TEST_CASE("applying the power function to a tensor with a power of 0") {
  auto a = Tensor<double>::create(Shape{2, 4},
                                  std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<double>::create(Shape{2, 4});
  REQUIRE_THROWS_AS(a->pow(0, *b), std::logic_error);
}

TEST_CASE("applying the power function to a tensor with a power of 1") {
  auto a = Tensor<double>::create(Shape{2, 4},
                                  std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<double>::create(Shape{2, 4});
  REQUIRE_THROWS_AS(a->pow(1, *b), std::logic_error);
}

TEST_CASE("applying the power function to a tensor with a power of 2") {
  auto a = Tensor<int>::create(Shape{2, 4},
                               std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<int>::create(Shape{2, 4});
  a->pow(2, *b);
  REQUIRE(b->at({0, 0}) == 1);
  REQUIRE(b->at({0, 1}) == 4);
  REQUIRE(b->at({0, 2}) == 9);
  REQUIRE(b->at({0, 3}) == 16);
  REQUIRE(b->at({1, 0}) == 25);
  REQUIRE(b->at({1, 1}) == 36);
  REQUIRE(b->at({1, 2}) == 49);
  REQUIRE(b->at({1, 3}) == 64);
}

TEST_CASE("applying the power function to a tensor with a power of -2") {
  auto a = Tensor<double>::create(Shape{2, 4},
                                  std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  auto b = Tensor<double>::create(Shape{2, 4});
  a->pow(-2, *b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(b->at({0, 1}), Catch::Matchers::WithinAbs(1.0 / 4.0, margin));
  REQUIRE_THAT(b->at({0, 2}), Catch::Matchers::WithinAbs(1.0 / 9.0, margin));
  REQUIRE_THAT(b->at({0, 3}), Catch::Matchers::WithinAbs(1.0 / 16.0, margin));
  REQUIRE_THAT(b->at({1, 0}), Catch::Matchers::WithinAbs(1.0 / 25.0, margin));
  REQUIRE_THAT(b->at({1, 1}), Catch::Matchers::WithinAbs(1.0 / 36.0, margin));
  REQUIRE_THAT(b->at({1, 2}), Catch::Matchers::WithinAbs(1.0 / 49.0, margin));
  REQUIRE_THAT(b->at({1, 3}), Catch::Matchers::WithinAbs(1.0 / 64.0, margin));
}

TEST_CASE("negating a tensor into an incompatible output tensor") {
  auto a = Tensor<int>::create(Shape{2, 2});
  auto b = Tensor<int>::create(Shape{3, 2});
  REQUIRE_THROWS_AS(a->neg(*b), std::invalid_argument);
}

TEST_CASE("negating a tensor") {
  auto a = Tensor<int>::create(Shape{2, 2}, std::vector<int>{1, 2, -3, 4});
  auto b = Tensor<int>::create(Shape{2, 2});
  a->neg(*b);
  REQUIRE(b->at({0, 0}) == -1);
  REQUIRE(b->at({0, 1}) == -2);
  REQUIRE(b->at({1, 0}) == 3);
  REQUIRE(b->at({1, 1}) == -4);
}

TEST_CASE("summing a tensor") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{1});
  a->sum(*b);
  REQUIRE(b->at({0}) == 21);
}

TEST_CASE("summing a tensor into an incompatible output tensor") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{1, 1});
  REQUIRE_THROWS_AS(a->sum(*b), std::invalid_argument);
}

TEST_CASE("setting a leaf tensor to require a gradient") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  a->set_requires_grad(true);
  REQUIRE(a->requires_grad());
}

TEST_CASE("setting an inner tensor to require a gradient") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{2, 5});
  auto c = Tensor<int>::create(Shape{2, 5});
  a->add(*b, *c);
  REQUIRE(!a->requires_grad());
  REQUIRE(!b->requires_grad());
  REQUIRE_THROWS_AS(c->requires_grad(), std::logic_error);
  REQUIRE_NOTHROW(a->set_requires_grad(true));
  REQUIRE_NOTHROW(b->set_requires_grad(true));
  REQUIRE_THROWS_AS(c->set_requires_grad(true), std::logic_error);
  REQUIRE(a->requires_grad());
  REQUIRE(b->requires_grad());
}

TEST_CASE("backward pass after add") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{2, 5},
                               std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto c = Tensor<int>::create(Shape{2, 5});
  auto d = Tensor<int>::create(Shape{1});
  a->set_requires_grad(true);
  b->set_requires_grad(true);
  a->add(*b, *c);
  c->sum(*d);
  auto compute_graph = d->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());
  const auto &a_grad = a->grad();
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
  const auto &b_grad = b->grad();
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
  REQUIRE_THROWS_AS(c->grad(), std::logic_error);
  REQUIRE_THROWS_AS(d->grad(), std::logic_error);
}

TEST_CASE("backward pass after add with two usages of leaf tensor") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{2, 5},
                               std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto c = Tensor<int>::create(Shape{2, 5});
  auto d = Tensor<int>::create(Shape{2, 5});
  auto e = Tensor<int>::create(Shape{2, 5});
  auto f = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  auto g = Tensor<int>::create(Shape{2, 5});
  auto h = Tensor<int>::create(Shape{1});

  a->set_requires_grad(true);
  f->set_requires_grad(true);

  a->add(*b, *c);
  a->add(*b, *d);
  c->add(*d, *e);
  f->add(*e, *g);
  g->sum(*h);

  auto compute_graph = h->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());

  const auto &a_grad = a->grad();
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

  const auto &f_grad = f->grad();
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

  REQUIRE_THROWS_AS(b->grad(), std::logic_error);
  REQUIRE_THROWS_AS(c->grad(), std::logic_error);
  REQUIRE_THROWS_AS(d->grad(), std::logic_error);
  REQUIRE_THROWS_AS(e->grad(), std::logic_error);
  REQUIRE_THROWS_AS(g->grad(), std::logic_error);
  REQUIRE_THROWS_AS(h->grad(), std::logic_error);
}

TEST_CASE("compute graph with non-unit tensor throws") {
  auto a = Tensor<int>::create(Shape{2, 5});
  REQUIRE_THROWS_AS(a->compute_graph(), std::invalid_argument);
}

TEST_CASE("checking the gradient before the backward pass throws") {
  auto a = Tensor<int>::create(Shape{2, 5});
  a->set_requires_grad(true);
  REQUIRE_THROWS_AS(a->grad(), std::logic_error);
}

TEST_CASE("multiple forward and backward passes, resetting after each") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{2, 5},
                               std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto c = Tensor<int>::create(Shape{2, 5});
  auto d = Tensor<int>::create(Shape{2, 5});
  auto e = Tensor<int>::create(Shape{2, 5});
  auto f = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  auto g = Tensor<int>::create(Shape{2, 5});
  auto h = Tensor<int>::create(Shape{1});

  a->set_requires_grad(true);
  f->set_requires_grad(true);

  for (int i = 0; i < 10; i++) {

    a->add(*b, *c);
    a->add(*b, *d);
    c->add(*d, *e);
    f->add(*e, *g);
    g->sum(*h);

    auto compute_graph = h->compute_graph();
    REQUIRE_NOTHROW(compute_graph.backward());

    const auto &a_grad = a->grad();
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

    const auto &f_grad = f->grad();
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

    REQUIRE_THROWS_AS(b->grad(), std::logic_error);
    REQUIRE_THROWS_AS(c->grad(), std::logic_error);
    REQUIRE_THROWS_AS(d->grad(), std::logic_error);
    REQUIRE_THROWS_AS(e->grad(), std::logic_error);
    REQUIRE_THROWS_AS(g->grad(), std::logic_error);
    REQUIRE_THROWS_AS(h->grad(), std::logic_error);

    compute_graph.reset();
  }
}

TEST_CASE("zero grad before backward pass throws") {
  auto a = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<int>::create(Shape{2, 5},
                               std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto c = Tensor<int>::create(Shape{2, 5});
  auto d = Tensor<int>::create(Shape{2, 5});
  auto e = Tensor<int>::create(Shape{2, 5});
  auto f = Tensor<int>::create(
      Shape{2, 5}, std::vector<int>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1});
  auto g = Tensor<int>::create(Shape{2, 5});
  auto h = Tensor<int>::create(Shape{1});

  a->set_requires_grad(true);
  f->set_requires_grad(true);

  a->add(*b, *c);
  a->add(*b, *d);
  c->add(*d, *e);
  f->add(*e, *g);
  g->sum(*h);

  auto compute_graph = h->compute_graph();

  REQUIRE_THROWS_AS(compute_graph.reset(), std::logic_error);
  REQUIRE_THROWS_AS(a->zero_grad(), std::logic_error);
  REQUIRE_THROWS_AS(f->zero_grad(), std::logic_error);
}

TEST_CASE("backward pass after power of 2") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<double>::create(Shape{2, 5});
  auto c = Tensor<double>::create(Shape{1});
  a->set_requires_grad(true);
  a->pow(2, *b);
  b->sum(*c);
  auto compute_graph = c->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());
  const auto &a_grad = a->grad();
  const double margin = 1e-6;
  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(-2.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(-8.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(8.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(18.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(18.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(8.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(-8.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(-10.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(14.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(4.0, margin));
}

TEST_CASE("backward pass after power of 3") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 0, 4, -4, -5, 7, 2});
  auto b = Tensor<double>::create(Shape{2, 5});
  auto c = Tensor<double>::create(Shape{1});
  a->set_requires_grad(true);
  a->pow(3, *b);
  b->sum(*c);
  auto compute_graph = c->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());
  const auto &a_grad = a->grad();
  const double margin = 1e-6;
  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(48.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(48.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(243.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(48.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(48.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(75.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(147.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(12.0, margin));
}

TEST_CASE("backward pass after power of -2") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<double>::create(Shape{2, 5});
  auto c = Tensor<double>::create(Shape{1});
  a->set_requires_grad(true);
  a->pow(-2, *b);
  b->sum(*c);
  auto compute_graph = c->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());
  const auto &a_grad = a->grad();
  const double margin = 1e-6;
  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(0.03125, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(-0.03125, margin));
  REQUIRE_THAT(a_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.0027434842195361853, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-0.0027434842195361853, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(-0.03125, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(0.03125, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(0.01600000075995922, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(-0.0058309040032327175, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(-0.25, margin));
}

TEST_CASE("sub forward pass") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{1, 2, 2, -5, -9, 1, 8, -4, -5, 3});
  auto c = Tensor<double>::create(Shape{2, 5});
  a->sub(*b, *c);
  const double margin = 1e-6;
  REQUIRE_THAT(c->at({0, 0}), Catch::Matchers::WithinAbs(-2.0, margin));
  REQUIRE_THAT(c->at({0, 1}), Catch::Matchers::WithinAbs(-6.0, margin));
  REQUIRE_THAT(c->at({0, 2}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(c->at({0, 3}), Catch::Matchers::WithinAbs(14.0, margin));
  REQUIRE_THAT(c->at({0, 4}), Catch::Matchers::WithinAbs(18.0, margin));
  REQUIRE_THAT(c->at({1, 0}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(c->at({1, 1}), Catch::Matchers::WithinAbs(-12.0, margin));
  REQUIRE_THAT(c->at({1, 2}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(c->at({1, 3}), Catch::Matchers::WithinAbs(12.0, margin));
  REQUIRE_THAT(c->at({1, 4}), Catch::Matchers::WithinAbs(-1.0, margin));
}

TEST_CASE("sub backward pass") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  a->set_requires_grad(true);
  auto b = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{1, 2, 2, -5, -9, 1, 8, -4, -5, 3});
  b->set_requires_grad(true);
  auto c = Tensor<double>::create(Shape{2, 5});
  auto d = Tensor<double>::create(Shape{2, 5});
  auto e = Tensor<double>::create(Shape{1});
  a->sub(*b, *c);
  c->pow(2, *d);
  d->sum(*e);
  auto compute_graph = e->compute_graph();
  compute_graph.backward();
  const auto &a_grad = a->grad();
  const auto &b_grad = b->grad();
  const double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(-4.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(-12.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(4.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(28.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(36.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(6.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(-24.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(-2.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(24.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(-2.0, margin));

  REQUIRE_THAT(b_grad.at({0, 0}), Catch::Matchers::WithinAbs(4.0, margin));
  REQUIRE_THAT(b_grad.at({0, 1}), Catch::Matchers::WithinAbs(12.0, margin));
  REQUIRE_THAT(b_grad.at({0, 2}), Catch::Matchers::WithinAbs(-4.0, margin));
  REQUIRE_THAT(b_grad.at({0, 3}), Catch::Matchers::WithinAbs(-28.0, margin));
  REQUIRE_THAT(b_grad.at({0, 4}), Catch::Matchers::WithinAbs(-36.0, margin));
  REQUIRE_THAT(b_grad.at({1, 0}), Catch::Matchers::WithinAbs(-6.0, margin));
  REQUIRE_THAT(b_grad.at({1, 1}), Catch::Matchers::WithinAbs(24.0, margin));
  REQUIRE_THAT(b_grad.at({1, 2}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(b_grad.at({1, 3}), Catch::Matchers::WithinAbs(-24.0, margin));
  REQUIRE_THAT(b_grad.at({1, 4}), Catch::Matchers::WithinAbs(2.0, margin));
}

TEST_CASE("mean forward pass") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  auto b = Tensor<double>::create(Shape{1});
  a->mean(*b);
  const double margin = 1e-6;
  REQUIRE_THAT(b->at({0}),
               Catch::Matchers::WithinAbs(2.0999999046325684, margin));
}

TEST_CASE("mean backward pass") {
  auto a = Tensor<double>::create(
      Shape{2, 5}, std::vector<double>{-1, -4, 4, 9, 9, 4, -4, -5, 7, 2});
  a->set_requires_grad(true);
  auto b = Tensor<double>::create(Shape{1});
  a->mean(*b);
  auto compute_graph = b->compute_graph();
  compute_graph.backward();
  const auto &a_grad = a->grad();
  const double margin = 1e-6;
  REQUIRE_THAT(a_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
  REQUIRE_THAT(a_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(0.10000000149011612, margin));
}

TEST_CASE("relu backward pass") {
  auto a = Tensor<double>::create(
      Shape{3, 5},
      std::vector<double>{-1, 3, 6, 2, 0, 5, -8, 3, 9, 2, 11, -9, 7, 7, -5});
  auto b = Tensor<double>::create(Shape{3, 5});
  auto c = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->relu(*b);
  b->sum(*c);

  auto compute_graph = c->compute_graph();

  compute_graph.backward();

  const auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 0}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 1}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({2, 2}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 3}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 4}), Catch::Matchers::WithinAbs(0.0, margin));
}

TEST_CASE("log backward pass") {
  auto a = Tensor<double>::create(
      Shape{3, 5},
      std::vector<double>{-1, 3, 6, 2, 0, 5, -8, 3, 9, 2, 11, -9, 7, 7, -5});
  auto b = Tensor<double>::create(Shape{3, 5});
  auto c = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->log(*b);
  b->sum(*c);

  auto compute_graph = c->compute_graph();

  compute_graph.backward();

  const auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.3333333432674408, margin));
  REQUIRE_THAT(a_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.1666666716337204, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(0.5, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(
                   std::numeric_limits<double>::infinity(), margin));
  REQUIRE_THAT(a_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.20000000298023224, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(-0.125, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(0.3333333432674408, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.1111111119389534, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(0.5, margin));
  REQUIRE_THAT(a_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(0.09090909361839294, margin));
  REQUIRE_THAT(a_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.1111111119389534, margin));
  REQUIRE_THAT(a_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(0.1428571492433548, margin));
  REQUIRE_THAT(a_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(0.1428571492433548, margin));
  REQUIRE_THAT(a_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(-0.20000000298023224, margin));
}

TEST_CASE("neg backward pass") {
  auto a = Tensor<double>::create(
      Shape{3, 5},
      std::vector<double>{-1, 3, 6, 2, 0, 5, -8, 3, 9, 2, 11, -9, 7, 7, -5});
  auto b = Tensor<double>::create(Shape{3, 5});
  auto c = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->neg(*b);
  b->sum(*c);

  auto compute_graph = c->compute_graph();

  compute_graph.backward();

  const auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 0}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 1}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 2}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 3}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 4}), Catch::Matchers::WithinAbs(-1.0, margin));
}

TEST_CASE("softmax backward pass with dim 1") {
  auto a = Tensor<double>::create(
      Shape{4, 6},
      std::vector<double>{1, 2, 3,  4,  -6, 8, 7,  2,  9,   13, -5, 1,
                          0, 9, 15, -4, 17, 5, -6, 12, -16, 20, 16, -2});
  auto b = Tensor<double>::create(Shape{4, 6});

  auto c = Tensor<double>::create(Shape{4, 6});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->softmax(1, *b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  const auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.0016756621189415455, margin));
  REQUIRE_THAT(a_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(-0.004547577816992998, margin));
  REQUIRE_THAT(a_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.012307333759963512, margin));
  REQUIRE_THAT(a_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.03305383026599884, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-1.5294384638764313e-06, margin));
  REQUIRE_THAT(a_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.05158589780330658, margin));
  REQUIRE_THAT(a_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(-0.004650155548006296, margin));
  REQUIRE_THAT(a_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(-3.141141860396601e-05, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.0338035523891449, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.038496777415275574, margin));
  REQUIRE_THAT(a_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(-2.8643993843502358e-08, margin));
  REQUIRE_THAT(a_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(-1.1555740456969943e-05, margin));
  REQUIRE_THAT(a_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(-5.75627794319189e-08, margin));
  REQUIRE_THAT(a_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.00046626158291473985, margin));
  REQUIRE_THAT(a_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.15977218747138977, margin));
  REQUIRE_THAT(a_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(-1.0542992034956455e-09, margin));
  REQUIRE_THAT(a_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(0.16024711728096008, margin));
  REQUIRE_THAT(a_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(-8.543016519979574e-06, margin));
  REQUIRE_THAT(a_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(-9.670361733604693e-12, margin));
  REQUIRE_THAT(a_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(-0.0006347387679852545, margin));
  REQUIRE_THAT(a_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(-4.3903372017415493e-16, margin));
  REQUIRE_THAT(a_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(0.034655675292015076, margin));
  REQUIRE_THAT(a_grad.at({3, 4}),
               Catch::Matchers::WithinAbs(-0.03402082622051239, margin));
  REQUIRE_THAT(a_grad.at({3, 5}),
               Catch::Matchers::WithinAbs(-5.279838788396773e-10, margin));
}

TEST_CASE("softmax backward pass with dim 0") {
  auto a = Tensor<double>::create(
      Shape{4, 6},
      std::vector<double>{1, 2, 3,  4,  -6, 8, 7,  2,  9,   13, -5, 1,
                          0, 9, 15, -4, 17, 5, -6, 12, -16, 20, 16, -2});
  auto b = Tensor<double>::create(Shape{4, 6});

  auto c = Tensor<double>::create(Shape{4, 6});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->softmax(0, *b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  const auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE_THAT(a_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.00489521399140358, margin));
  REQUIRE_THAT(a_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(-7.865445513743907e-05, margin));
  REQUIRE_THAT(a_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-1.2197270734759513e-05, margin));
  REQUIRE_THAT(a_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-2.2445587433139735e-07, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-9.104112602686953e-11, margin));
  REQUIRE_THAT(a_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.0832085907459259, margin));
  REQUIRE_THAT(a_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.006703283172100782, margin));
  REQUIRE_THAT(a_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(-7.865445513743907e-05, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.004908533301204443, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(-0.0018171248957514763, margin));
  REQUIRE_THAT(a_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(-2.47475456793822e-10, margin));
  REQUIRE_THAT(a_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(-0.0015744823031127453, margin));
  REQUIRE_THAT(a_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(-0.0018036868423223495, margin));
  REQUIRE_THAT(a_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.08176153153181076, margin));
  REQUIRE_THAT(a_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(0.004920771811157465, margin));
  REQUIRE_THAT(a_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(-7.529656065319301e-11, margin));
  REQUIRE_THAT(a_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(0.1817154586315155, margin));
  REQUIRE_THAT(a_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(-0.08155582845211029, margin));
  REQUIRE_THAT(a_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(-4.474976776691619e-06, margin));
  REQUIRE_THAT(a_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(0.08191891014575958, margin));
  REQUIRE_THAT(a_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(-6.833924837698971e-14, margin));
  REQUIRE_THAT(a_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(0.001817238167859614, margin));
  REQUIRE_THAT(a_grad.at({3, 4}),
               Catch::Matchers::WithinAbs(-0.18171551823616028, margin));
  REQUIRE_THAT(a_grad.at({3, 5}),
               Catch::Matchers::WithinAbs(-7.846011430956423e-05, margin));
}

TEST_CASE("broadcast backward pass from 1x3 to 3x3") {
  auto a =
      Tensor<double>::create(Shape{1, 3}, std::vector<double>{-3.0, 0.0, 5.0});
  auto b = Tensor<double>::create(Shape{3, 3});
  auto c = Tensor<double>::create(Shape{3, 3});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0, 0}) == -18.0);
  REQUIRE(a_grad.at({0, 1}) == 0.0);
  REQUIRE(a_grad.at({0, 2}) == 30.0);
}

TEST_CASE("broadcast backward pass from 2x1 to 2x3") {
  auto a = Tensor<double>::create(Shape{2, 1}, std::vector<double>{-3.0, 5.0});
  auto b = Tensor<double>::create(Shape{2, 3});
  auto c = Tensor<double>::create(Shape{2, 3});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0, 0}) == -18.0);
  REQUIRE(a_grad.at({1, 0}) == 30.0);
}

TEST_CASE("broadcast backward pass from 2x1x3 to 2x2x3") {
  auto a = Tensor<double>::create(
      Shape{2, 1, 3}, std::vector<double>{-3.0, 0.0, 5.0, 6.0, -4.0, -1.0});
  auto b = Tensor<double>::create(Shape{2, 2, 3});
  auto c = Tensor<double>::create(Shape{2, 2, 3});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0, 0, 0}) == -12.0);
  REQUIRE(a_grad.at({0, 0, 1}) == 0.0);
  REQUIRE(a_grad.at({0, 0, 2}) == 20.0);
  REQUIRE(a_grad.at({1, 0, 0}) == 24.0);
  REQUIRE(a_grad.at({1, 0, 1}) == -16.0);
  REQUIRE(a_grad.at({1, 0, 2}) == -4.0);
}

TEST_CASE("broadcast backward pass from 1x3x1 to 2x3x3") {
  auto a = Tensor<double>::create(Shape{1, 3, 1},
                                  std::vector<double>{-3.0, 0.0, 5.0});
  auto b = Tensor<double>::create(Shape{2, 3, 3});
  auto c = Tensor<double>::create(Shape{2, 3, 3});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0, 0, 0}) == -36.0);
  REQUIRE(a_grad.at({0, 1, 0}) == 0.0);
  REQUIRE(a_grad.at({0, 2, 0}) == 60.0);
}

TEST_CASE("broadcast backward pass from from 1 to 8") {
  auto a = Tensor<double>::create(Shape{1}, std::vector<double>{-3.0});
  auto b = Tensor<double>::create(Shape{8});
  auto c = Tensor<double>::create(Shape{8});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0}) == -48.0);
}

TEST_CASE("broadcast backward pass for the same shape") {
  auto a = Tensor<double>::create(
      Shape{2, 3}, std::vector<double>{-3.0, 0.0, 5.0, 6.0, -4.0, -1.0});
  auto b = Tensor<double>::create(Shape{2, 3});
  auto c = Tensor<double>::create(Shape{2, 3});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  a->broadcast(*b);
  b->pow(2, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  auto &a_grad = a->grad();

  double margin = 1e-6;

  REQUIRE(a_grad.at({0, 0}) == -6.0);
  REQUIRE(a_grad.at({0, 1}) == 0.0);
  REQUIRE(a_grad.at({0, 2}) == 10.0);
  REQUIRE(a_grad.at({1, 0}) == 12.0);
  REQUIRE(a_grad.at({1, 1}) == -8.0);
  REQUIRE(a_grad.at({1, 2}) == -2.0);
}

TEST_CASE("mul backward pass") {
  auto a = Tensor<double>::create(
      Shape{3, 5},
      std::vector<double>{-1, 3, 6, 2, 0, 5, -8, 3, 9, 2, 11, -9, 7, 7, -5});
  auto b = Tensor<double>::create(
      Shape{3, 5},
      std::vector<double>{-5, 3, 2, 4, 8, 2, -3, 8, 7, 1, 3, -9, 8, 0, 3});
  auto c = Tensor<double>::create(Shape{3, 5});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  b->set_requires_grad(true);

  a->mul(*b, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();

  compute_graph.backward();

  double margin = 1e-6;

  const auto &a_grad = a->grad();
  const auto &b_grad = b->grad();

  REQUIRE_THAT(a_grad.at({0, 0}), Catch::Matchers::WithinAbs(-5.0, margin));
  REQUIRE_THAT(a_grad.at({0, 1}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(a_grad.at({0, 2}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(a_grad.at({0, 3}), Catch::Matchers::WithinAbs(4.0, margin));
  REQUIRE_THAT(a_grad.at({0, 4}), Catch::Matchers::WithinAbs(8.0, margin));
  REQUIRE_THAT(a_grad.at({1, 0}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(a_grad.at({1, 1}), Catch::Matchers::WithinAbs(-3.0, margin));
  REQUIRE_THAT(a_grad.at({1, 2}), Catch::Matchers::WithinAbs(8.0, margin));
  REQUIRE_THAT(a_grad.at({1, 3}), Catch::Matchers::WithinAbs(7.0, margin));
  REQUIRE_THAT(a_grad.at({1, 4}), Catch::Matchers::WithinAbs(1.0, margin));
  REQUIRE_THAT(a_grad.at({2, 0}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(a_grad.at({2, 1}), Catch::Matchers::WithinAbs(-9.0, margin));
  REQUIRE_THAT(a_grad.at({2, 2}), Catch::Matchers::WithinAbs(8.0, margin));
  REQUIRE_THAT(a_grad.at({2, 3}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a_grad.at({2, 4}), Catch::Matchers::WithinAbs(3.0, margin));

  REQUIRE_THAT(b_grad.at({0, 0}), Catch::Matchers::WithinAbs(-1.0, margin));
  REQUIRE_THAT(b_grad.at({0, 1}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(b_grad.at({0, 2}), Catch::Matchers::WithinAbs(6.0, margin));
  REQUIRE_THAT(b_grad.at({0, 3}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(b_grad.at({0, 4}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(b_grad.at({1, 0}), Catch::Matchers::WithinAbs(5.0, margin));
  REQUIRE_THAT(b_grad.at({1, 1}), Catch::Matchers::WithinAbs(-8.0, margin));
  REQUIRE_THAT(b_grad.at({1, 2}), Catch::Matchers::WithinAbs(3.0, margin));
  REQUIRE_THAT(b_grad.at({1, 3}), Catch::Matchers::WithinAbs(9.0, margin));
  REQUIRE_THAT(b_grad.at({1, 4}), Catch::Matchers::WithinAbs(2.0, margin));
  REQUIRE_THAT(b_grad.at({2, 0}), Catch::Matchers::WithinAbs(11.0, margin));
  REQUIRE_THAT(b_grad.at({2, 1}), Catch::Matchers::WithinAbs(-9.0, margin));
  REQUIRE_THAT(b_grad.at({2, 2}), Catch::Matchers::WithinAbs(7.0, margin));
  REQUIRE_THAT(b_grad.at({2, 3}), Catch::Matchers::WithinAbs(7.0, margin));
  REQUIRE_THAT(b_grad.at({2, 4}), Catch::Matchers::WithinAbs(-5.0, margin));
}

TEST_CASE("matmul backward pass") {
  auto a = Tensor<double>::create(
      Shape{3, 32},
      std::vector<double>{
          -1.3925e-01, 8.7893e-01,  -3.4438e-01, -1.2527e-01, -8.4756e-01,
          8.6326e-04,  -8.5128e-01, 2.8559e-01,  -4.0986e-01, -3.0478e-01,
          3.0879e-02,  -4.7160e-01, -5.5172e-01, 5.4832e-01,  1.2661e+00,
          -2.0513e+00, 2.8629e-01,  7.6620e-01,  5.1900e-01,  6.9624e-01,
          8.3514e-01,  -2.2283e-01, 2.4369e-01,  -3.8061e-01, -2.7614e-01,
          -1.1406e+00, -3.0663e-01, 8.6154e-02,  6.4751e-02,  -4.1157e-01,
          -1.0230e+00, 1.7422e+00,  1.3382e-01,  -4.0032e-01, -1.0403e+00,
          3.1743e-01,  -1.0657e+00, 8.5464e-01,  -7.7922e-01, 8.7934e-01,
          1.0374e-01,  7.5831e-01,  -6.1686e-01, -6.5049e-01, -7.1944e-01,
          1.4552e+00,  -2.3133e+00, 9.4042e-01,  -8.5171e-01, -1.5900e+00,
          -2.3615e-01, -7.8212e-01, -1.6833e-02, 7.9864e-01,  -1.5166e+00,
          -1.7977e-01, 6.0227e-01,  3.2002e-01,  -2.9200e-02, -1.2798e-01,
          -1.2477e-01, -1.9872e-01, -3.3493e-01, -8.4203e-01, -2.2012e-01,
          -6.4713e-01, 5.2355e-01,  1.4226e+00,  -1.0838e+00, -9.2467e-01,
          1.5387e+00,  1.9444e-01,  -2.5181e-02, 1.3648e-01,  -1.3806e-01,
          1.4350e+00,  -6.3866e-01, -1.8505e+00, 1.3576e-01,  9.6729e-01,
          -9.4612e-02, 9.4756e-01,  5.6353e-01,  5.2873e-01,  1.3761e+00,
          -6.4897e-01, 3.8407e-01,  4.4023e-01,  -5.4484e-01, -2.2076e-01,
          1.1918e-01,  -2.6108e-01, -7.1283e-01, -3.9326e-01, 2.9311e-01,
          -1.4442e-01});

  auto b = Tensor<double>::create(
      Shape{32, 16},
      std::vector<double>{
          0.1045,  -0.1201, 0.0213,  0.1162,  -0.1521, 0.0742,  -0.0203,
          0.0533,  0.1257,  0.0848,  -0.0529, -0.0105, 0.0398,  0.0075,
          0.1323,  0.0485,  0.1157,  -0.0015, 0.1149,  0.1217,  0.1075,
          0.0543,  -0.0600, -0.0534, 0.1074,  0.1374,  -0.1321, 0.1275,
          -0.0632, 0.0858,  -0.1646, 0.0737,  -0.0919, 0.0956,  -0.1303,
          -0.0790, -0.1758, 0.1400,  0.1724,  -0.0301, -0.1381, 0.0764,
          -0.1268, -0.0011, 0.1351,  -0.0763, 0.0155,  0.0673,  -0.0436,
          -0.0376, 0.0229,  -0.1486, -0.1571, -0.1262, 0.1448,  0.1370,
          -0.0228, -0.1648, 0.0925,  0.0264,  0.1689,  0.1284,  0.1192,
          -0.0137, 0.1445,  0.1196,  -0.1515, 0.1419,  -0.0258, -0.0644,
          -0.1265, -0.0083, 0.0607,  0.0794,  -0.0060, -0.0186, -0.1438,
          0.0498,  0.1021,  -0.1112, 0.0186,  -0.0007, 0.0655,  0.1675,
          0.0488,  -0.0571, 0.0999,  -0.0562, -0.1701, 0.0929,  0.0653,
          0.0233,  0.1674,  -0.0745, -0.0656, -0.1655, 0.1524,  0.0965,
          0.0407,  0.0980,  -0.0733, 0.1028,  -0.0991, -0.1696, -0.0352,
          -0.1628, 0.0386,  0.0482,  0.1069,  -0.0129, 0.0544,  -0.0702,
          -0.0045, -0.1355, 0.1467,  0.0033,  -0.0904, -0.0630, 0.0708,
          -0.1157, 0.1245,  0.0373,  0.0621,  0.0283,  -0.1671, 0.1349,
          0.0211,  -0.1656, -0.0495, 0.1665,  -0.1216, -0.1304, 0.0262,
          0.1247,  0.0542,  0.0535,  -0.0320, -0.1340, 0.1616,  -0.1315,
          -0.0680, -0.0156, -0.0449, 0.0755,  0.0196,  -0.1348, 0.0089,
          -0.0283, 0.0760,  0.0580,  0.1551,  -0.1371, 0.1600,  0.1567,
          0.1050,  0.0230,  -0.0224, -0.0596, 0.1433,  0.1312,  0.1491,
          -0.0519, 0.1080,  0.0518,  -0.1259, 0.0031,  0.0474,  -0.1385,
          -0.0301, 0.0060,  -0.1711, 0.0318,  0.0190,  0.1078,  -0.0598,
          0.1268,  -0.0815, -0.0075, -0.0089, -0.0703, 0.0624,  0.1446,
          -0.0508, -0.1677, -0.1431, -0.1644, -0.0316, -0.0976, -0.1007,
          -0.0328, 0.0403,  0.1751,  0.1572,  -0.1360, -0.1357, 0.0603,
          0.1717,  -0.0876, 0.0647,  0.0165,  -0.0223, 0.0892,  0.0278,
          0.1479,  0.1463,  -0.0686, -0.1431, -0.1663, 0.0606,  -0.0716,
          0.1476,  0.1615,  -0.0087, 0.0451,  0.1585,  -0.0590, -0.0490,
          -0.0455, 0.0573,  -0.0647, 0.0670,  -0.0420, -0.1543, -0.1588,
          -0.0586, 0.0648,  0.1371,  -0.0166, 0.0813,  -0.1303, 0.0526,
          -0.1571, 0.0837,  0.0768,  0.1053,  0.1302,  0.0188,  0.1112,
          -0.0861, 0.1478,  0.0694,  0.0325,  0.1027,  0.0615,  0.1154,
          -0.0966, -0.1200, 0.0343,  0.0537,  -0.1039, 0.1355,  -0.1592,
          -0.0330, -0.0604, -0.1750, -0.0825, -0.1049, -0.0215, -0.0034,
          -0.0939, 0.0641,  -0.1545, -0.1576, -0.0191, 0.0710,  -0.0767,
          0.1113,  0.0419,  0.0237,  0.0231,  -0.1243, -0.1606, 0.0725,
          0.0149,  -0.1021, 0.0244,  -0.0950, -0.0844, 0.0291,  -0.0698,
          -0.0655, -0.1026, 0.0209,  -0.0921, -0.0581, 0.1079,  -0.1057,
          -0.0724, -0.1724, 0.0317,  -0.0859, -0.0237, 0.0061,  -0.0592,
          -0.0931, -0.0993, 0.1324,  -0.1382, 0.0112,  0.1569,  -0.1576,
          0.1412,  0.0586,  0.0172,  -0.1067, -0.1359, -0.1513, 0.0741,
          0.1383,  -0.1060, 0.1107,  -0.0867, 0.0667,  -0.0200, 0.0846,
          0.1339,  0.1209,  -0.1475, -0.1515, -0.0994, 0.1505,  -0.1486,
          0.0314,  0.0788,  0.1361,  -0.0083, -0.1231, 0.0142,  -0.0625,
          -0.1446, -0.0660, -0.0349, 0.1538,  0.1748,  -0.0064, -0.0189,
          0.0062,  0.0533,  -0.1466, -0.1765, -0.0545, 0.0722,  -0.0834,
          -0.0205, -0.0022, -0.0024, 0.1566,  0.0420,  -0.1600, -0.1269,
          -0.0872, -0.1094, -0.1675, -0.0086, 0.1233,  -0.0753, -0.0621,
          -0.1416, -0.0707, 0.1340,  -0.0449, -0.1708, 0.0272,  0.1716,
          -0.0074, -0.1677, 0.0336,  0.0216,  -0.0924, -0.1276, -0.1610,
          -0.0573, 0.1714,  -0.0714, -0.0938, 0.1298,  -0.0129, -0.0071,
          -0.1213, 0.1078,  -0.0479, -0.1183, 0.0686,  -0.0591, -0.1280,
          0.1222,  0.0673,  -0.1216, 0.0849,  0.1322,  0.0418,  0.0357,
          -0.0965, -0.0917, 0.1108,  -0.0766, 0.0302,  0.0114,  0.1750,
          0.0232,  -0.1681, -0.1041, 0.1510,  0.1091,  0.1266,  0.1110,
          -0.1262, 0.0559,  -0.0704, 0.1377,  0.1743,  -0.0777, -0.1611,
          0.0208,  0.0788,  -0.0626, -0.1179, -0.0372, -0.0628, 0.0107,
          0.0935,  0.1533,  0.0236,  0.1056,  0.0127,  -0.1091, -0.1265,
          0.0623,  -0.1319, 0.0435,  -0.1627, 0.1497,  0.1340,  -0.1310,
          0.0334,  0.0817,  -0.0125, 0.0023,  -0.0916, 0.1712,  -0.0240,
          -0.0433, 0.1381,  -0.1004, 0.1056,  -0.1257, -0.1403, -0.0994,
          0.0566,  -0.0955, 0.1368,  0.0526,  -0.1033, -0.0941, -0.1457,
          0.1082,  -0.0904, 0.0311,  -0.1628, -0.0157, 0.1731,  -0.0247,
          0.1133,  -0.0202, -0.0888, 0.0413,  0.0815,  -0.1012, -0.0208,
          0.1357,  0.0047,  -0.1123, 0.0380,  0.0641,  -0.0526, -0.0462,
          -0.0831, -0.1421, 0.0156,  0.1198,  -0.0033, 0.0644,  -0.0459,
          -0.1393, 0.1672,  -0.0979, 0.0414,  0.1242,  0.0556,  0.1520,
          0.1213,  0.1709,  0.1566,  0.1736,  -0.1148, -0.1738, -0.0840,
          -0.1042, -0.1013, 0.0098,  0.0221,  -0.1363, -0.1619, 0.0511,
          -0.0153, 0.0317,  0.0175,  0.0431,  -0.0613, -0.0492, -0.0463,
          -0.0641});

  auto c = Tensor<double>::create(Shape{3, 16});
  auto d = Tensor<double>::create(Shape{1});

  a->set_requires_grad(true);
  b->set_requires_grad(true);

  a->matmul(*b, *c);
  c->sum(*d);

  auto compute_graph = d->compute_graph();
  REQUIRE_NOTHROW(compute_graph.backward());

  const double margin = 1e-6;

  const auto &a_grad = a->grad();

  REQUIRE_THAT(a_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(0.4521999955177307, margin));
  REQUIRE_THAT(a_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.5711000561714172, margin));
  REQUIRE_THAT(a_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.14709997177124023, margin));
  REQUIRE_THAT(a_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.125699982047081, margin));
  REQUIRE_THAT(a_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(0.04190004616975784, margin));
  REQUIRE_THAT(a_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.15949998795986176, margin));
  REQUIRE_THAT(a_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(0.11539996415376663, margin));
  REQUIRE_THAT(a_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(-0.11280000954866409, margin));
  REQUIRE_THAT(a_grad.at({0, 8}),
               Catch::Matchers::WithinAbs(-0.06530003249645233, margin));
  REQUIRE_THAT(a_grad.at({0, 9}),
               Catch::Matchers::WithinAbs(0.6546000242233276, margin));
  REQUIRE_THAT(a_grad.at({0, 10}),
               Catch::Matchers::WithinAbs(0.07350000739097595, margin));
  REQUIRE_THAT(a_grad.at({0, 11}),
               Catch::Matchers::WithinAbs(-0.534500002861023, margin));
  REQUIRE_THAT(a_grad.at({0, 12}),
               Catch::Matchers::WithinAbs(0.12200000882148743, margin));
  REQUIRE_THAT(a_grad.at({0, 13}),
               Catch::Matchers::WithinAbs(0.043999940156936646, margin));
  REQUIRE_THAT(a_grad.at({0, 14}),
               Catch::Matchers::WithinAbs(0.5608999729156494, margin));
  REQUIRE_THAT(a_grad.at({0, 15}),
               Catch::Matchers::WithinAbs(-0.225600004196167, margin));
  REQUIRE_THAT(a_grad.at({0, 16}),
               Catch::Matchers::WithinAbs(-0.5814000368118286, margin));
  REQUIRE_THAT(a_grad.at({0, 17}),
               Catch::Matchers::WithinAbs(-0.5779999494552612, margin));
  REQUIRE_THAT(a_grad.at({0, 18}),
               Catch::Matchers::WithinAbs(-0.2740999460220337, margin));
  REQUIRE_THAT(a_grad.at({0, 19}),
               Catch::Matchers::WithinAbs(-0.27580004930496216, margin));
  REQUIRE_THAT(a_grad.at({0, 20}),
               Catch::Matchers::WithinAbs(0.12629997730255127, margin));
  REQUIRE_THAT(a_grad.at({0, 21}),
               Catch::Matchers::WithinAbs(-0.6392999887466431, margin));
  REQUIRE_THAT(a_grad.at({0, 22}),
               Catch::Matchers::WithinAbs(-0.40529996156692505, margin));
  REQUIRE_THAT(a_grad.at({0, 23}),
               Catch::Matchers::WithinAbs(-0.4924999177455902, margin));
  REQUIRE_THAT(a_grad.at({0, 24}),
               Catch::Matchers::WithinAbs(0.32029998302459717, margin));
  REQUIRE_THAT(a_grad.at({0, 25}),
               Catch::Matchers::WithinAbs(0.19500000774860382, margin));
  REQUIRE_THAT(a_grad.at({0, 26}),
               Catch::Matchers::WithinAbs(-0.09319998323917389, margin));
  REQUIRE_THAT(a_grad.at({0, 27}),
               Catch::Matchers::WithinAbs(-0.10189999639987946, margin));
  REQUIRE_THAT(a_grad.at({0, 28}),
               Catch::Matchers::WithinAbs(-0.08069997280836105, margin));
  REQUIRE_THAT(a_grad.at({0, 29}),
               Catch::Matchers::WithinAbs(-0.14640000462532043, margin));
  REQUIRE_THAT(a_grad.at({0, 30}),
               Catch::Matchers::WithinAbs(0.6522000432014465, margin));
  REQUIRE_THAT(a_grad.at({0, 31}),
               Catch::Matchers::WithinAbs(-0.6485999822616577, margin));
  REQUIRE_THAT(a_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.4521999955177307, margin));
  REQUIRE_THAT(a_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(0.5711000561714172, margin));
  REQUIRE_THAT(a_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.14709997177124023, margin));
  REQUIRE_THAT(a_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.125699982047081, margin));
  REQUIRE_THAT(a_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(0.04190004616975784, margin));
  REQUIRE_THAT(a_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(0.15949998795986176, margin));
  REQUIRE_THAT(a_grad.at({1, 6}),
               Catch::Matchers::WithinAbs(0.11539996415376663, margin));
  REQUIRE_THAT(a_grad.at({1, 7}),
               Catch::Matchers::WithinAbs(-0.11280000954866409, margin));
  REQUIRE_THAT(a_grad.at({1, 8}),
               Catch::Matchers::WithinAbs(-0.06530003249645233, margin));
  REQUIRE_THAT(a_grad.at({1, 9}),
               Catch::Matchers::WithinAbs(0.6546000242233276, margin));
  REQUIRE_THAT(a_grad.at({1, 10}),
               Catch::Matchers::WithinAbs(0.07350000739097595, margin));
  REQUIRE_THAT(a_grad.at({1, 11}),
               Catch::Matchers::WithinAbs(-0.534500002861023, margin));
  REQUIRE_THAT(a_grad.at({1, 12}),
               Catch::Matchers::WithinAbs(0.12200000882148743, margin));
  REQUIRE_THAT(a_grad.at({1, 13}),
               Catch::Matchers::WithinAbs(0.043999940156936646, margin));
  REQUIRE_THAT(a_grad.at({1, 14}),
               Catch::Matchers::WithinAbs(0.5608999729156494, margin));
  REQUIRE_THAT(a_grad.at({1, 15}),
               Catch::Matchers::WithinAbs(-0.225600004196167, margin));
  REQUIRE_THAT(a_grad.at({1, 16}),
               Catch::Matchers::WithinAbs(-0.5814000368118286, margin));
  REQUIRE_THAT(a_grad.at({1, 17}),
               Catch::Matchers::WithinAbs(-0.5779999494552612, margin));
  REQUIRE_THAT(a_grad.at({1, 18}),
               Catch::Matchers::WithinAbs(-0.2740999460220337, margin));
  REQUIRE_THAT(a_grad.at({1, 19}),
               Catch::Matchers::WithinAbs(-0.27580004930496216, margin));
  REQUIRE_THAT(a_grad.at({1, 20}),
               Catch::Matchers::WithinAbs(0.12629997730255127, margin));
  REQUIRE_THAT(a_grad.at({1, 21}),
               Catch::Matchers::WithinAbs(-0.6392999887466431, margin));
  REQUIRE_THAT(a_grad.at({1, 22}),
               Catch::Matchers::WithinAbs(-0.40529996156692505, margin));
  REQUIRE_THAT(a_grad.at({1, 23}),
               Catch::Matchers::WithinAbs(-0.4924999177455902, margin));
  REQUIRE_THAT(a_grad.at({1, 24}),
               Catch::Matchers::WithinAbs(0.32029998302459717, margin));
  REQUIRE_THAT(a_grad.at({1, 25}),
               Catch::Matchers::WithinAbs(0.19500000774860382, margin));
  REQUIRE_THAT(a_grad.at({1, 26}),
               Catch::Matchers::WithinAbs(-0.09319998323917389, margin));
  REQUIRE_THAT(a_grad.at({1, 27}),
               Catch::Matchers::WithinAbs(-0.10189999639987946, margin));
  REQUIRE_THAT(a_grad.at({1, 28}),
               Catch::Matchers::WithinAbs(-0.08069997280836105, margin));
  REQUIRE_THAT(a_grad.at({1, 29}),
               Catch::Matchers::WithinAbs(-0.14640000462532043, margin));
  REQUIRE_THAT(a_grad.at({1, 30}),
               Catch::Matchers::WithinAbs(0.6522000432014465, margin));
  REQUIRE_THAT(a_grad.at({1, 31}),
               Catch::Matchers::WithinAbs(-0.6485999822616577, margin));
  REQUIRE_THAT(a_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(0.4521999955177307, margin));
  REQUIRE_THAT(a_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(0.5711000561714172, margin));
  REQUIRE_THAT(a_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.14709997177124023, margin));
  REQUIRE_THAT(a_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(0.125699982047081, margin));
  REQUIRE_THAT(a_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(0.04190004616975784, margin));
  REQUIRE_THAT(a_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(0.15949998795986176, margin));
  REQUIRE_THAT(a_grad.at({2, 6}),
               Catch::Matchers::WithinAbs(0.11539996415376663, margin));
  REQUIRE_THAT(a_grad.at({2, 7}),
               Catch::Matchers::WithinAbs(-0.11280000954866409, margin));
  REQUIRE_THAT(a_grad.at({2, 8}),
               Catch::Matchers::WithinAbs(-0.06530003249645233, margin));
  REQUIRE_THAT(a_grad.at({2, 9}),
               Catch::Matchers::WithinAbs(0.6546000242233276, margin));
  REQUIRE_THAT(a_grad.at({2, 10}),
               Catch::Matchers::WithinAbs(0.07350000739097595, margin));
  REQUIRE_THAT(a_grad.at({2, 11}),
               Catch::Matchers::WithinAbs(-0.534500002861023, margin));
  REQUIRE_THAT(a_grad.at({2, 12}),
               Catch::Matchers::WithinAbs(0.12200000882148743, margin));
  REQUIRE_THAT(a_grad.at({2, 13}),
               Catch::Matchers::WithinAbs(0.043999940156936646, margin));
  REQUIRE_THAT(a_grad.at({2, 14}),
               Catch::Matchers::WithinAbs(0.5608999729156494, margin));
  REQUIRE_THAT(a_grad.at({2, 15}),
               Catch::Matchers::WithinAbs(-0.225600004196167, margin));
  REQUIRE_THAT(a_grad.at({2, 16}),
               Catch::Matchers::WithinAbs(-0.5814000368118286, margin));
  REQUIRE_THAT(a_grad.at({2, 17}),
               Catch::Matchers::WithinAbs(-0.5779999494552612, margin));
  REQUIRE_THAT(a_grad.at({2, 18}),
               Catch::Matchers::WithinAbs(-0.2740999460220337, margin));
  REQUIRE_THAT(a_grad.at({2, 19}),
               Catch::Matchers::WithinAbs(-0.27580004930496216, margin));
  REQUIRE_THAT(a_grad.at({2, 20}),
               Catch::Matchers::WithinAbs(0.12629997730255127, margin));
  REQUIRE_THAT(a_grad.at({2, 21}),
               Catch::Matchers::WithinAbs(-0.6392999887466431, margin));
  REQUIRE_THAT(a_grad.at({2, 22}),
               Catch::Matchers::WithinAbs(-0.40529996156692505, margin));
  REQUIRE_THAT(a_grad.at({2, 23}),
               Catch::Matchers::WithinAbs(-0.4924999177455902, margin));
  REQUIRE_THAT(a_grad.at({2, 24}),
               Catch::Matchers::WithinAbs(0.32029998302459717, margin));
  REQUIRE_THAT(a_grad.at({2, 25}),
               Catch::Matchers::WithinAbs(0.19500000774860382, margin));
  REQUIRE_THAT(a_grad.at({2, 26}),
               Catch::Matchers::WithinAbs(-0.09319998323917389, margin));
  REQUIRE_THAT(a_grad.at({2, 27}),
               Catch::Matchers::WithinAbs(-0.10189999639987946, margin));
  REQUIRE_THAT(a_grad.at({2, 28}),
               Catch::Matchers::WithinAbs(-0.08069997280836105, margin));
  REQUIRE_THAT(a_grad.at({2, 29}),
               Catch::Matchers::WithinAbs(-0.14640000462532043, margin));
  REQUIRE_THAT(a_grad.at({2, 30}),
               Catch::Matchers::WithinAbs(0.6522000432014465, margin));
  REQUIRE_THAT(a_grad.at({2, 31}),
               Catch::Matchers::WithinAbs(-0.6485999822616577, margin));

  const auto &b_grad = b->grad();

  REQUIRE_THAT(b_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 8}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 9}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 10}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 11}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 12}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 13}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 14}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({0, 15}),
               Catch::Matchers::WithinAbs(-0.22554999589920044, margin));
  REQUIRE_THAT(b_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 6}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 7}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 8}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 9}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 10}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 11}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 12}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 13}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 14}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({1, 15}),
               Catch::Matchers::WithinAbs(-0.1685200333595276, margin));
  REQUIRE_THAT(b_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 6}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 7}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 8}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 9}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 10}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 11}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 12}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 13}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 14}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({2, 15}),
               Catch::Matchers::WithinAbs(-0.8611300587654114, margin));
  REQUIRE_THAT(b_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 4}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 5}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 6}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 7}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 8}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 9}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 10}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 11}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 12}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 13}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 14}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({3, 15}),
               Catch::Matchers::WithinAbs(1.6147600412368774, margin));
  REQUIRE_THAT(b_grad.at({4, 0}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 1}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 2}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 3}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 4}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 5}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 6}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 7}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 8}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 9}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 10}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 11}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 12}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 13}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 14}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({4, 15}),
               Catch::Matchers::WithinAbs(-2.9970598220825195, margin));
  REQUIRE_THAT(b_grad.at({5, 0}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 1}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 2}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 3}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 4}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 5}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 6}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 7}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 8}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 9}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 10}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 11}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 12}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 13}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 14}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({5, 15}),
               Catch::Matchers::WithinAbs(-0.06916671991348267, margin));
  REQUIRE_THAT(b_grad.at({6, 0}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 1}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 2}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 3}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 4}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 5}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 6}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 7}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 8}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 9}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 10}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 11}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 12}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 13}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 14}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({6, 15}),
               Catch::Matchers::WithinAbs(-0.09179997444152832, margin));
  REQUIRE_THAT(b_grad.at({7, 0}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 1}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 2}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 3}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 4}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 5}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 6}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 7}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 8}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 9}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 10}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 11}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 12}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 13}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 14}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({7, 15}),
               Catch::Matchers::WithinAbs(1.3593699932098389, margin));
  REQUIRE_THAT(b_grad.at({8, 0}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 1}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 2}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 3}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 4}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 5}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 6}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 7}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 8}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 9}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 10}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 11}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 12}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 13}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 14}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({8, 15}),
               Catch::Matchers::WithinAbs(-0.3313009738922119, margin));
  REQUIRE_THAT(b_grad.at({9, 0}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 1}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 2}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 3}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 4}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 5}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 6}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 7}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 8}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 9}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 10}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 11}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 12}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 13}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 14}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({9, 15}),
               Catch::Matchers::WithinAbs(0.5900100469589233, margin));
  REQUIRE_THAT(b_grad.at({10, 0}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 1}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 2}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 3}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 4}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 5}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 6}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 7}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 8}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 9}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 10}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 11}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 12}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 13}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 14}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({10, 15}),
               Catch::Matchers::WithinAbs(-0.7240409851074219, margin));
  REQUIRE_THAT(b_grad.at({11, 0}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 1}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 2}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 3}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 4}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 5}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 6}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 7}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 8}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 9}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 10}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 11}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 12}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 13}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 14}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({11, 15}),
               Catch::Matchers::WithinAbs(0.31290996074676514, margin));
  REQUIRE_THAT(b_grad.at({12, 0}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 1}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 2}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 3}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 4}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 5}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 6}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 7}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 8}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 9}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 10}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 11}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 12}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 13}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 14}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({12, 15}),
               Catch::Matchers::WithinAbs(-1.9098200798034668, margin));
  REQUIRE_THAT(b_grad.at({13, 0}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 1}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 2}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 3}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 4}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 5}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 6}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 7}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 8}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 9}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 10}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 11}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 12}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 13}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 14}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({13, 15}),
               Catch::Matchers::WithinAbs(0.15302002429962158, margin));
  REQUIRE_THAT(b_grad.at({14, 0}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 1}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 2}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 3}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 4}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 5}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 6}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 7}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 8}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 9}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 10}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 11}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 12}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 13}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 14}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({14, 15}),
               Catch::Matchers::WithinAbs(-0.911439836025238, margin));
  REQUIRE_THAT(b_grad.at({15, 0}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 1}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 2}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 3}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 4}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 5}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 6}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 7}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 8}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 9}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 10}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 11}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 12}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 13}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 14}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({15, 15}),
               Catch::Matchers::WithinAbs(-0.14359015226364136, margin));
  REQUIRE_THAT(b_grad.at({16, 0}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 1}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 2}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 3}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 4}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 5}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 6}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 7}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 8}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 9}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 10}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 11}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 12}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 13}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 14}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({16, 15}),
               Catch::Matchers::WithinAbs(-0.6600320339202881, margin));
  REQUIRE_THAT(b_grad.at({17, 0}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 1}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 2}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 3}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 4}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 5}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 6}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 7}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 8}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 9}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 10}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 11}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 12}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 13}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 14}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({17, 15}),
               Catch::Matchers::WithinAbs(0.12375998497009277, margin));
  REQUIRE_THAT(b_grad.at({18, 0}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 1}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 2}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 3}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 4}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 5}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 6}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 7}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 8}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 9}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 10}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 11}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 12}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 13}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 14}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({18, 15}),
               Catch::Matchers::WithinAbs(0.8463799953460693, margin));
  REQUIRE_THAT(b_grad.at({19, 0}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 1}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 2}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 3}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 4}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 5}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 6}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 7}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 8}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 9}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 10}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 11}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 12}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 13}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 14}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({19, 15}),
               Catch::Matchers::WithinAbs(0.4428499937057495, margin));
  REQUIRE_THAT(b_grad.at({20, 0}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 1}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 2}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 3}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 4}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 5}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 6}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 7}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 8}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 9}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 10}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 11}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 12}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 13}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 14}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({20, 15}),
               Catch::Matchers::WithinAbs(2.1944069862365723, margin));
  REQUIRE_THAT(b_grad.at({21, 0}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 1}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 2}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 3}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 4}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 5}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 6}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 7}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 8}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 9}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 10}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 11}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 12}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 13}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 14}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({21, 15}),
               Catch::Matchers::WithinAbs(-0.07315999269485474, margin));
  REQUIRE_THAT(b_grad.at({22, 0}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 1}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 2}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 3}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 4}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 5}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 6}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 7}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 8}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 9}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 10}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 11}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 12}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 13}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 14}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({22, 15}),
               Catch::Matchers::WithinAbs(-0.8888399600982666, margin));
  REQUIRE_THAT(b_grad.at({23, 0}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 1}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 2}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 3}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 4}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 5}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 6}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 7}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 8}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 9}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 10}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 11}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 12}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 13}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 14}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({23, 15}),
               Catch::Matchers::WithinAbs(-0.12014997005462646, margin));
  REQUIRE_THAT(b_grad.at({24, 0}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 1}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 2}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 3}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 4}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 5}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 6}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 7}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 8}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 9}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 10}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 11}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 12}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 13}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 14}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({24, 15}),
               Catch::Matchers::WithinAbs(-0.21870997548103333, margin));
  REQUIRE_THAT(b_grad.at({25, 0}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 1}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 2}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 3}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 4}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 5}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 6}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 7}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 8}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 9}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 10}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 11}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 12}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 13}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 14}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({25, 15}),
               Catch::Matchers::WithinAbs(-1.0413399934768677, margin));
  REQUIRE_THAT(b_grad.at({26, 0}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 1}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 2}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 3}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 4}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 5}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 6}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 7}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 8}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 9}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 10}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 11}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 12}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 13}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 14}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({26, 15}),
               Catch::Matchers::WithinAbs(-0.21664997935295105, margin));
  REQUIRE_THAT(b_grad.at({27, 0}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 1}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 2}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 3}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 4}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 5}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 6}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 7}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 8}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 9}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 10}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 11}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 12}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 13}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 14}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({27, 15}),
               Catch::Matchers::WithinAbs(-0.30290597677230835, margin));
  REQUIRE_THAT(b_grad.at({28, 0}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 1}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 2}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 3}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 4}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 5}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 6}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 7}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 8}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 9}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 10}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 11}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 12}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 13}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 14}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({28, 15}),
               Catch::Matchers::WithinAbs(-0.7728490233421326, margin));
  REQUIRE_THAT(b_grad.at({29, 0}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 1}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 2}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 3}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 4}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 5}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 6}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 7}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 8}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 9}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 10}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 11}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 12}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 13}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 14}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({29, 15}),
               Catch::Matchers::WithinAbs(-1.0035500526428223, margin));
  REQUIRE_THAT(b_grad.at({30, 0}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 1}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 2}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 3}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 4}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 5}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 6}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 7}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 8}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 9}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 10}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 11}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 12}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 13}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 14}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({30, 15}),
               Catch::Matchers::WithinAbs(-1.0648199319839478, margin));
  REQUIRE_THAT(b_grad.at({31, 0}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 1}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 2}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 3}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 4}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 5}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 6}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 7}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 8}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 9}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 10}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 11}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 12}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 13}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 14}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
  REQUIRE_THAT(b_grad.at({31, 15}),
               Catch::Matchers::WithinAbs(0.7557500600814819, margin));
}
