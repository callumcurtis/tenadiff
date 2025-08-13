#include <catch2/catch_all.hpp>
#include <catch2/catch_approx.hpp>

#include "linear.hpp"
#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("linear layer forward pass") {
  Linear<float>::Weights weights(Tensor<float>::create(
      Shape{3, 5},
      std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
  Linear<float>::Biases biases(Tensor<float>::create(
      Shape{1, 5}, std::vector<float>{16, 17, 18, 19, 20}));
  Linear<float> linear(4, weights, biases);
  auto input = Tensor<float>::create(
      Shape{4, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto &output = linear(*input);
  REQUIRE(output.shape() == Shape{4, 5});
  const float eps = 1e-6;
  REQUIRE(output.at({0, 0}) == Catch::Approx(62.0).epsilon(eps));
  REQUIRE(output.at({0, 1}) == Catch::Approx(69.0).epsilon(eps));
  REQUIRE(output.at({0, 2}) == Catch::Approx(76.0).epsilon(eps));
  REQUIRE(output.at({0, 3}) == Catch::Approx(83.0).epsilon(eps));
  REQUIRE(output.at({0, 4}) == Catch::Approx(90.0).epsilon(eps));
  REQUIRE(output.at({1, 0}) == Catch::Approx(116.0).epsilon(eps));
  REQUIRE(output.at({1, 1}) == Catch::Approx(132.0).epsilon(eps));
  REQUIRE(output.at({1, 2}) == Catch::Approx(148.0).epsilon(eps));
  REQUIRE(output.at({1, 3}) == Catch::Approx(164.0).epsilon(eps));
  REQUIRE(output.at({1, 4}) == Catch::Approx(180.0).epsilon(eps));
  REQUIRE(output.at({2, 0}) == Catch::Approx(170.0).epsilon(eps));
  REQUIRE(output.at({2, 1}) == Catch::Approx(195.0).epsilon(eps));
  REQUIRE(output.at({2, 2}) == Catch::Approx(220.0).epsilon(eps));
  REQUIRE(output.at({2, 3}) == Catch::Approx(245.0).epsilon(eps));
  REQUIRE(output.at({2, 4}) == Catch::Approx(270.0).epsilon(eps));
  REQUIRE(output.at({3, 0}) == Catch::Approx(224.0).epsilon(eps));
  REQUIRE(output.at({3, 1}) == Catch::Approx(258.0).epsilon(eps));
  REQUIRE(output.at({3, 2}) == Catch::Approx(292.0).epsilon(eps));
  REQUIRE(output.at({3, 3}) == Catch::Approx(326.0).epsilon(eps));
  REQUIRE(output.at({3, 4}) == Catch::Approx(360.0).epsilon(eps));
}

TEST_CASE("linear layer with null weights is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Weights(nullptr), std::invalid_argument);
}

TEST_CASE("linear layer with null biases is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Biases(nullptr), std::invalid_argument);
}

TEST_CASE(
    "linear layer with bias shape that doesn't match weight shape is invalid") {
  Linear<float>::Weights weights(Tensor<float>::create(Shape{3, 5}));
  Linear<float>::Biases biases(Tensor<float>::create(Shape{1, 4}));
  REQUIRE_THROWS_AS(Linear<float>(4, weights, biases), std::invalid_argument);
}

TEST_CASE("linear layer with 1D weights is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Weights(Tensor<float>::create(Shape{4})),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 3D weights is invalid") {
  REQUIRE_THROWS_AS(
      Linear<float>::Weights(Tensor<float>::create(Shape{3, 2, 4})),
      std::invalid_argument);
}

TEST_CASE("linear layer with 1D biases is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Biases(Tensor<float>::create(Shape{16})),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 3D biases is invalid") {
  REQUIRE_THROWS_AS(
      Linear<float>::Biases(Tensor<float>::create(Shape{3, 2, 2})),
      std::invalid_argument);
}

TEST_CASE(
    "linear forward pass with input having incorrect input size is invalid") {
  const dimension_size_t batch_size = 4;
  const dimension_size_t input_size = 3;
  const dimension_size_t output_size = 5;
  Linear<float>::Weights weights(
      Tensor<float>::create(Shape{input_size, output_size}));
  Linear<float>::Biases biases(Tensor<float>::create(Shape{1, output_size}));
  Linear<float> linear(batch_size, weights, biases);
  auto input = Tensor<float>::create(Shape{batch_size, input_size + 1});
  REQUIRE_THROWS_AS(linear(*input), std::invalid_argument);
}

TEST_CASE(
    "linear forward pass with input having incorrect batch size is invalid") {
  const dimension_size_t batch_size = 4;
  const dimension_size_t input_size = 3;
  const dimension_size_t output_size = 5;
  Linear<float>::Weights weights(
      Tensor<float>::create(Shape{input_size, output_size}));
  Linear<float>::Biases biases(Tensor<float>::create(Shape{1, output_size}));
  Linear<float> linear(batch_size, weights, biases);
  auto input = Tensor<float>::create(Shape{batch_size + 1, input_size});
  REQUIRE_THROWS_AS(linear(*input), std::invalid_argument);
}

TEST_CASE("linear forward pass with input that is not 2D is invalid") {
  const dimension_size_t batch_size = 4;
  const dimension_size_t input_size = 3;
  const dimension_size_t output_size = 5;
  Linear<float>::Weights weights(
      Tensor<float>::create(Shape{input_size, output_size}));
  Linear<float>::Biases biases(Tensor<float>::create(Shape{1, output_size}));
  Linear<float> linear(batch_size, weights, biases);
  auto input = Tensor<float>::create(Shape{batch_size, input_size, 2});
  REQUIRE_THROWS_AS(linear(*input), std::invalid_argument);
}

TEST_CASE("linear layer creation without explicit weights or biases") {
  const dimension_size_t batch_size = 4;
  const dimension_size_t input_size = 3;
  const dimension_size_t output_size = 5;
  Linear<float> linear(batch_size, input_size, output_size);
  auto input = Tensor<float>::create(Shape{batch_size, input_size});
  auto &output = linear(*input);
  REQUIRE(output.shape() == Shape{batch_size, output_size});
}
