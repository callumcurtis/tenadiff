#include <catch2/catch_all.hpp>
#include <catch2/catch_approx.hpp>

#include "linear.hpp"
#include "shape.hpp"
#include "tensor.hpp"

TEST_CASE("linear layer forward pass") {
  Linear<float>::Weights weights(Tensor<float>(
      Shape(std::vector<dimension_size_t>{3, 5}),
      std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
  Linear<float>::Biases biases(
      Tensor<float>(Shape(std::vector<dimension_size_t>{1, 5}),
                    std::vector<float>{16, 17, 18, 19, 20}));
  Linear<float> linear(std::move(weights), std::move(biases), 4);
  Tensor<float> input(
      Shape(std::vector<dimension_size_t>{4, 3}),
      std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  Tensor<float> &output = linear(input);
  REQUIRE(output.shape() == Shape(std::vector<dimension_size_t>{4, 5}));
  const float eps = 1e-6;
  REQUIRE(output.at(std::vector<dimension_size_t>{0, 0}) ==
          Catch::Approx(62.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{0, 1}) ==
          Catch::Approx(69.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{0, 2}) ==
          Catch::Approx(76.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{0, 3}) ==
          Catch::Approx(83.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{0, 4}) ==
          Catch::Approx(90.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{1, 0}) ==
          Catch::Approx(116.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{1, 1}) ==
          Catch::Approx(132.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{1, 2}) ==
          Catch::Approx(148.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{1, 3}) ==
          Catch::Approx(164.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{1, 4}) ==
          Catch::Approx(180.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{2, 0}) ==
          Catch::Approx(170.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{2, 1}) ==
          Catch::Approx(195.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{2, 2}) ==
          Catch::Approx(220.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{2, 3}) ==
          Catch::Approx(245.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{2, 4}) ==
          Catch::Approx(270.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{3, 0}) ==
          Catch::Approx(224.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{3, 1}) ==
          Catch::Approx(258.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{3, 2}) ==
          Catch::Approx(292.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{3, 3}) ==
          Catch::Approx(326.0).epsilon(eps));
  REQUIRE(output.at(std::vector<dimension_size_t>{3, 4}) ==
          Catch::Approx(360.0).epsilon(eps));
}

TEST_CASE(
    "linear layer with bias shape that doesn't match weight shape is invalid") {
  Linear<float>::Weights weights(
      Tensor<float>(Shape(std::vector<dimension_size_t>{3, 5})));
  Linear<float>::Biases biases(
      Tensor<float>(Shape(std::vector<dimension_size_t>{1, 4})));
  REQUIRE_THROWS_AS(Linear<float>(std::move(weights), std::move(biases), 4),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 1D weights is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Weights(
                        Tensor<float>(Shape(std::vector<dimension_size_t>{4}))),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 3D weights is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Weights(Tensor<float>(
                        Shape(std::vector<dimension_size_t>{3, 2, 4}))),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 1D biases is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Biases(Tensor<float>(
                        Shape(std::vector<dimension_size_t>{16}))),
                    std::invalid_argument);
}

TEST_CASE("linear layer with 3D biases is invalid") {
  REQUIRE_THROWS_AS(Linear<float>::Biases(Tensor<float>(
                        Shape(std::vector<dimension_size_t>{3, 2, 2}))),
                    std::invalid_argument);
}
