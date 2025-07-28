#include <catch2/catch_all.hpp>
#include <catch2/catch_approx.hpp>

#include "loss.hpp"

TEST_CASE("cross entropy loss") {
  CrossEntropyLoss<float> loss_fn(3, 5);
  Tensor<float> predictions(
      Shape(std::vector<dimension_size_t>{3, 5}),
      std::vector<float>{-0.2824, 0.2781, -1.3886, -0.6797, -1.3488, 0.4157,
                         0.3276, -0.4054, -0.2278, -0.7899, 1.4263, 0.6001,
                         0.4605, 0.3056, -1.0213});
  Tensor<float> targets(
      Shape(std::vector<dimension_size_t>{3, 5}),
      std::vector<float>{0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0});
  const auto &loss = loss_fn(CrossEntropyLoss<float>::Predictions(predictions),
                             CrossEntropyLoss<float>::Targets(targets));
  const float margin = 1e-3;
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{0, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{0, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{0, 2}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{0, 3}),
               Catch::Matchers::WithinAbs(1.807993769645691, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{0, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{1, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{1, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{1, 2}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{1, 3}),
               Catch::Matchers::WithinAbs(1.8005762100219727, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{1, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{2, 0}),
               Catch::Matchers::WithinAbs(0.8024381399154663, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{2, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{2, 2}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{2, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss.at(std::vector<dimension_size_t>{2, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
}

TEST_CASE(
    "cross entropy loss with predictions and targets of different shapes") {
  CrossEntropyLoss<float> loss_fn(3, 5);
  Tensor<float> predictions(Shape(std::vector<dimension_size_t>{3, 5}));
  Tensor<float> targets(Shape(std::vector<dimension_size_t>{3, 4}));
  REQUIRE_THROWS_AS(loss_fn(CrossEntropyLoss<float>::Predictions(predictions),
                            CrossEntropyLoss<float>::Targets(targets)),
                    std::invalid_argument);
}

TEST_CASE("cross entropy loss with predictions and targets that do not match "
          "the shape of the loss function") {
  CrossEntropyLoss<float> loss_fn(3, 5);
  Tensor<float> predictions(Shape(std::vector<dimension_size_t>{3, 4}));
  Tensor<float> targets(Shape(std::vector<dimension_size_t>{3, 4}));
  REQUIRE_THROWS_AS(loss_fn(CrossEntropyLoss<float>::Predictions(predictions),
                            CrossEntropyLoss<float>::Targets(targets)),
                    std::invalid_argument);
}

TEST_CASE("predictions that are not 2D") {
  Tensor<float> predictions(Shape(std::vector<dimension_size_t>{3, 4, 5}));
  REQUIRE_THROWS_AS(CrossEntropyLoss<float>::Predictions(predictions),
                    std::invalid_argument);
}

TEST_CASE("targets that are not 2D") {
  Tensor<float> targets(Shape(std::vector<dimension_size_t>{3, 4, 5}));
  REQUIRE_THROWS_AS(CrossEntropyLoss<float>::Targets(targets),
                    std::invalid_argument);
}
