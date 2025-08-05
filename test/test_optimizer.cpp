#include <catch2/catch_all.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <stdexcept>

#include "optimizer.hpp"

TEST_CASE("SGD optimizer") {
  auto a = Tensor<double>::create(Shape{2, 3}, {-4, 0, -3, 5, 12, 6});
  auto b = Tensor<double>::create(Shape{2, 3});
  auto c = Tensor<double>::create(Shape{1});

  SGD<double> optimizer(0.1);

  a->set_requires_grad(true);

  a->pow(2, *b);
  b->sum(*c);

  auto compute_graph = c->compute_graph();

  compute_graph.backward();

  optimizer.step(compute_graph);

  const double margin = 1e-6;

  REQUIRE_THAT(a->at({0, 0}),
               Catch::Matchers::WithinAbs(-3.200000047683716, margin));
  REQUIRE_THAT(a->at({0, 1}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(a->at({0, 2}),
               Catch::Matchers::WithinAbs(-2.4000000953674316, margin));
  REQUIRE_THAT(a->at({1, 0}), Catch::Matchers::WithinAbs(4.0, margin));
  REQUIRE_THAT(a->at({1, 1}),
               Catch::Matchers::WithinAbs(9.600000381469727, margin));
  REQUIRE_THAT(a->at({1, 2}),
               Catch::Matchers::WithinAbs(4.800000190734863, margin));
}

TEST_CASE("SGD with zero parameters") {
  auto a = Tensor<double>::create(Shape{1});
  SGD<double> optimizer(0.1);
  auto compute_graph = a->compute_graph();
  REQUIRE_THROWS_AS(optimizer.step(compute_graph), std::invalid_argument);
}

TEST_CASE("SGD with zero learning rate") {
  auto a = Tensor<double>::create(Shape{2, 3}, {-4, 0, -3, 5, 12, 6});
  REQUIRE_THROWS_AS(SGD<double>(0.0), std::invalid_argument);
}

TEST_CASE("SGD with negative learning rate") {
  auto a = Tensor<double>::create(Shape{2, 3}, {-4, 0, -3, 5, 12, 6});
  REQUIRE_THROWS_AS(SGD<double>(-0.1), std::invalid_argument);
}
