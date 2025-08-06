#pragma once

#include <stdexcept>
#include <vector>

#include "compute_graph.hpp"
#include "shape.hpp"
#include "tensor.hpp"

// Base class for all optimizers.
//
// Optimizers are responsible for updating parameters
// in a compute graph after a backward pass.
template <typename T> class Optimizer {
public:
  // Default constructor.
  Optimizer() = default;

  // Default destructor.
  virtual ~Optimizer() = default;

  // Rule of 5. No copies or movement.
  Optimizer(const Optimizer &) = delete;
  Optimizer(Optimizer &&) = delete;
  auto operator=(const Optimizer &) -> Optimizer & = delete;
  auto operator=(Optimizer &&) -> Optimizer & = delete;

  // Perform a single optimization step on the parameters of a compute graph.
  virtual auto step(ComputeGraph<Tensor<T>> &graph) -> void = 0;
};

// Stochastic gradient descent optimizer.
template <typename T> class SGD : public Optimizer<T> {
public:
  // No default constructor.
  SGD() = delete;

  // Constructs an SGD optimizer with the given learning rate.
  explicit SGD(const T learning_rate) : learning_rate_(learning_rate) {
    if (learning_rate_ <= 0) {
      throw std::invalid_argument(
          "The learning rate must be positive and non-zero.");
    }
  }

  // Perform a single optimization step on the parameters of a compute graph.
  auto step(ComputeGraph<Tensor<T>> &graph) -> void override {
    const auto &parameters = graph.parameters();
    if (parameters.empty()) {
      throw std::invalid_argument(
          "The compute graph must have at least one parameter to optimize.");
    }
    for (auto &parameter : parameters) {
      parameter->data()->update(
          [this](std::vector<T> &data, const std::vector<T> &grad) {
            for (dimension_size_t i = 0; i < data.size(); ++i) {
              data[i] -= learning_rate_ * grad[i];
            }
          });
    }
  }

private:
  // The learning rate for the optimizer.
  T learning_rate_;
};
