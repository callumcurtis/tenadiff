#pragma once

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "tensor.hpp"

// Base class for all optimizers.
//
// Optimizers are responsible for updating parameters
// after a backward pass.
class Optimizer {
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

  // Perform a single optimization step to update the parameters.
  virtual auto step() -> void = 0;
};

// Stochastic gradient descent optimizer.
template <typename T> class SGD : public Optimizer {
public:
  // No default constructor.
  SGD() = delete;

  // Constructs an SGD optimizer with the given learning rate and parameters.
  SGD(std::vector<Tensor<T> *> parameters, const T learning_rate)
      : parameters_(std::move(parameters)), learning_rate_(learning_rate) {
    if (parameters_.empty()) {
      throw std::invalid_argument(
          "There must be at least one parameter to optimize.");
    }
    if (learning_rate_ <= 0) {
      throw std::invalid_argument(
          "The learning rate must be positive and non-zero.");
    }
  }

  // Constructs an SGD optimizer with the given learning rate and parameters.
  SGD(std::initializer_list<Tensor<T> *> parameters, const T learning_rate)
      : SGD(std::vector<Tensor<T> *>(parameters), learning_rate) {}

  // Perform a single optimization step to update the parameters.
  auto step() -> void override {
    for (auto &parameter : parameters_) {
      parameter->update(
          [this](std::vector<T> &data, const std::vector<T> &grad) {
            for (size_t i = 0; i < data.size(); ++i) {
              data[i] -= learning_rate_ * grad[i];
            }
          });
    }
  }

private:
  // The parameters to optimize in each step.
  std::vector<Tensor<T> *> parameters_;

  // The learning rate for the optimizer.
  const T learning_rate_;
};
