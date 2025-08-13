#pragma once

#include <memory>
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

// Stochastic gradient descent with momentum optimizer.
//
// The optimizer maintains shared pointers to the parameter tensors in order to
// associate velocities with them. The parameter tensors must be reused between
// optimization steps by the client to ensure the parameter tensors are
// consistently associated with their velocities.
template <typename T> class SGDWithMomentum : public Optimizer<T> {
public:
  class LearningRate;
  class Momentum;

  // No default constructor.
  SGDWithMomentum() = delete;

  // Constructs an SGDWithMomentum optimizer with the given learning rate and
  // momentum.
  SGDWithMomentum(const LearningRate learning_rate, const Momentum momentum)
      : learning_rate_(learning_rate.learning_rate_),
        momentum_(momentum.momentum_) {}

  // Perform a single optimization step on the parameters of a compute graph.
  auto step(ComputeGraph<Tensor<T>> &graph) -> void override {
    const auto &parameters = graph.parameters();
    if (parameters.empty()) {
      throw std::invalid_argument(
          "The compute graph must have at least one parameter to optimize.");
    }
    for (auto &parameter : parameters) {
      auto tensor = parameter->data();
      if (!velocities_by_tensor_.contains(tensor)) {
        velocities_by_tensor_[tensor] = std::vector<T>(tensor->shape().numel());
      }
      auto &velocities = velocities_by_tensor_[tensor];
      tensor->update([this, &velocities](std::vector<T> &data,
                                         const std::vector<T> &grad) {
        for (dimension_size_t i = 0; i < data.size(); ++i) {
          velocities[i] = momentum_ * velocities[i] + learning_rate_ * grad[i];
          data[i] -= velocities[i];
        }
      });
    }
  }

  class LearningRate {
    friend class SGDWithMomentum;

  public:
    LearningRate() = delete;
    explicit LearningRate(const T learning_rate)
        : learning_rate_(learning_rate) {
      if (learning_rate_ <= 0) {
        throw std::invalid_argument(
            "The learning rate must be positive and non-zero.");
      }
    }

  private:
    T learning_rate_;
  };

  class Momentum {
    friend class SGDWithMomentum;

  public:
    Momentum() = delete;
    explicit Momentum(const T momentum) : momentum_(momentum) {
      if (momentum_ <= 0) {
        throw std::invalid_argument(
            "The momentum must be positive and non-zero.");
      }
    }

  private:
    T momentum_;
  };

private:
  // The learning rate for the optimizer.
  T learning_rate_;

  // The momentum for the optimizer.
  T momentum_;

  // The velocities of each parameter.
  std::unordered_map<std::shared_ptr<Tensor<T>>, std::vector<T>>
      velocities_by_tensor_;
};
