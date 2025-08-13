#pragma once

#include <stdexcept>

#include "shape.hpp"
#include "tensor.hpp"

template <typename T> class Linear {
public:
  class Weights;
  class Biases;

  // No default constructor.
  Linear() = delete;

  // Constructs a linear layer with the given batch size, weights, and biases.
  //
  // The weights and biases must have compatible dimensions.
  // The weights must be of size (input_size, output_size).
  // The biases must be of size (1, output_size).
  // The batch size is the number of examples in the input tensor
  // during the forward pass.
  //
  // TODO: allow the batch size to be specified during the forward pass.
  // This will require allocating new tensors for each forward pass.
  // Therefore, only allow the batch size to be specified during the forward
  // pass after a tensor caching layer is implemented.
  Linear(dimension_size_t batch_size, Linear::Weights weights,
         Linear::Biases biases)
      : weights_(std::move(weights.tensor_)),
        biases_(std::move(biases.tensor_)),
        biases_broadcasted(
            Tensor<T>::create(Shape{batch_size, biases_->shape().numel()})),
        matmul_out_(Tensor<T>::create(Shape{batch_size, weights_->shape()[1]})),
        add_out_(Tensor<T>::create(Shape{batch_size, weights_->shape()[1]})) {
    if (weights_->shape()[1] != biases_->shape()[1]) {
      throw std::invalid_argument("The number of columns in the weights "
                                  "must match the number of elements in "
                                  "the biases.");
    }
    weights_->set_requires_grad(true);
    biases_->set_requires_grad(true);
  }

  // Constructs a linear layer with the given batch size, input size, and output
  // size.
  //
  // The weights will be of size (input_size, output_size).
  // The biases will be of size (1, output_size).
  // The batch size is the number of examples in the input tensor
  // during the forward pass.
  //
  // The weights are initialized using Kaiming uniform initialization.
  // The biases are initialized using a uniform distribution between
  // -sqrt(1.0 / input_size) and sqrt(1.0 / input_size).
  //
  // TODO: allow the batch size to be specified during the forward pass.
  // This will require allocating new tensors for each forward pass.
  // Therefore, only allow the batch size to be specified during the forward
  // pass after a tensor caching layer is implemented.
  Linear(dimension_size_t batch_size, dimension_size_t input_size,
         dimension_size_t output_size)
      : Linear(batch_size,
               Weights(Tensor<T>::Init::kaiming_uniform(
                   Shape{input_size, output_size})),
               Biases(Tensor<T>::Init::uniform(
                   Shape{1, output_size},
                   -std::sqrt(1.0 / static_cast<T>(input_size)),
                   std::sqrt(1.0 / static_cast<T>(input_size))))) {}

  // Forward pass.
  //
  // The input must be of shape (batch_size, input_size).
  // The output will be of shape (batch_size, output_size).
  // The returned tensor will be modified in-place during each forward pass.
  [[nodiscard]] auto operator()(Tensor<T> &input) -> Tensor<T> & {
    if (input.shape().numdim() != 2) {
      throw std::invalid_argument("The input must be a 2D tensor.");
    }
    if (input.shape()[1] != weights_->shape()[0]) {
      throw std::invalid_argument("The second dimension of the input must "
                                  "match the first dimension of the weights.");
    }
    if (input.shape()[0] != biases_broadcasted->shape()[0]) {
      throw std::invalid_argument(
          "The first dimension of the input must match the batch size.");
    }
    return input.matmul(*weights_, *matmul_out_)
        .add(biases_->broadcast(*biases_broadcasted), *add_out_);
  }

  // Returns the weights of the linear layer.
  [[nodiscard]] auto weights() const -> const Tensor<T> & { return *weights_; }

  // Returns the biases of the linear layer.
  [[nodiscard]] auto biases() const -> const Tensor<T> & { return *biases_; }

  // Weights is a wrapper around a tensor that represents the weights of a
  // linear layer. Used to disambiguate the tensors passed to the linear layer.
  class Weights {
    friend class Linear;

  public:
    // No default constructor.
    Weights() = delete;

    // Constructs a weights object with the given weights.
    explicit Weights(std::shared_ptr<Tensor<T>> weights)
        : tensor_(std::move(weights)) {
      if (!tensor_) {
        throw std::invalid_argument("The weights must not be null.");
      }
      if (tensor_->shape().numdim() != 2) {
        throw std::invalid_argument("The weights must be a 2D tensor.");
      }
    }

  private:
    std::shared_ptr<Tensor<T>> tensor_;
  };

  // Biases is a wrapper around a tensor that represents the biases of a linear
  // layer. Used to disambiguate the tensors passed to the linear layer.
  class Biases {
    friend class Linear;

  public:
    // No default constructor.
    Biases() = delete;

    // Constructs a biases object with the given biases.
    explicit Biases(std::shared_ptr<Tensor<T>> biases)
        : tensor_(std::move(biases)) {
      if (!tensor_) {
        throw std::invalid_argument("The biases must not be null.");
      }
      if (tensor_->shape().numdim() != 2 || tensor_->shape()[0] != 1) {
        throw std::invalid_argument(
            "The biases must be a 2D tensor with a single row.");
      }
    }

  private:
    std::shared_ptr<Tensor<T>> tensor_;
  };

private:
  // Weights have shape (input_size, output_size).
  std::shared_ptr<Tensor<T>> weights_;
  // Biases have shape (batch_size, output_size).
  std::shared_ptr<Tensor<T>> biases_;
  // Tensors to store the outputs of the tensor operations.
  std::shared_ptr<Tensor<T>> biases_broadcasted;
  std::shared_ptr<Tensor<T>> matmul_out_;
  std::shared_ptr<Tensor<T>> add_out_;
};
