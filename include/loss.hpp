#pragma once

#include <stdexcept>

#include "shape.hpp"
#include "tensor.hpp"

template <typename T> class CrossEntropyLoss {
public:
  class Predictions;
  class Targets;

  // No default constructor.
  CrossEntropyLoss() = delete;

  // Constructs a cross-entropy loss function with the given batch size
  // and number of classes.
  CrossEntropyLoss(dimension_size_t batch_size, dimension_size_t num_classes)
      : softmax_out_(Tensor<T>::create(Shape{batch_size, num_classes})),
        log_out_(Tensor<T>::create(Shape{batch_size, num_classes})),
        mul_out_(Tensor<T>::create(Shape{batch_size, num_classes})),
        neg_out_(Tensor<T>::create(Shape{batch_size, num_classes})) {}

  // Calculate the cross-entropy loss between the predictions and targets and
  // return the result.
  //
  // The predictions are expected to contain the unnormalized logits for each
  // class. The targets are expected to be one-hot encoded.
  //
  // The predictions must be of size (batch_size, num_classes).
  // The targets must be of size (batch_size, num_classes).
  // The output will be of size (batch_size, num_classes).
  // The returned tensor will be modified in-place during each forward pass.
  [[nodiscard]] auto operator()(Predictions predictions, Targets targets)
      -> Tensor<T> & {
    if (predictions.tensor_.get().shape() != targets.tensor_.get().shape()) {
      throw std::invalid_argument("The predictions and targets must have the "
                                  "same shape.");
    }
    if (predictions.tensor_.get().shape() != softmax_out_->shape()) {
      throw std::invalid_argument(
          "The predictions and targets do not match the "
          "shape of the loss function.");
    }
    return predictions.tensor_.get()
        .softmax(1, *softmax_out_)
        .log(*log_out_)
        .mul(targets.tensor_, *mul_out_)
        .neg(*neg_out_);
  }

  // Predictions is a wrapper around a tensor that represents the predictions of
  // a model.
  //
  // The passed tensor must live at least as long as the wrapper.
  // The wrapper is only intended to disambiguate the tensors
  // passed to the cross-entropy loss function.
  class Predictions {
    friend class CrossEntropyLoss;

  public:
    // No default constructor.
    Predictions() = delete;

    // Constructs a predictions object with the given predictions.
    explicit Predictions(Tensor<T> &predictions) : tensor_(predictions) {
      if (tensor_.get().shape().numdim() != 2) {
        throw std::invalid_argument("The predictions must be a 2D tensor.");
      }
    }

  private:
    std::reference_wrapper<Tensor<T>> tensor_;
  };

  // Targets is a wrapper around a tensor that represents the targets of
  // the cross-entropy loss function.
  //
  // The passed tensor must live at least as long as the wrapper.
  // The wrapper is only intended to disambiguate the tensors
  // passed to the cross-entropy loss function.
  class Targets {
    friend class CrossEntropyLoss;

  public:
    // No default constructor.
    Targets() = delete;

    // Constructs a targets object with the given targets.
    explicit Targets(Tensor<T> &targets) : tensor_(targets) {
      if (tensor_.get().shape().numdim() != 2) {
        throw std::invalid_argument("The targets must be a 2D tensor.");
      }
    }

  private:
    std::reference_wrapper<Tensor<T>> tensor_;
  };

private:
  // Tensors to store the outputs of the tensor operations.
  std::shared_ptr<Tensor<T>> softmax_out_;
  std::shared_ptr<Tensor<T>> log_out_;
  std::shared_ptr<Tensor<T>> mul_out_;
  std::shared_ptr<Tensor<T>> neg_out_;
};

template <typename T> class MeanSquaredErrorLoss {
public:
  class Predictions;
  class Targets;

  // No default constructor.
  MeanSquaredErrorLoss() = delete;

  // Constructs a mean squared error loss function with the given batch size.
  explicit MeanSquaredErrorLoss(dimension_size_t batch_size)
      : sub_out_(Tensor<T>::create(Shape{batch_size})),
        pow_out_(Tensor<T>::create(Shape{batch_size})),
        mean_out_(Tensor<T>::create(Shape{1})) {}

  // Calculate the mean squared error between the predictions and targets and
  // return the result.
  //
  // The predictions must be of size (batch_size).
  // The targets must be of size (batch_size).
  // The output will be of size (1).
  // The returned tensor will be modified in-place during each forward pass.
  [[nodiscard]] auto operator()(Predictions predictions, Targets targets)
      -> Tensor<T> & {
    if (predictions.tensor_.get().shape() != targets.tensor_.get().shape()) {
      throw std::invalid_argument("The predictions and targets must have the "
                                  "same shape.");
    }
    if (predictions.tensor_.get().shape() != sub_out_->shape()) {
      throw std::invalid_argument(
          "The predictions and targets do not match the "
          "shape of the loss function.");
    }
    return predictions.tensor_.get()
        .sub(targets.tensor_.get(), *sub_out_)
        .pow(2, *pow_out_)
        .mean(*mean_out_);
  }

  // Predictions is a wrapper around a tensor that represents the predictions of
  // a model.
  //
  // The passed tensor must live at least as long as the wrapper.
  // The wrapper is only intended to disambiguate the tensors
  // passed to the mean squared error loss function.
  class Predictions {
    friend class MeanSquaredErrorLoss;

  public:
    // No default constructor.
    Predictions() = delete;

    // Constructs a predictions object with the given predictions.
    explicit Predictions(Tensor<T> &predictions) : tensor_(predictions) {
      if (tensor_.get().shape().numdim() != 1) {
        throw std::invalid_argument("The predictions must be a 1D tensor.");
      }
    }

  private:
    std::reference_wrapper<Tensor<T>> tensor_;
  };

  // Targets is a wrapper around a tensor that represents the targets of
  // the mean squared error loss function.
  //
  // The passed tensor must live at least as long as the wrapper.
  // The wrapper is only intended to disambiguate the tensors
  // passed to the mean squared error loss function.
  class Targets {
    friend class MeanSquaredErrorLoss;

  public:
    // No default constructor.
    Targets() = delete;

    // Constructs a targets object with the given targets.
    explicit Targets(Tensor<T> &targets) : tensor_(targets) {
      if (tensor_.get().shape().numdim() != 1) {
        throw std::invalid_argument("The targets must be a 1D tensor.");
      }
    }

  private:
    std::reference_wrapper<Tensor<T>> tensor_;
  };

private:
  std::shared_ptr<Tensor<T>> sub_out_;
  std::shared_ptr<Tensor<T>> pow_out_;
  std::shared_ptr<Tensor<T>> mean_out_;
};
