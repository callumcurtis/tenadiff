#pragma once

#include <cassert>
#include <cmath>
#include <concepts>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compute_graph.hpp"
#include "shape.hpp"

// Tensor describes a multi-dimensional array of elements of type T.
//
// Elements are stored in row-major order in a contiguous memory block.
// Once the tensor is constructed, its shape is immutable.
// During creation, data is provided as a flat array in row-major order.
// After creation, elements are accessed using a multi-dimensional index.
// A tensor must have at least one element.
//
// All public instance methods register the tensor with the compute graph.
// For this reason, all public instance methods are non-const, as the tensor
// must be registered as non-const for the backward pass.
template <typename T> class Tensor {
  // Private type to only allow construction of Tensor through create.
  // https://en.cppreference.com/w/cpp/memory/enable_shared_from_this.html
  //
  // Constructors with this type do not initialize the data node member.
  struct WithoutNode {
    explicit WithoutNode() = default;
  };

public:
  class Init;

  // No default constructor.
  Tensor() = delete;

  // Constructs a tensor with the given shape and data.
  //
  // Does not initialize the data node. The public `create` methods
  // must be used to initialize the data node. Internal methods
  // may invoke this constructor to construct gradient tensors
  // which do not have their own data nodes.
  Tensor(WithoutNode /*unused*/, Shape shape, std::vector<T> data)
      : shape_(std::move(shape)), data_(std::move(data)),
        strides_(shape_.numdim()) {
    if (shape_.numel() == 0) {
      throw std::invalid_argument("The tensor is empty.");
    }
    if (data_.size() != shape_.numel()) {
      throw std::invalid_argument("The size of the data does not match the "
                                  "shape of the tensor.");
    }

    // Compute the strides for the tensor.
    dimension_size_t dimension_product = 1;
    for (dimension_count_t i = shape_.numdim(); i-- > 0;) {
      strides_[i] = dimension_product;
      dimension_product *= shape_[i];
    }
  }

  // Constructs a tensor with the given shape.
  //
  // The data is initialized to zero.
  //
  // Does not initialize the data node. The public `create` methods
  // must be used to initialize the data node. Internal methods
  // may invoke this constructor to construct gradient tensors
  // which do not have their own data nodes.
  Tensor(WithoutNode /*unused*/, Shape shape)
      : Tensor(WithoutNode(), std::move(shape), std::vector<T>(shape.numel())) {
  }

  // Create a new tensor with the given shape and data.
  static auto create(Shape shape, std::vector<T> data)
      -> std::shared_ptr<Tensor> {
    auto tensor = std::make_shared<Tensor>(WithoutNode(), std::move(shape),
                                           std::move(data));
    tensor->node_ = ComputeGraphData<Tensor>::create(
        tensor, [tensor]() { tensor->zero_grad(); });
    return tensor;
  }

  // Create a new tensor with the given shape.
  //
  // The data is initialized to zero.
  static auto create(Shape shape) -> std::shared_ptr<Tensor> {
    return create(std::move(shape), std::vector<T>(shape.numel()));
  }

  // Returns the shape of the tensor.
  [[nodiscard]] auto shape() const -> const Shape & { return shape_; }

  // Return a reference to the element at the given index in
  // multi-dimensional space.
  //
  // The index is a span of indices, one for each dimension of the tensor.
  // The number of dimensions in the index must match the number of dimensions
  // in the shape. In other words, the index must be fully specified.
  auto at(const std::span<const dimension_size_t> index) const -> const T & {
    // Check that the dimensionality of the index matches the dimensionality of
    // the shape.
    if (index.size() != shape_.numdim()) {
      throw std::invalid_argument("The dimensionality of the index does not "
                                  "match the dimensionality of the shape.");
    }
    // Check that the tensor is not empty; this invariant should be maintained
    // by the constructor.
    assert(shape_.numel() > 0);
    // Derive the flattened index from the multi-dimensional index.
    // Multiply each index by the corresponding stride and sum the results.
    dimension_size_t flat_index = 0;
    for (dimension_count_t i = 0; i < shape_.numdim(); ++i) {
      flat_index += index[i] * strides_[i];
    }
    return data_.at(flat_index);
  }

  // Return a reference to the element at the given index in multi-dimensional
  // space.
  //
  // The index is a list of indices, one for each dimension of the tensor.
  // The number of dimensions in the index must match the number of dimensions
  // in the shape. In other words, the index must be fully specified.
  auto at(std::initializer_list<dimension_size_t> index) const -> const T & {
    return at(std::span<const dimension_size_t>(index.begin(), index.size()));
  }

  // Broadcasts the current tensor into the output tensor.
  //
  // The current tensor's shape and the output tensor's shape must be compatible
  // for broadcasting. The two shapes are compatible if the current shape has
  // the same number of dimensions as the output shape, and each dimension in
  // the current shape is either equal to the corresponding dimension in the
  // output shape, or is 1.
  //
  // For example, a tensor with shape [2, 1, 3] can be broadcast to a tensor
  // with shape [2, 2, 3] by replicating the elements of the tensor along the
  // second dimension.
  //
  // This definition of broadcasting aligns with NumPy's broadcasting rules:
  // https://github.com/numpy/numpy/blob/08916dc1f34de32ccce6b1018613de98c3cc68ff/doc/source/user/basics.broadcasting.rst?plain=1#L68
  //
  // PyTorch achieves broadcasting using views that provide a reshaped
  // representation of the underlying storage. We opt for a simpler approach
  // and materialize into the output tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto broadcast(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // d_this += d_out, accumulating over broadcasted dimensions

               auto &this_gradient = this->ensured_gradient();

               std::vector<dimension_size_t> out_idx(out.shape_.numdim(), 0);
               dimension_size_t flat_this_idx = 0;

               // TODO: iterate over the current tensor for better cache
               // locality.
               for (dimension_size_t flat_out_idx = 0;
                    flat_out_idx < out.shape_.numel(); ++flat_out_idx) {

                 this_gradient.data_[flat_this_idx] +=
                     out.gradient_->data_[flat_out_idx];

                 for (dimension_count_t dim_idx = out.shape_.numdim();
                      dim_idx-- > 0;) {
                   if (shape_[dim_idx] != 1) {
                     flat_this_idx += strides_[dim_idx];
                   }
                   ++out_idx[dim_idx];
                   if (out_idx[dim_idx] < out.shape_[dim_idx]) {
                     break;
                   }
                   if (shape_[dim_idx] != 1) {
                     flat_this_idx -= out_idx[dim_idx] * strides_[dim_idx];
                   }
                   out_idx[dim_idx] = 0;
                 }
               }
             }},
        },
        {out.node_});
    return broadcast_(out);
  }

  // Transpose returns a new tensor by transposing the source tensor.
  //
  // The source tensor must be 2-dimensional.
  //
  // PyTorch achieves transpose using views that provide a re-strided
  // representation of the underlying storage. We opt for a simpler approach
  // and materialize a new tensor.
  //
  // This method is static to indicate that the compute graph is not affected
  // by the transpose operation. This method is intended to be called once to
  // create an input tensor with the correct shape before training, and is not
  // intended to be called during each forward pass.
  [[nodiscard]] static auto transpose(const Tensor &source)
      -> std::shared_ptr<Tensor> {
    // TODO: move to an instance method that is included in the compute graph.
    return std::make_shared<Tensor>(transpose_(source));
  }

  // Matrix multiply the tensor with another tensor and store the result in an
  // output tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto matmul(Tensor &other, Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &other, &out]() {
               // d_this += d_out @ other.T
               Tensor transposed_other(transpose_(other));
               Tensor this_gradient_delta(WithoutNode(), this->shape_);
               out.gradient_->matmul_(transposed_other, this_gradient_delta);
               this->ensured_gradient().add_(this_gradient_delta);
             }},
            {other.node_,
             [this, &other, &out]() {
               // d_other += this.T @ d_out
               Tensor transposed_this(transpose_(*this));
               Tensor other_gradient_delta(WithoutNode(), other.shape_);
               transposed_this.matmul_(*out.gradient_, other_gradient_delta);
               other.ensured_gradient().add_(other_gradient_delta);
             }},
        },
        {out.node_});
    return matmul_(other, out);
  }

  // Add the tensor with another tensor and store the result in an output
  // tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto add(Tensor &other, Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             // d_this += d_out
             [this, &out]() { this->ensured_gradient().add_(*out.gradient_); }},
            {other.node_,
             [&other, &out]() {
               // d_other += d_out
               other.ensured_gradient().add_(*out.gradient_);
             }},
        },
        {out.node_});
    return add_(other, out);
  }

  // Subtract another tensor from the current tensor and store the result in an
  // output tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto sub(Tensor &other, Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             // d_this += d_out
             [this, &out]() { this->ensured_gradient().add_(*out.gradient_); }},
            {other.node_,
             [&other, &out]() {
               // d_other -= d_out
               other.ensured_gradient().sub_(*out.gradient_);
             }},
        },
        {out.node_});
    return sub_(other, out);
  }

  // Apply the ReLU function element-wise to the tensor and store the result
  // in an output tensor.
  //
  // The output tensor must have the same shape as the current tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto relu(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // d_this += d_out where this > 0
               // TODO: implement tensor masking and use here for reuse and
               // clarity
               auto &this_gradient = this->ensured_gradient();
               for (dimension_size_t i = 0; i < this_gradient.shape_.numel();
                    ++i) {
                 if (data_[i] > 0) {
                   this_gradient.data_[i] += out.gradient_->data_[i];
                 }
               }
             }},
        },
        {out.node_});
    return relu_(out);
  }

  // Apply the softmax function over the given dimension of the tensor and
  // store the result in an output tensor.
  //
  // Every slice along the given dimension will sum to 1 in the output tensor.
  // If the first dimension of a 2-dimensional tensor is specified (dim=0):
  //   sum(out[:,i]) == 1 for i in 0..shape_[1]
  // If the second dimension of a 2-dimensional tensor is specified (dim=1):
  //   sum(out[i,:]) == 1 for i in 0..shape_[0]
  //
  // The output tensor must have the same shape as the current tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto softmax(const dimension_count_t dim, Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out, dim]() {
               // The backward pass for the softmax function is a bit tricky.
               //
               // Assume that the first dimension of a 2-dimensional tensor
               // is specified in the original softmax call (dim=0).
               // Then the gradient update is defined as:
               //   d_this[:,i] += d_out[:,i] @ jacobian for i in 0..shape_[1]
               // Where the jacobian for softmax is defined as:
               //   jacobian[k,l] = {
               //     out[i,k] * (1 - out[i,l]) if k == l
               //     -out[i,k] * out[i,l] otherwise
               //   }
               // We can accumulate directly to avoid materializing the
               // jacobian:
               //   d_this[i,l] += d_out[i,k] * jacobian[k,l]
               //
               // The same approach applies when the second dimension is
               // specified (dim=1).
               //
               // See Eli Bendersky's blog post for a great explanation:
               // https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/

               // TODO: allow tensors with greater than 2 dimensions.
               // This limitation is required here and by the softmax_ method.

               const dimension_count_t fixed_dim = 1 - dim;
               const dimension_count_t varying_dim = dim;
               auto to_flat_idx = [this, fixed_dim, varying_dim](
                                      dimension_size_t flat_fixed_idx,
                                      dimension_size_t flat_varying_idx) {
                 return (flat_fixed_idx * strides_[fixed_dim]) +
                        (flat_varying_idx * strides_[varying_dim]);
               };

               auto &this_gradient = this->ensured_gradient();

               for (dimension_size_t flat_fixed_idx = 0;
                    flat_fixed_idx < shape_[fixed_dim]; ++flat_fixed_idx) {
                 for (dimension_size_t outer_flat_varying_idx = 0;
                      outer_flat_varying_idx < shape_[varying_dim];
                      ++outer_flat_varying_idx) {
                   for (dimension_size_t inner_flat_varying_idx = 0;
                        inner_flat_varying_idx < shape_[varying_dim];
                        ++inner_flat_varying_idx) {
                     if (outer_flat_varying_idx == inner_flat_varying_idx) {
                       this_gradient.data_[to_flat_idx(
                           flat_fixed_idx, inner_flat_varying_idx)] +=
                           out.gradient_->data_[to_flat_idx(
                               flat_fixed_idx, outer_flat_varying_idx)] *
                           out.data_[to_flat_idx(flat_fixed_idx,
                                                 outer_flat_varying_idx)] *
                           (1 - out.data_[to_flat_idx(flat_fixed_idx,
                                                      inner_flat_varying_idx)]);
                     } else {
                       this_gradient.data_[to_flat_idx(
                           flat_fixed_idx, inner_flat_varying_idx)] +=
                           out.gradient_->data_[to_flat_idx(
                               flat_fixed_idx, outer_flat_varying_idx)] *
                           -out.data_[to_flat_idx(flat_fixed_idx,
                                                  outer_flat_varying_idx)] *
                           out.data_[to_flat_idx(flat_fixed_idx,
                                                 inner_flat_varying_idx)];
                     }
                   }
                 }
               }
             }},
        },
        {out.node_});
    return softmax_(dim, out);
  }

  // Take the element-wise power of the tensor and store the result in an output
  // tensor.
  //
  // The power must be a scalar. The power is considered constant and is not
  // considered during the backward pass. It is a logical error to call this
  // method with a power of 0 or 1, as there are clearer and more efficient
  // ways to compute such a result.
  //
  // The output tensor must have the same shape as the current tensor.
  //
  // Returns the output tensor to enable method chaining.
  //
  // In case of division by zero due to the power being negative and the
  // the tensor element being zero, the behavior of the templated type is used.
  auto pow(const T power, Tensor &out) -> Tensor & {
    // TODO: support tensors as powers
    // TODO: support propagating the backward pass through the power
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out, power]() {
               // d_this += d_out * power * this^(power - 1)
               Tensor this_gradient_delta(WithoutNode(), this->shape_);
               if (power == 2) {
                 // If the original power is 2, the power would become 1 after
                 // the derivative. Avoid the no-op by skipping the pow_
                 // operation.
                 this->mul_(power, this_gradient_delta).mul_(*out.gradient_);
               } else {
                 this->pow_(power - 1, this_gradient_delta)
                     .mul_(power)
                     .mul_(*out.gradient_);
               }
               this->ensured_gradient().add_(this_gradient_delta);
             }},
        },
        {out.node_});
    return pow_(power, out);
  }

  // Apply the log function element-wise to the tensor and store the result in
  // an output tensor.
  //
  // The output tensor must have the same shape as the current tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto log(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // d_this += d_out / this
               Tensor this_gradient_delta(WithoutNode(), this->shape_);
               out.gradient_->div_(*this, this_gradient_delta);
               this->ensured_gradient().add_(this_gradient_delta);
             }},
        },
        {out.node_});
    return log_(out);
  }

  // Element-wise multiply the tensor with another tensor and store the result
  // in an output tensor.
  //
  // The operand and output tensors must have the same shape.
  //
  // Returns the output tensor to enable method chaining.
  auto mul(Tensor &other, Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &other, &out]() {
               // d_this += d_out * other
               Tensor this_gradient_delta(WithoutNode(), this->shape_);
               out.gradient_->mul_(other, this_gradient_delta);
               this->ensured_gradient().add_(this_gradient_delta);
             }},
            {other.node_,
             [this, &other, &out]() {
               // d_other += this * d_out
               Tensor other_gradient_delta(WithoutNode(), other.shape_);
               this->mul_(*out.gradient_, other_gradient_delta);
               other.ensured_gradient().add_(other_gradient_delta);
             }},
        },
        {out.node_});
    return mul_(other, out);
  }

  // Negate the tensor and store the result in an output tensor.
  //
  // The output tensor must have the same shape as the current tensor.
  //
  // Returns the output tensor to enable method chaining.
  auto neg(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // d_this += -d_out
               this->ensured_gradient().sub_(*out.gradient_);
             }},
        },
        {out.node_});
    return neg_(out);
  }

  // Sum the tensor and store the result in an output tensor.
  //
  // The output tensor must be a 1-dimensional tensor of size 1.
  //
  // Returns the output tensor to enable method chaining.
  auto sum(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // TODO: expand add_ to support zero-copy broadcasting.
               // d_this += d_out (broadcasted)
               auto &this_gradient = this->ensured_gradient();
               for (dimension_size_t i = 0; i < this_gradient.shape_.numel();
                    ++i) {
                 this_gradient.data_[i] += out.gradient_->data_[0];
               }
             }},
        },
        {out.node_});
    return sum_(out);
  }

  // Calculate the mean of the tensor and store the result in an output tensor.
  //
  // The output tensor must be a 1-dimensional tensor of size 1.
  //
  // Returns the output tensor to enable method chaining.
  auto mean(Tensor &out) -> Tensor & {
    ComputeGraphOperation<Tensor>::create(
        {
            {this->node_,
             [this, &out]() {
               // TODO: expand add_ to support zero-copy broadcasting.
               // d_this += d_out / n
               const auto scale = 1.0 / shape_.numel();
               auto &this_gradient = this->ensured_gradient();
               for (dimension_size_t i = 0; i < this_gradient.shape_.numel();
                    ++i) {
                 this_gradient.data_[i] += out.gradient_->data_[0] * scale;
               }
             }},
        },
        {out.node_});
    return mean_(out);
  }

  // Set whether the tensor requires a gradient.
  //
  // If the tensor is not a leaf in the compute graph, a logic error is thrown.
  auto set_requires_grad(bool requires_grad) -> void {
    node_->set_requires_backward(requires_grad);
  }

  // Check whether the tensor requires a gradient.
  //
  // If the tensor is not a leaf in the compute graph, a logic error is thrown.
  [[nodiscard]] auto requires_grad() const -> bool {
    return node_->requires_backward();
  }

  // Return the gradient of the tensor from the last backward pass.
  //
  // Only leaf tensors requiring a gradient will have their gradients
  // persisted. If the tensor is not a leaf, a logic error is thrown.
  // If the tensor does not require a gradient, a logic error is thrown.
  // If the tensor does not have a gradient from a backward pass, a logic error
  // is thrown.
  [[nodiscard]] auto grad() const -> const Tensor & {
    if (!node_->is_leaf()) {
      throw std::logic_error(
          "Only leaf tensors have their gradients persisted.");
    }
    if (!requires_grad()) {
      throw std::logic_error("The tensor does not require a gradient.");
    }
    if (!gradient_) {
      throw std::logic_error("The tensor does not have a gradient.");
    }
    return *gradient_;
  }

  // Zero the gradient of the tensor from the last backward pass.
  //
  // If the tensor is eligible to have its gradient persisted,
  // the gradient is zeroed. Otherwise, the gradient is reset to empty.
  // If the tensor does not have a gradient from a backward pass,
  // a logic error is thrown.
  auto zero_grad() -> void {
    if (!gradient_) {
      throw std::logic_error("The tensor does not have a gradient.");
    }
    if (node_->is_leaf() && requires_grad()) {
      gradient_->zero_();
    } else {
      gradient_.reset(nullptr);
    }
  }

  // Return the compute graph rooted at the tensor.
  //
  // The tensor must be a 1-dimensional tensor of size 1 for compatibility with
  // the backward pass.
  [[nodiscard]] auto compute_graph() -> ComputeGraph<Tensor> {
    if (shape_ != Shape{1}) {
      throw std::invalid_argument(
          "The tensor must be a 1-dimensional tensor of size 1.");
    }
    return ComputeGraph(node_, [this]() {
      this->gradient_ =
          std::make_unique<Tensor>(WithoutNode(), shape_, std::vector<T>{1});
    });
  }

  // Update the tensor in-place using the gradient.
  //
  // The update operation is called with:
  // - the data of the tensor
  // - the gradient of the tensor
  //
  // The update operation should accept a reference to the data and assign to
  // it the result of the update.
  //
  // The tensor must have a gradient from a backward pass.
  template <typename UpdateOp> auto update(UpdateOp update_op) -> void {
    update_op(data_, grad().data_);
  }

private:
  // The shape of the tensor.
  Shape shape_;

  // The data of the tensor, stored in row-major order.
  std::vector<T> data_;

  // The strides of the tensor.
  //
  // The stride for a given dimension is the number of elements to skip in
  // memory to reach the next element in that dimension, assuming row-major
  // order. The stride can be calculated by taking the product of the sizes
  // of all dimensions from the given dimension to the last dimension.
  // The last dimension has a stride of 1, as it is contiguous in memory.
  std::vector<dimension_size_t> strides_;

  // The data node representing the tensor in the compute graph.
  //
  // Each tensor, except for gradient tensors, have an associated data node.
  // The data node is used to represent the tensor in the compute graph,
  // and is necessary for the backward pass. Since gradient tensors do not
  // themselves require a gradient, they do not require a data node.
  //
  // The lifetime of the data node matches the lifetime of the tensor.
  // The data node is attached to other nodes during the forward pass.
  // After the backward pass and before the next forward pass, the data node
  // should be detached from the compute graph by resetting the compute graph.
  std::shared_ptr<ComputeGraphData<Tensor>> node_;

  // The gradient of the tensor.
  //
  // During the backward pass, gradients are moved through inner nodes
  // toward the leaves. The gradient is only persisted for leaf tensors
  // requiring a gradient.
  //
  // We can use a unique pointer here because the gradient does not
  // have a data node, is not included in the compute graph, and is
  // therefore not required to be shared.
  std::unique_ptr<Tensor> gradient_;

  // Apply the provided unary operation to the current tensor and store the
  // result in an output tensor.
  //
  // The unary operation is called with:
  // - the output element from the output tensor
  // - the operand element from the current tensor
  //
  // The unary operation should accept a reference to the output element and
  // assign to it the result of the operation.
  template <typename UnaryOp>
  auto unary_elementwise_(UnaryOp unary_op, Tensor &out) const -> Tensor & {
    if (shape_ != out.shape_) {
      throw std::invalid_argument(
          "The output tensor must have the same shape as the current tensor.");
    }
    for (dimension_size_t i = 0; i < shape_.numel(); ++i) {
      unary_op(out.data_[i], data_[i]);
    }
    return out;
  }

  // Apply the provided binary operation to the current tensor and another
  // tensor and store the result in an output tensor.
  //
  // The binary operation is called with:
  // - the output element from the output tensor
  // - an operand element from the current tensor
  // - an operand element from the other tensor
  //
  // The binary operation should accept a reference to the output element and
  // assign to it the result of the operation.
  template <typename BinaryOp>
  auto binary_elementwise_(BinaryOp binary_op, const Tensor &other,
                           Tensor &out) const -> Tensor & {
    if (shape_ != other.shape_) {
      throw std::invalid_argument(
          "The operand tensors must have the same shape.");
    }
    if (out.shape_ != shape_) {
      throw std::invalid_argument(
          "The output tensor must have the same shape as the operand tensors.");
    }
    for (dimension_size_t i = 0; i < shape_.numel(); ++i) {
      binary_op(out.data_[i], data_[i], other.data_[i]);
    }
    return out;
  }

  auto matmul_(const Tensor &other, Tensor &out) const -> Tensor & {
    // The output tensor must not be either of the input tensors.
    if (&other == &out || &out == this) {
      throw std::invalid_argument("The output tensor must not be either of the "
                                  "input tensors.");
    }
    // Both tensors must be 2-dimensional.
    // TODO: allow tensors with greater than 2 dimensions.
    if (shape_.numdim() != 2 || other.shape().numdim() != 2) {
      throw std::invalid_argument("The tensors must be 2-dimensional.");
    }
    // The two tensors must have compatible dimensions for matrix
    // multiplication.
    if (shape_[1] != other.shape_[0]) {
      throw std::invalid_argument("The tensors must have compatible dimensions "
                                  "for matrix multiplication.");
    }
    // The output tensor must have the same shape as the matrix product of the
    // two input tensors.
    if (out.shape_[0] != shape_[0] || out.shape_[1] != other.shape_[1]) {
      throw std::invalid_argument(
          "The output tensor must have the same shape as the matrix product of "
          "the two input tensors.");
    }

    // TODO: implement more efficient matrix multiplications on the CPU using
    // cache-aware chunking.
    // TODO: implement matrix multiplications on the GPU using CUDA.
    // TODO: allow swapping between matrix multiplication algorithms at runtime.

    // Use naive matrix multiplication on the CPU. The algorithm is:
    // out_{ij} = sum_{k=0}^{shape_[1]} this_{ik} * other_{kj}
    // For all i in [0, shape_[0]) and j in [0, other.shape_[1]).
    for (dimension_size_t i = 0; i < shape_[0]; ++i) {
      for (dimension_size_t j = 0; j < other.shape_[1]; ++j) {
        const dimension_size_t out_index = (i * other.shape_[1]) + j;
        out.data_[out_index] = 0;
        for (dimension_size_t k = 0; k < shape_[1]; ++k) {
          out.data_[out_index] += data_[(i * shape_[1]) + k] *
                                  other.data_[(k * other.shape_[1]) + j];
        }
      }
    }
    return out;
  }

  auto add_(const Tensor &other, Tensor &out) const -> Tensor & {
    return binary_elementwise_(
        [](T &out_element, const T this_element, const T other_element) {
          out_element = this_element + other_element;
        },
        other, out);
  }

  auto add_(const Tensor &other) -> Tensor & { return add_(other, *this); }

  // Subtract another tensor from the current tensor and store the result in an
  // output tensor.
  //
  // The operand and output tensors must have the same shape.
  //
  // Returns the output tensor to enable method chaining.
  auto sub_(const Tensor &other, Tensor &out) const -> Tensor & {
    return binary_elementwise_(
        [](T &out_element, const T this_element, const T other_element) {
          out_element = this_element - other_element;
        },
        other, out);
  }

  // Subtract another tensor from the current tensor and store the result in the
  // current tensor.
  //
  // Both tensors must have the same shape.
  //
  // Returns the current tensor to enable method chaining.
  auto sub_(const Tensor &other) -> Tensor & { return sub_(other, *this); }

  auto relu_(Tensor &out) const -> Tensor & {
    return unary_elementwise_(
        [](T &out_element, const T this_element) {
          out_element = std::max(T(0), this_element);
        },
        out);
  }

  auto softmax_(const dimension_count_t dim, Tensor &out) const -> Tensor & {
    if (shape_ != out.shape_) {
      throw std::invalid_argument(
          "The output tensor must have the same shape as the current tensor.");
    }
    // Both tensors must be 2-dimensional.
    // TODO: allow tensors with greater than 2 dimensions.
    if (shape_.numdim() != 2) {
      throw std::invalid_argument("The tensor must be 2-dimensional.");
    }
    if (dim >= shape_.numdim()) {
      throw std::invalid_argument("The dimension must exist in the shape.");
    }

    const dimension_count_t fixed_dim = 1 - dim;
    const dimension_count_t varying_dim = dim;
    auto to_flat_idx = [this, fixed_dim,
                        varying_dim](dimension_size_t flat_fixed_idx,
                                     dimension_size_t flat_varying_idx) {
      return (flat_fixed_idx * strides_[fixed_dim]) +
             (flat_varying_idx * strides_[varying_dim]);
    };

    for (dimension_size_t flat_fixed_idx = 0;
         flat_fixed_idx < shape_[fixed_dim]; ++flat_fixed_idx) {
      T max = data_[to_flat_idx(flat_fixed_idx, 0)];
      for (dimension_size_t flat_varying_idx = 0;
           flat_varying_idx < shape_[varying_dim]; ++flat_varying_idx) {
        max =
            std::max(max, data_[to_flat_idx(flat_fixed_idx, flat_varying_idx)]);
      }
      T exp_sum = T(0);
      for (dimension_size_t flat_varying_idx = 0;
           flat_varying_idx < shape_[varying_dim]; ++flat_varying_idx) {
        const dimension_size_t flat_idx =
            to_flat_idx(flat_fixed_idx, flat_varying_idx);
        const T exp = std::exp(data_[flat_idx] - max);
        exp_sum += exp;
        out.data_[flat_idx] = exp;
      }
      for (dimension_size_t flat_varying_idx = 0;
           flat_varying_idx < shape_[varying_dim]; ++flat_varying_idx) {
        out.data_[to_flat_idx(flat_fixed_idx, flat_varying_idx)] /= exp_sum;
      }
    }
    return out;
  }

  auto log_(Tensor &out) const -> Tensor & {
    return unary_elementwise_(
        [](T &out_element, const T this_element) {
          out_element = std::log(this_element);
        },
        out);
  }

  auto mul_(const Tensor &other, Tensor &out) const -> Tensor & {
    return binary_elementwise_(
        [](T &out_element, const T this_element, const T other_element) {
          out_element = this_element * other_element;
        },
        other, out);
  }

  auto mul_(const Tensor &other) -> Tensor & { return mul_(other, *this); }

  auto mul_(const T scalar, Tensor &out) -> Tensor & {
    return unary_elementwise_(
        [scalar](T &out_element, const T this_element) {
          out_element = this_element * scalar;
        },
        out);
  }

  auto mul_(const T scalar) -> Tensor & { return mul_(scalar, *this); }

  auto neg_(Tensor &out) const -> Tensor & {
    return unary_elementwise_(
        [](T &out_element, const T this_element) {
          out_element = -this_element;
        },
        out);
  }

  auto sum_(Tensor &out) const -> Tensor & {
    if (out.shape_ != Shape{1}) {
      throw std::invalid_argument(
          "The output tensor must be a 1-dimensional tensor of size 1.");
    }
    out.data_[0] = std::reduce(data_.begin(), data_.end());
    return out;
  }

  auto pow_(const T power, Tensor &out) const -> Tensor & {
    if (power == 0 || power == 1) {
      throw std::logic_error("The power must not be 0 or 1.");
    }
    return unary_elementwise_(
        [power](T &out_element, const T this_element) {
          out_element = std::pow(this_element, power);
        },
        out);
  }

  auto pow_(const T power) -> Tensor & { return pow_(power, *this); }

  // Divide the tensor by another tensor and store the result in an output
  // tensor.
  //
  // The operand and output tensors must have the same shape.
  //
  // Returns the output tensor to enable method chaining.
  //
  // In case of division by zero, the behavior of the templated type is used.
  auto div_(const Tensor &other, Tensor &out) const -> Tensor & {
    return binary_elementwise_(
        [](T &out_element, const T this_element, const T other_element) {
          out_element = this_element / other_element;
        },
        other, out);
  }

  auto div_(const T scalar) -> Tensor & { return mul_(1 / scalar); }

  auto mean_(Tensor &out) const -> Tensor & {
    return sum_(out).div_(shape_.numel());
  }

  // Fill the tensor with zeros in-place.
  auto zero_() -> void { std::fill(data_.begin(), data_.end(), T(0)); }

  auto broadcast_(Tensor &out) const -> Tensor & {
    if (shape_.numdim() != out.shape_.numdim()) {
      throw std::invalid_argument("Cannot broadcast: source shape " +
                                  shape_.to_string() + " and output shape " +
                                  out.shape_.to_string() +
                                  " must have the same "
                                  "number of dimensions.");
    }

    // Check that the current shape is compatible with the output shape.
    for (dimension_count_t i = 0; i < shape_.numdim(); ++i) {
      const dimension_size_t this_dim_val = shape_[i];
      const dimension_size_t out_dim_val = out.shape_[i];

      if (this_dim_val != 1 && this_dim_val != out_dim_val) {
        throw std::invalid_argument(
            "Shapes are not compatible under the given "
            "broadcasting rules: dimension mismatch at "
            "index " +
            std::to_string(i) + " (source: " + std::to_string(this_dim_val) +
            ", output: " + std::to_string(out_dim_val) + ").");
      }
    }

    // TODO: instead of copying to a different tensor, return a view of the
    // current tensor. This would require separating tensor storage from the
    // view.

    std::vector<dimension_size_t> out_idx(out.shape_.numdim(), 0);
    dimension_size_t flat_this_idx = 0;

    // TODO: iterate over the current tensor for better cache locality.
    for (dimension_size_t flat_out_idx = 0; flat_out_idx < out.shape_.numel();
         ++flat_out_idx) {
      out.data_[flat_out_idx] = data_[flat_this_idx];

      for (dimension_count_t dim_idx = out.shape_.numdim(); dim_idx-- > 0;) {
        if (shape_[dim_idx] != 1) {
          flat_this_idx += strides_[dim_idx];
        }
        ++out_idx[dim_idx];
        if (out_idx[dim_idx] < out.shape_[dim_idx]) {
          break;
        }
        if (shape_[dim_idx] != 1) {
          flat_this_idx -= out_idx[dim_idx] * strides_[dim_idx];
        }
        out_idx[dim_idx] = 0;
      }
    }
    return out;
  }

  [[nodiscard]] static auto transpose_(const Tensor &source) -> Tensor {
    if (source.shape_.numdim() != 2) {
      throw std::invalid_argument("The source tensor must be 2-dimensional.");
    }

    // TODO: instead of copying to a different tensor, return a view of the
    // source tensor. This would require separating tensor storage from the
    // view.

    Tensor out(WithoutNode(), Shape{source.shape_[1], source.shape_[0]});
    for (dimension_size_t i = 0; i < source.shape_.numel(); ++i) {
      const dimension_size_t row = i / source.shape_[1];
      const dimension_size_t col = i % source.shape_[1];
      out.data_[(col * source.shape_[0]) + row] = source.data_[i];
    }
    return out;
  }

  // Returns the tensor's gradient, creating it if it does not exist.
  [[nodiscard]] auto ensured_gradient() -> Tensor & {
    if (!gradient_) {
      gradient_ = std::make_unique<Tensor>(WithoutNode(), shape_);
    }
    return *gradient_;
  }
};

// Tensor initialization utilities.
template <typename T> class Tensor<T>::Init { // LCOV_EXCL_START
  // TODO: support injecting a random number generator to enable unit testing.
  // Then, remove the lcov exclusion annotations.
public:
  Init() = delete;

  // Uniform real distribution.
  //
  // The lower bound is inclusive and the upper bound is exclusive.
  static auto uniform(Shape shape, T lower, T upper)
      -> std::shared_ptr<Tensor<T>>
    requires std::floating_point<T>
  {
    return with_distribution(shape,
                             std::uniform_real_distribution<T>(lower, upper));
  }

  // Uniform integer distribution.
  //
  // The lower and upper bounds are inclusive.
  static auto uniform(Shape shape, T lower, T upper)
      -> std::shared_ptr<Tensor<T>>
    requires std::integral<T>
  {
    return with_distribution(shape,
                             std::uniform_int_distribution<T>(lower, upper));
  }

  // Kaiming uniform initialization.
  //
  // Uses fan-in mode and a gain of sqrt(2), suitable for ReLU.
  // https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/nn/init.py#L534
  static auto kaiming_uniform(Shape shape) -> std::shared_ptr<Tensor<T>>
    requires std::floating_point<T>
  {
    const T bound = std::sqrt(6.0 / static_cast<T>(shape.at(0)));
    return uniform(shape, -bound, bound);
  }

private:
  static auto get_rng() -> std::mt19937 & {
    static std::mt19937 rng(std::random_device{}());
    return rng;
  }

  template <typename Distribution>
  static auto with_distribution(Shape shape, Distribution distribution)
      -> std::shared_ptr<Tensor<T>> {
    std::mt19937 &rng = get_rng();
    std::vector<T> data(shape.numel());
    std::generate(data.begin(), data.end(),
                  [&rng, &distribution]() { return distribution(rng); });
    return Tensor<T>::create(shape, std::move(data));
  }
}; // LCOV_EXCL_STOP
