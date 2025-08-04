#pragma once

#include "tensor.hpp"

// Base class for all neural network modules.
//
// Modules contain parameters and other modules.
//
// A parameter is a tensor that is owned by the module and
// is registered to receive a gradient during the backward pass.
template <typename T> class Module {
public:
  // Default constructor.
  Module() = default;

  // Default destructor.
  virtual ~Module() = default;

  // Rule of 5. No copies or movement.
  Module(const Module &) = delete;
  Module(Module &&) = delete;
  auto operator=(const Module &) -> Module & = delete;
  auto operator=(Module &&) -> Module & = delete;

  // Register a parameter within the module.
  //
  // The parameter is set to require a gradient during the backward pass.
  //
  // The parameter must meet the criteria for a tensor
  // requiring gradients.
  auto register_parameter(Tensor<T> &parameter) -> void {
    parameter.set_requires_grad(true);
    parameters_.push_back(&parameter);
  }

private:
  // The parameters of the module.
  //
  // The parameters must be owned by the derived module.
  // The lifetime of the parameters must match the lifetime of the module.
  std::vector<Tensor<T> *> parameters_;
};
