# NanoNet.cu

Neural network framework in C++/CUDA with no extra dependencies.

## Plan

Although this project aims to be a framework, milestones are
focussed around specific models. This way, progress
can be demonstrated and performance measured.

- [ ] Milestone 1: Dense MNIST
    - [ ] Adam optimizer
    - [ ] Constant learning rate schedule
    - [ ] Input layer
    - [ ] Dense layer
    - [ ] ReLu activation
    - [ ] Softmax activation
    - [ ] Categorical cross entropy loss
- [ ] Milestone 2: Convolutional MNIST
    - [ ] 2D convolution
    - [ ] 2D max pooling
    - [ ] Flatten
    - [ ] Batch normalization
    - [ ] Dropout

## Credit

This project is inspired by [llm.c](https://github.com/karpathy/llm.c),
[nanoGPT](https://github.com/karpathy/nanoGPT), and
[litenet](https://github.com/martin226/litenet/tree/main).

