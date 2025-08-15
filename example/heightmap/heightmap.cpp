// Fit a heightmap.
//
// Usage:
//   heightmap <input_file> <output_dir>
//
// The input file is a PGM image describing the heightmap to fit.
// The output directory is where predicted heightmaps will be written.
//
// To generate your own heightmap, you can use the following site to
// export a PNG and then convert it to a PGM using the `png_to_pgm`
// script included with this example.
//  https://manticorp.github.io/unrealheightmap/index.html
//
// Each x, y pixel coordinate in the PGM image is normalized to the range
// [-1, 1] and used as an input to the model. The targets are the
// corresponding pixel values, also normalized to the range [-1, 1].
//
// The model is a 4-layer feedforward neural network with the following
// architecture.
//   Linear(2, 128) -> ReLU ->
//   Linear(128, 64) -> ReLU ->
//   Linear(64, 32) -> ReLU ->
//   Linear(32, 1)
//
// Batch gradient descent with momentum and mean squared error loss is used
// to optimize model parameters. The entire epoch is used as input in each
// iteration. For an 800x800 PGM image, this means there are 640k samples in
// each iteration.
//
// During training, predicted heightmaps are written to the output directory
// to enable visualizing training progress. The loss is reported regularly
// to stdout.

#include <algorithm>
#include <array>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tenadiff/linear.hpp>
#include <tenadiff/loss.hpp>
#include <tenadiff/optimizer.hpp>
#include <tenadiff/shape.hpp>
#include <tenadiff/tensor.hpp>

namespace {

class PGM {
public:
  // Read a PGM image into a tensor of integers given a filename.
  //
  // The returned tensor will have a shape of (height, width) and will contain
  // the pixel values of the image.
  static auto read(const std::string &filename) -> std::shared_ptr<Tensor<int>>;

  // Write a PGM image to a file given a filename and a tensor of integers.
  //
  // The tensor must have a shape of (height, width) and must contain the pixel
  // values of the image.
  static auto write(const std::string &filename, const Tensor<int> &image)
      -> void;

  // Get the maximum pixel value of a PGM image.
  [[nodiscard]] static auto max_pixel_value() -> int;

private:
  // The maximum pixel value of a PGM image.
  //
  // For simplicity, assumes that only 8-bit PGM images are used.
  static constexpr int max_pixel_value_ = 255;
};

// Returns min-max normalized inputs and targets for a PGM image.
//
// The max_pixel_value is the maximum pixel value of the PGM image.
// The minimum pixel value is assumed to be 0.
//
// The inputs are the normalized x and y coordinates of pixels in the image.
// The shape of the inputs is (height * width, 2).
//
// The targets are the normalized values of pixels in the image.
// The shape of the targets is (height * width, 1).
auto min_max_normalized_inputs_and_targets(const Tensor<int> &image,
                                           int max_pixel_value)
    -> std::pair<std::shared_ptr<Tensor<double>>,
                 std::shared_ptr<Tensor<double>>>;

// Unnormalizes and reshapes a tensor of predictions to represent a PGM image.
//
// The predictions are the min-max normalized predicted pixel values for each
// pixel in the original PGM image. The shape of the predictions must be
// (height * width, 1).
//
// The shape represents the shape of the original PGM image.
//
// The max_pixel_value is the maximum pixel value of the original PGM image.
// The minimum pixel value is assumed to be 0.
auto unnormalized_reshaped_predictions(const Tensor<double> &predictions,
                                       Shape shape, int max_pixel_value)
    -> std::shared_ptr<Tensor<int>>;

} // namespace

auto main(int argc, char *argv[]) -> int {
  try {
    // Configuration.
    const auto args = std::span(argv, argc);

    if (args.size() < 3) {
      throw std::runtime_error("Usage: " + std::string(args[0]) +
                               " <input_file> <output_dir>");
    }

    const std::string input_file = args[1];
    const std::string output_dir = args[2];

    if (output_dir.empty() || output_dir.back() != '/') {
      throw std::runtime_error("Output directory must end with a slash.");
    }

    const auto image = PGM::read(input_file);
    auto [inputs, targets] =
        min_max_normalized_inputs_and_targets(*image, PGM::max_pixel_value());

    const int max_epochs = 5000;
    const dimension_size_t epoch_size = inputs->shape().at(0);
    const double learning_rate = 0.05;
    const double momentum = 0.9;
    const int report_loss_every_n_epochs = 10;
    const int report_pgm_growth_rate = 10;
    const int report_pgm_every_n_epochs_initial = 1;
    const int report_pgm_every_n_epochs_max = 100;
    const auto hidden_layer_sizes =
        std::array<dimension_size_t, 3>{128, 64, 32};

    // Model.
    auto lin1 = Linear<double>(epoch_size, inputs->shape().at(1),
                               hidden_layer_sizes[0]);
    auto lin1relu =
        Tensor<double>::create(Shape{epoch_size, hidden_layer_sizes[0]});
    auto lin2 = Linear<double>(epoch_size, hidden_layer_sizes[0],
                               hidden_layer_sizes[1]);
    auto lin2relu =
        Tensor<double>::create(Shape{epoch_size, hidden_layer_sizes[1]});
    auto lin3 = Linear<double>(epoch_size, hidden_layer_sizes[1],
                               hidden_layer_sizes[2]);
    auto lin3relu =
        Tensor<double>::create(Shape{epoch_size, hidden_layer_sizes[2]});
    auto lin4 = Linear<double>(epoch_size, hidden_layer_sizes[2], 1);

    // Loss.
    auto mse = MeanSquaredErrorLoss<double>(Shape{epoch_size, 1});

    // Optimizer.
    auto optimizer = SGDWithMomentum<double>(
        SGDWithMomentum<double>::LearningRate(learning_rate),
        SGDWithMomentum<double>::Momentum(momentum));

    // Training.
    int report_pgm_every_n_epochs = report_pgm_every_n_epochs_initial;
    for (auto i = 0; i < max_epochs; ++i) {
      lin1(*inputs).relu(*lin1relu);
      lin2(*lin1relu).relu(*lin2relu);
      lin3(*lin2relu).relu(*lin3relu);
      auto &predictions = lin4(*lin3relu);
      auto &loss = mse(MeanSquaredErrorLoss<double>::Predictions(predictions),
                       MeanSquaredErrorLoss<double>::Targets(*targets));

      auto compute_graph = loss.compute_graph();
      compute_graph.backward();
      optimizer.step(compute_graph);

      if (i % report_loss_every_n_epochs == 0) {
        std::cout << "Epoch " << i << " | Loss: " << loss.at({0}) << "\n"
                  << std::flush;
      }

      if (i > report_pgm_every_n_epochs * report_pgm_growth_rate) {
        report_pgm_every_n_epochs =
            std::min(report_pgm_every_n_epochs * report_pgm_growth_rate,
                     report_pgm_every_n_epochs_max);
      }

      if (i % report_pgm_every_n_epochs == 0) {
        PGM::write(output_dir + "epoch_" + std::to_string(i) + ".pgm",
                   *unnormalized_reshaped_predictions(
                       predictions, image->shape(), PGM::max_pixel_value()));
      }

      compute_graph.reset();
    }
    std::cout << "----------------------------------------" << "\n";
    std::cout << "Reached max epochs." << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

namespace {

auto PGM::read(const std::string &filename) -> std::shared_ptr<Tensor<int>> {
  std::ifstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Could not open file " + filename);
  }

  std::string line;
  std::getline(file, line);
  if (line != "P2") {
    throw std::runtime_error("File is not a valid PGM (P2) file.");
  }

  std::getline(file, line);
  std::stringstream string_stream(line);
  int width = 0;
  int height = 0;
  string_stream >> width >> height;

  if (width <= 0 || height <= 0) {
    throw std::runtime_error("Invalid image dimensions in PGM header.");
  }

  int max_pixel_value = 0;
  file >> max_pixel_value;
  if (max_pixel_value != max_pixel_value_) {
    throw std::runtime_error(
        "Invalid max pixel value in PGM header. Expected " +
        std::to_string(max_pixel_value_) + " but got " +
        std::to_string(max_pixel_value));
  }

  std::vector<int> image(static_cast<dimension_size_t>(height * width));
  for (dimension_size_t y = 0; std::cmp_less(y, height); ++y) {
    for (dimension_size_t x = 0; std::cmp_less(x, width); ++x) {
      if (!(file >> image[(y * width) + x])) {
        throw std::runtime_error("Malformed PGM pixel data.");
      }
    }
  }

  file.close();
  return Tensor<int>::create({static_cast<dimension_size_t>(height),
                              static_cast<dimension_size_t>(width)},
                             std::move(image));
}

auto PGM::write(const std::string &filename, const Tensor<int> &image) -> void {
  if (image.shape().numdim() != 2) {
    throw std::runtime_error("Image data is not 2D.");
  }

  if (image.shape().numel() == 0) {
    throw std::runtime_error("Image data is empty, cannot write PGM file.");
  }

  std::ofstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file " + filename +
                             " for writing.");
  }

  const auto height = image.shape().at(0);
  const auto width = image.shape().at(1);

  file << "P2" << '\n';
  file << width << " " << height << '\n';
  file << max_pixel_value_ << '\n';

  for (dimension_size_t y = 0; y < height; ++y) {
    for (dimension_size_t x = 0; x < width; ++x) {
      file << image.at({y, x}) << (x == width - 1 ? "" : " ");
    }
    file << '\n';
  }

  file.close();
}

auto PGM::max_pixel_value() -> int { return max_pixel_value_; }

auto min_max_normalized_inputs_and_targets(const Tensor<int> &image,
                                           int max_pixel_value)
    -> std::pair<std::shared_ptr<Tensor<double>>,
                 std::shared_ptr<Tensor<double>>> {
  std::vector<double> inputs(image.shape().numel() * 2);
  std::vector<double> targets(image.shape().numel());
  auto rescale = [](auto value, auto max_value) {
    return (static_cast<double>(value) / static_cast<double>(max_value) * 2) -
           1;
  };
  const auto height = image.shape().at(0);
  const auto width = image.shape().at(1);
  for (dimension_size_t y = 0; y < height; ++y) {
    for (dimension_size_t x = 0; x < width; ++x) {
      const auto input_idx = (y * width * 2) + (x * 2);
      inputs[input_idx] = rescale(y, height - 1);
      inputs[input_idx + 1] = rescale(x, width - 1);
      const auto target_idx = (y * width) + x;
      targets[target_idx] = rescale(image.at({y, x}), max_pixel_value);
    }
  }
  return std::make_pair(
      Tensor<double>::create({image.shape().numel(), 2}, std::move(inputs)),
      Tensor<double>::create({image.shape().numel(), 1}, std::move(targets)));
}

auto unnormalized_reshaped_predictions(const Tensor<double> &predictions,
                                       Shape shape, int max_pixel_value)
    -> std::shared_ptr<Tensor<int>> {
  std::vector<int> out(predictions.shape().numel());
  for (dimension_size_t i = 0; i < predictions.shape().numel(); ++i) {
    out[i] =
        static_cast<int>((predictions.at({i, 0}) + 1) / 2 * max_pixel_value);
  }
  return Tensor<int>::create(std::move(shape), std::move(out));
}

} // namespace
