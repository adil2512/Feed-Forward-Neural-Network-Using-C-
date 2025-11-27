#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <iomanip>
#include <stdexcept>

double LEARNING_RATE = 0.1;     // made non-const so main() can set it
const double EPSILON = 1e-8;

// Simple Matrix class (rows x cols)
class Matrix {
public:
    int rows, cols;
    std::vector<std::vector<double>> data;

    Matrix(int r = 0, int c = 0, bool randomize = false) : rows(r), cols(c), data(r, std::vector<double>(c, 0.0)) {
        if (randomize) {
            std::random_device rd;
            std::mt19937 gen(rd());
            double stddev = std::sqrt(2.0 / (r + c + EPSILON));
            std::normal_distribution<> dis(0.0, stddev);
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j)
                    data[i][j] = dis(gen);
        }
    }

    Matrix add(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) throw std::invalid_argument("Matrix dimensions mismatch for addition");
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] + other.data[i][j];
        return result;
    }

    Matrix multiply(const Matrix& other) const {
        if (cols != other.rows) throw std::invalid_argument("Matrix dimensions mismatch for multiplication");
        Matrix result(rows, other.cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < other.cols; ++j) {
                double sum = 0.0;
                for (int k = 0; k < cols; ++k) sum += data[i][k] * other.data[k][j];
                result.data[i][j] = sum;
            }
        }
        return result;
    }

    Matrix transpose() const {
        Matrix result(cols, rows);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                result.data[j][i] = data[i][j];
        return result;
    }

    Matrix sigmoid() const {
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                double x = data[i][j];
                double v = std::max(-500.0, std::min(500.0, x));
                result.data[i][j] = 1.0 / (1.0 + std::exp(-v));
            }
        }
        return result;
    }

    Matrix sigmoid_derivative() const {
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) {
                double s = data[i][j]; // expects s = sigmoid(z)
                result.data[i][j] = s * (1.0 - s);
            }
        return result;
    }

    Matrix element_multiply(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) throw std::invalid_argument("Matrix dimensions mismatch for element-wise multiply");
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] * other.data[i][j];
        return result;
    }

    Matrix scalar_multiply(double scalar) const {
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] * scalar;
        return result;
    }

    void print() const {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                std::cout << std::fixed << std::setprecision(4) << data[i][j] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
};

// Single layer: weights (out x in), bias (1 x out)
class NeuralLayer {
public:
    Matrix weights;
    Matrix bias;
    NeuralLayer(int input_size, int output_size)
        : weights(output_size, input_size, true),
          bias(1, output_size, false) {}

    // input is (1 x in). forward returns z as (1 x out) (no activation here)
    Matrix forward(const Matrix& input) const {
        Matrix z = weights.multiply(input.transpose()).transpose().add(bias);
        return z;
    }

    // straightforward SGD update: W = W - lr * dW ; b = b - lr * db
    void update(const Matrix& weight_grad, const Matrix& bias_grad) {
        // weight_grad must be (out x in), bias_grad (1 x out)
        Matrix w_delta = weight_grad.scalar_multiply(-LEARNING_RATE);
        Matrix b_delta = bias_grad.scalar_multiply(-LEARNING_RATE);
        weights = weights.add(w_delta);
        bias = bias.add(b_delta);
    }
};

// Neural network
class NeuralNetwork {
public:
    std::vector<NeuralLayer> layers;
    int input_size;
    int output_size;

    NeuralNetwork(const std::vector<int>& layer_sizes) {
        input_size = layer_sizes[0];
        output_size = layer_sizes.back();
        for (size_t i = 1; i < layer_sizes.size(); ++i) {
            layers.emplace_back(layer_sizes[i-1], layer_sizes[i]);
        }
    }

    // prediction (activations only) - returns final activation (1 x out)
    Matrix predict(const Matrix& input) {
        Matrix activation = input;
        for (auto& layer : layers) {
            activation = layer.forward(activation).sigmoid();
        }
        return activation;
    }

    // forward but keep activations (acts[0] = input, acts[1] = a1, ..., acts[L] = pred)
    std::vector<Matrix> forward_with_activations(const Matrix& input) {
        Matrix activation = input;
        std::vector<Matrix> acts;
        acts.push_back(activation);
        for (auto& layer : layers) {
            Matrix z = layer.forward(activation); // (1 x out)
            activation = z.sigmoid();             // (1 x out)
            acts.push_back(activation);
        }
        return acts;
    }

    double mse_loss(const Matrix& predictions, const Matrix& targets) {
        double loss = 0.0;
        for (int i = 0; i < predictions.rows; ++i) {
            for (int j = 0; j < predictions.cols; ++j) {
                double err = predictions.data[i][j] - targets.data[i][j];
                loss += err * err / 2.0;
            }
        }
        return loss / (predictions.rows * predictions.cols);
    }

    // Backprop per-sample SGD
    std::vector<Matrix> backward(const std::vector<Matrix>& activations, const Matrix& targets, const Matrix& predictions) {
        std::vector<Matrix> gradients(layers.size());

        // Correct initial delta: (pred - target) ⊙ sigmoid'(pred)
        Matrix error = predictions.add(targets.scalar_multiply(-1.0)); // (1 x out)
        Matrix delta = error.element_multiply(predictions.sigmoid_derivative()); // (1 x out)

        for (int l = (int)layers.size() - 1; l >= 0; --l) {
            // activations[l] is a_{l-1} (1 x n)
            // delta is (1 x m)

            // dW = delta^T * a_prev  => (m x 1) * (1 x n) => (m x n)
            Matrix weight_grad = delta.transpose().multiply(activations[l]); // (m x n)

            // db = delta (1 x m)
            Matrix bias_grad = delta;

            // update parameters
            layers[l].update(weight_grad, bias_grad);

            gradients[l] = delta; // optional store

            // propagate to previous layer if exists
            if (l > 0) {
                // propagated = delta * W_l  => (1 x n)
                Matrix propagated = delta.multiply(layers[l].weights); // (1 x n)

                // Only multiply by sigmoid_derivative if previous layer is a neuron layer
                // (i.e., activations[l-1] is activation of a layer, not the raw input)
                if (l - 1 > 0) {
                    Matrix sigprime_prev = activations[l-1].sigmoid_derivative(); // (1 x n)
                    delta = propagated.element_multiply(sigprime_prev);
                } else {
                    // previous is raw input (no activation), so don't element-multiply
                    delta = propagated;
                }
            }
        }
        return gradients;
    }

    // Train (per-sample SGD)
    void train(const std::vector<Matrix>& inputs, const std::vector<Matrix>& targets, int epochs = 1000, int print_every = 100) {
        if (inputs.size() != targets.size()) throw std::invalid_argument("Inputs and targets size mismatch");
        size_t N = inputs.size();

        for (int e = 0; e < epochs; ++e) {
            double epoch_loss = 0.0;
            for (size_t i = 0; i < N; ++i) {
                std::vector<Matrix> acts = forward_with_activations(inputs[i]);
                Matrix pred = acts.back();
                epoch_loss += mse_loss(pred, targets[i]);
                backward(acts, targets[i], pred);
            }
            if (e % print_every == 0) {
                std::cout << "Epoch " << e << " loss: " << (epoch_loss / N) << std::endl;
            }
        }
    }
};

// -------------------- main --------------------
int main() {
    // user-level hyperparams
    const int EPOCHS = 5000;
    const double LR = 0.1;
    LEARNING_RATE = LR; // set global learning rate

    // network architecture: 2 -> 2 -> 1
    NeuralNetwork nn({2, 2, 1});

    // Optional: to use deterministic start, uncomment and set weights/biases explicitly (shapes must match)
    /*
    nn.layers[0].weights.data = {{0.5, 0.2}, {-0.3, 0.8}}; // (2x2)
    nn.layers[0].bias.data    = {{0.0, 0.0}};              // (1x2)
    nn.layers[1].weights.data = {{1.0, -1.0}};             // (1x2)
    nn.layers[1].bias.data    = {{0.0}};                   // (1x1)
    */

    // Prepare OR dataset
    std::vector<Matrix> inputs;
    std::vector<Matrix> targets;

    Matrix x1(1, 2, false); x1.data[0][0] = 0.0; x1.data[0][1] = 0.0;
    Matrix y1(1, 1, false); y1.data[0][0] = 0.0;
    inputs.push_back(x1); targets.push_back(y1);

    Matrix x2(1, 2, false); x2.data[0][0] = 0.0; x2.data[0][1] = 1.0;
    Matrix y2(1, 1, false); y2.data[0][0] = 1.0;
    inputs.push_back(x2); targets.push_back(y2);

    Matrix x3(1, 2, false); x3.data[0][0] = 1.0; x3.data[0][1] = 0.0;
    Matrix y3(1, 1, false); y3.data[0][0] = 1.0;
    inputs.push_back(x3); targets.push_back(y3);

    Matrix x4(1, 2, false); x4.data[0][0] = 1.0; x4.data[0][1] = 1.0;
    Matrix y4(1, 1, false); y4.data[0][0] = 1.0;
    inputs.push_back(x4); targets.push_back(y4);

    // Print initial predictions
    std::cout << "Initial predictions (before training):\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
        Matrix p = nn.predict(inputs[i]);
        std::cout << "input: [" << inputs[i].data[0][0] << ", " << inputs[i].data[0][1] << "] -> ";
        p.print();
    }

    // Train
    nn.train(inputs, targets, EPOCHS, 100);

    // Print final predictions
    std::cout << "Final predictions (after training):\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
        Matrix p = nn.predict(inputs[i]);
        std::cout << "input: [" << inputs[i].data[0][0] << ", " << inputs[i].data[0][1] << "] -> ";
        p.print();
    }

    // Print final weights
    std::cout << "Final weights and biases:\n";
    for (size_t l = 0; l < nn.layers.size(); ++l) {
        std::cout << "Layer " << l << " weights:\n"; nn.layers[l].weights.print();
        std::cout << "Layer " << l << " bias:\n";    nn.layers[l].bias.print();
    }

    return 0;
}
