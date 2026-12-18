#include "mlp.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void assert_close(float actual, float expected,
                  float atol = 1e-4f, float rtol = 1e-4f) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
        throw std::runtime_error("MLP output differs from PyTorch");
    }
}

void test_mlp() {
    std::ifstream fixture("tests/mlp_ref.txt");
    if (!fixture) {
        throw std::runtime_error("Run tests/.venv/bin/python tests/pt_ref.py first");
    }

    int rows = 0, cols = 0;
    if (!(fixture >> rows >> cols) || rows <= 0 || cols != 768) {
        throw std::runtime_error("Invalid reference dimensions; expected [T, 768]");
    }

    const size_t count = static_cast<size_t>(rows) * cols;
    std::vector<float> input(count), expected(count), actual(count);
    for (auto* values : {&input, &expected}) {
        for (float& value : *values) {
            if (!(fixture >> value) || !std::isfinite(value)) {
                throw std::runtime_error("Invalid or incomplete reference data");
            }
        }
    }
    
    std::string extra;
    if (fixture >> extra) {
        throw std::runtime_error("Unexpected extra reference data");
    }

    Loader loader("weights/model.safetensors");
    MLP mlp(loader, "h.0.mlp");
    // These matrices borrow storage owned by the vectors above.
    matrix x{static_cast<size_t>(rows), static_cast<size_t>(cols), input.data()};
    matrix output{x.rows, x.cols, actual.data()};
    if (mlp.forward(&x, &output) != 1) {
        throw std::runtime_error("MLP forward failed");
    }

    for (size_t i = 0; i < count; ++i) {
        try {
            assert_close(actual[i], expected[i]);
        } catch (const std::runtime_error&) {
            std::fprintf(stderr, "Mismatch at [%zu, %zu]: actual=%.9g expected=%.9g\n",
                         i / cols, i % cols, actual[i], expected[i]);
            throw;
        }
    }
}

int main() {
    try {
        test_mlp();
        std::puts("PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
