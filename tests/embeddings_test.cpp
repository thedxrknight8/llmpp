#include "embeddings.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct EmbeddingReference {
    size_t rows;
    size_t cols;
    std::vector<size_t> indices;
    std::vector<float> expected;
};

EmbeddingReference load_embeddings_ref(const std::string& prefix) {
    std::ifstream fixture("tests/" + prefix + "_embeddings_ref.txt");
    if (!fixture) {
        throw std::runtime_error("Run tests/.venv/bin/python tests/pt_ref.py first");
    }

    int rows = 0, cols = 0;
    if (!(fixture >> rows >> cols) || rows <= 0 || cols != 768) {
        throw std::runtime_error("Invalid reference dimensions; expected [T, 768]");
    }
    EmbeddingReference ref{static_cast<size_t>(rows), static_cast<size_t>(cols), {}, {}};
    ref.indices.resize(ref.rows);
    ref.expected.resize(ref.rows * ref.cols);
    for (size_t& index : ref.indices) {
        long long value;
        if (!(fixture >> value) || value < 0) {
            throw std::runtime_error("Invalid or incomplete reference indices");
        }
        index = static_cast<size_t>(value);
    }
    for (float& value : ref.expected) {
        if (!(fixture >> value) || !std::isfinite(value)) {
            throw std::runtime_error("Invalid or incomplete reference data");
        }
    }
    std::string extra;
    if (fixture >> extra) {
        throw std::runtime_error("Unexpected extra reference data");
    }
    return ref;
}

void assert_close(float actual, float expected) {
    // Lookup copies float32 values, so no arithmetic tolerance is needed.
    if (!std::isfinite(actual) || !std::isfinite(expected) || actual != expected) {
        throw std::runtime_error("Embedding output differs from PyTorch");
    }
}

void test_embeddings(const std::string& prefix) {
    const auto ref = load_embeddings_ref(prefix);
    Loader loader("weights/model.safetensors");
    Embedding embedding(loader, prefix);
    std::vector<float> actual(ref.rows * ref.cols);

    for (size_t row = 0; row < ref.rows; ++row) {
        // get() returns one row; this matrix borrows the vector's storage.
        matrix output{1, ref.cols, actual.data() + row * ref.cols};
        if (embedding.get(ref.indices[row], &output) != 1) {
            throw std::runtime_error("Embedding lookup failed");
        }
    }

    float max_abs_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        try {
            assert_close(actual[i], ref.expected[i]);
        } catch (const std::runtime_error&) {
            std::fprintf(stderr,
                         "%s mismatch at [%zu, %zu], index=%zu: actual=%.9g expected=%.9g\n",
                         prefix.c_str(), i / ref.cols, i % ref.cols,
                         ref.indices[i / ref.cols], actual[i], ref.expected[i]);
            throw;
        }
        max_abs_error = std::max(max_abs_error, std::abs(actual[i] - ref.expected[i]));
    }
    std::printf("%s: %zu rows, %zu values, max absolute difference=%.9g\n",
                prefix.c_str(), ref.rows, actual.size(), max_abs_error);
}

int main() {
    try {
        test_embeddings("wte");
        test_embeddings("wpe");
        std::puts("PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
