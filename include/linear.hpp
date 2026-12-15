#pragma once

#include "matrix.hpp"

class Linear {
    private:
        matrix weights{};
        matrix bias{};

        int in_features;
        int out_features;
    public:
        Linear(int in_features, int out_features);
        ~Linear();
        int forward(matrix* x, matrix* o);
        // w: out_features x in_features (row-major), b: out_features

        Linear(const Linear&) = delete;
        Linear& operator=(const Linear&) = delete;
};