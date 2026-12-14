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
        int forward_pass(matrix* x, matrix* o);

        Linear(const Linear&) = delete;
        Linear& operator=(const Linear&) = delete;
};