#pragma once

#include "matrix.hpp"
#include "weight_loader.hpp"

class Linear {
    private:
        matrix weights{};
        matrix bias{};

        int in_features;
        int out_features;
    public:
        Linear(const Loader& loader, const std::string& prefix);
        Linear(int in_features, int out_features);
        ~Linear();
        int forward(matrix* x, matrix* o);
        // w: in_features x out_features (row-major), b: 1 x out_features

        int in_dim() const {return this->in_features;}
        int out_dim() const {return this->out_features;}

        Linear(const Linear&) = delete;
        Linear& operator=(const Linear&) = delete;
};