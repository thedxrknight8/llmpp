#pragma once

#include "linear.hpp"
#include "matrix.hpp"
#include "weight_loader.hpp"

class MLP {
    private:
        int input_dim;
        int upsample_dim;

        Linear fc1;
        Linear fc2;
    
    public:
        MLP(const Loader& loader, const std::string& prefix);
        ~MLP() = default;
        int forward(matrix* x, matrix* o);

        MLP(const MLP&) = delete;
        MLP& operator=(const MLP&) = delete;
};