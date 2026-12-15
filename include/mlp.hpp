#pragma once

#include "linear.hpp"
#include "matrix.hpp"

class MLP {
    private:
        int input_dim;
        int upsample_dim;

        Linear fc1;
        Linear fc2;
    
    public:
        MLP(int input_dim, int upsample_dim) : 
            input_dim(input_dim),
            upsample_dim(upsample_dim),
            fc1(input_dim, upsample_dim), 
            fc2(upsample_dim, input_dim) {}

        ~MLP() = default;
        int forward(matrix* x, matrix* o);
};