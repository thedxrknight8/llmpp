#include "linear.hpp"
#include "matrix.hpp"
#include <cstddef>
#include <cstdio>
#include <stdexcept>

Linear::Linear(int in_features, int out_features) {
    if(in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument("[Linear] invalid arguments.");
    }

    matrix_init(&this->weights, in_features, out_features);
    if(!matrix_fill_random(&this->weights, -1.0f, 1.0f)) {
        throw std::runtime_error("[Linear] `bias` runs into `matrix_fill_random` error.");
    }

    matrix_init(&this->bias, 1, out_features);

    if(!matrix_fill_random(&this->bias)) {
        throw std::runtime_error("[Linear] `bias` runs into `matrix_fill_random` error.");
    }

    this->in_features = in_features;
    this->out_features = out_features;
}

Linear::~Linear() {
    matrix_destroy(&this->weights);
    matrix_destroy(&this->bias);
}

// W: 1024x2048, X: 4x1024, O: 4x2048, B: 1x2048 (x4) (EX)
int Linear::forward(matrix *x, matrix *o) {
    // o is your output matrix, x is your input matrix 
    if(x == NULL || x->data == NULL || o == NULL || o->data == NULL || 
       x->cols != this->in_features  || o->cols != this->out_features || o->rows != x->rows || this->weights.rows != x->cols || this->weights.cols != o->cols) {
        throw std::invalid_argument("[Linear.forward] invalid arguments.");
    }
    matrix_fill_zeroes(o);
    
    int mul_result = matmul_tiled(o, x, &this->weights, 32);
    if(mul_result == 0) {
        throw std::runtime_error("[matmul_tiled] not working.");
    }

    for(size_t i = 0; i < o->rows; i++) {
        for(size_t j = 0; j < o->cols; j++) {
            o->data[i * o->cols + j] += this->bias.data[j];
        }
    }

    return 1;
}