#include "linear.hpp"
#include "matrix.hpp"
#include <cstddef>
#include <cstdio>
#include <stdexcept>

Linear::Linear(int in_features, int out_features) {
    if(in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument("[Linear] invalid arguments.");
    }

    matrix_init(&this->weights, out_features, in_features);
    float* weight_sample_data = new float[12]{1.0, 2.0, 3.0, -1.0, 0.0, 2.0, 0.5, -0.5, 1.0, 2.0, 1.0, -1.0};

    if(!matrix_set_data(&this->weights, weight_sample_data, 12)) {
        throw std::runtime_error("[Linear] `weight` runs into `matrix_set_data` error.");
    } 

    matrix_init(&this->bias, out_features, 1);
    float* bias_sample_data = new float[4]{0.5, -1.0, 2.0, 0.0};

    if(!matrix_set_data(&this->bias, bias_sample_data, 4)) {
        throw std::runtime_error("[Linear] `bias` runs into `matrix_set_data` error.");
    }

    this->in_features = in_features;
    this->out_features = out_features;
}

Linear::~Linear() {
    matrix_destroy(&this->weights);
    matrix_destroy(&this->bias);
}

int Linear::forward_pass(matrix *x, matrix *o) {
    // o is your output matrix, x is your input matrix 
    printf("%d", x->data == NULL);

    if(x == NULL || x->data == NULL || o == NULL || o->data == NULL || 
       x->rows != this->in_features || x->cols != 1 || o->rows != this->out_features || o->cols != 1) {throw std::invalid_argument("[Linear.forward_pass] invalid arguments.");}

    matrix temp = {};
    matrix_init(&temp, this->out_features, 1);
    matrix_fill_zeroes(&temp);

    int mul_result = matmul_tiled(&temp, &this->weights, x, 32);
    if(mul_result == 0) {
        matrix_destroy(&temp);
        throw std::runtime_error("[matmul_tiled] not working.");
    }

    int add_result = matrix_add_ij(o, &temp, &this->bias);
    if(add_result == 0) {
        matrix_destroy(&temp);
        throw std::runtime_error("[matrix_add_ij] not working.");
    }

    matrix_destroy(&temp);

    return 1;
}