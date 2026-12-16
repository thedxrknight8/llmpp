#include "linear.hpp"
#include "matrix.hpp"
#include <cstddef>
#include <cstdio>
#include <stdexcept>

Linear::Linear(const Loader& loader, const std::string& prefix) {
    
    tensor_info weight_info = loader.get(prefix + ".weight");
    if(weight_info.shape.size() != 2 || weight_info.nbytes != (size_t)weight_info.shape[0] * weight_info.shape[1] * sizeof(float)) {
        throw std::runtime_error("[Linear] not correct shape for weight_info");
    }
    matrix_init(&this->weights, weight_info.shape[0], weight_info.shape[1]);
    std::memcpy(this->weights.data, weight_info.start_mem_addr, weight_info.nbytes); // copy the bytes over directly
    
    tensor_info bias_info = loader.get(prefix + ".bias");
    if(bias_info.shape.size() != 1 || bias_info.shape[0] != weight_info.shape[1] || bias_info.nbytes != (size_t)bias_info.shape[0] * sizeof(float)) {
        throw std::runtime_error("[Linear] weight mismatch in dimensions or size");
    }
    matrix_init(&this->bias, 1, bias_info.shape[0]);
    std::memcpy(this->bias.data, bias_info.start_mem_addr, bias_info.nbytes);

    this->in_features = weight_info.shape[0];
    this->out_features = weight_info.shape[1];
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