#pragma once

#include "matrix.hpp"

enum NormType {
    LayerNorm, 
    RMSNorm
};

namespace Norms {
    int layernorm(matrix* dest, const matrix* a, const float* gamma, const size_t gamma_length, const float* beta, const size_t beta_length, const float eps);
    int rmsnorm(matrix *dest, const matrix* a, const float* gamma, const size_t gamma_length, const float eps);
    
    inline int apply_norm(NormType normType, matrix* dest, const matrix* a, const float* gamma, const size_t gamma_length, const float eps, const float* beta = NULL, const size_t beta_length = -1) {
        switch(normType) {
            case NormType::LayerNorm:
                return layernorm(dest, a, gamma, gamma_length, beta, beta_length, eps);
            case NormType::RMSNorm:
                return rmsnorm(dest, a, gamma, gamma_length, eps);
        }

        return -1;
    }   
}