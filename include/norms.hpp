#pragma once

#include "matrix.hpp"

enum NormType {
    LayerNorm, 
    RMSNorm
};

namespace Norms {
    int layernorm(matrix* dest, const matrix* a, const float* gamma, const size_t gamma_length, const float* beta, const size_t beta_length, const float eps);
    int rmsnorm(matrix *dest, const matrix* a, const float* gamma, const size_t gamma_length, const float eps);
}