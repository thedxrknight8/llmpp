#include "norms.hpp"
#include <cmath>
#include <stdexcept>

int Norms::layernorm(matrix *dest, const matrix *a, const float* gamma, const size_t gamma_length, const float* beta, const size_t beta_length, const float eps) {
    if(dest == NULL || gamma == NULL || beta == NULL || a == NULL || dest->data == NULL || a->data == NULL) {throw std::invalid_argument("[matrix.layernorm] invalid arguments.");}
    if(gamma_length != a->cols || beta_length != a->cols || eps < 0 || !isfinite(eps) || dest->rows != a->rows || dest->cols != a->cols) {throw std::invalid_argument("[matrix.layernorm] invalid params.");}

    for(size_t i = 0; i < a->rows; i++) {
        float mean = 0.0f;
        for(size_t j = 0; j < a->cols; j++) {
            mean += a->data[i * a->cols + j];
        }

        mean /= a->cols;

        float variance = 0.0f;
        for(size_t j = 0; j < dest->cols; j++) {
            dest->data[i * dest->cols + j] = a->data[i * a->cols + j] - mean;
            variance += std::pow(a->data[i * a->cols + j] - mean, 2);
        }

        variance /= a->cols;
        
        for(size_t j = 0; j < dest->cols; j++) {
            dest->data[i * dest->cols + j] /= std::sqrt(variance + eps);
            dest->data[i * dest->cols + j] = gamma[j] * dest->data[i * dest->cols + j] + beta[j];
        }
    }

    return 1;
}

int Norms::rmsnorm(matrix *dest, const matrix* a, const float* gamma, const size_t gamma_length, const float eps) {
    if(dest == NULL || dest->data == NULL || a == NULL || a->data == NULL || gamma == NULL) {throw std::invalid_argument("[matrix.rmsnorm] invalid arguments.");}
    if(dest->cols != a->cols || dest->rows != a->rows || gamma_length != a->cols || eps < 0 || !isfinite(eps)) {throw std::invalid_argument("[matrix.rmsnorm] invalid params.");}

    for(size_t i = 0; i < a->rows; i++) {
        float r = 0.0f;
        for(size_t j = 0; j < a->cols; j++) {
            r += std::pow(a->data[i * a->cols + j], 2);
        }

        r /= a->cols;
        r += eps;
        r = sqrtf(r);

        for(size_t j = 0; j < dest->cols; j++) {
            dest->data[i * dest->cols + j] = gamma[j] * a->data[i * a->cols + j] / r;
        }
    }

    return 1;
}