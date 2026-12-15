#include "activations.hpp"
#include <algorithm>


int Activations::softmax(matrix* dest, const matrix* a, int axis) {
    if(dest == NULL || a == NULL || dest->data == NULL || a->data == NULL) {throw std::invalid_argument("[matrix.softmax] invalid arguments.");}
    if(dest->rows != a->rows || dest->cols != a->cols) {throw std::invalid_argument("[matrix.softmax] invalid dimensions.");}
    
    if(axis == 0) { // ROW-AXIS
        for(size_t i = 0; i < a->rows; i++) {
            float argmax = a->data[i * a->cols];
            for(size_t j = 1; j < a->cols; j++) {
                argmax = std::max(argmax, a->data[i * a->cols + j]);
            }
            float argsum = 0.0f;
            for(size_t j = 0; j < a->cols; j++) {
                dest->data[i * dest->cols + j] = expf(a->data[i * a->cols + j] - argmax);
                argsum += dest->data[i * dest->cols + j];
            }
            
            float recip = 1.0f / argsum;
            for(size_t j = 0; j < a->cols; j++) {
                dest->data[i * dest->cols + j] *= recip;
            }
        }
    } else if(axis == 1) {
        float* maxes = new float[a->cols];
        float* sums = new float[a->cols];

        for (size_t j = 0; j < a->cols; ++j) {
            maxes[j] = a->data[j];
            sums[j] = 0.0f;
        }

        for(size_t i = 0; i < a->rows; i++) {
            for(size_t j = 0; j < a->cols; j++) {
                maxes[j] = fmaxf(maxes[j], a->data[i * a->cols + j]);
            }
        }

        for(size_t i = 0; i < a->rows; i++) {
            for(size_t j = 0; j < a->cols; j++) {
                dest->data[i * dest->cols + j] = expf(a->data[i * a->cols + j] - maxes[j]);
                sums[j] += dest->data[i * dest->cols + j];
            }
        }
        
        for (size_t j = 0; j < a->cols; ++j) {
            sums[j] = 1.0f / sums[j];
        }
        
        for(size_t i = 0; i < a->rows; i++) {
            for(size_t j = 0; j < a->cols; j++) {
                dest->data[i * dest->cols + j] *= sums[j];
            }
        }

        delete[] maxes;
        delete[] sums;
    }
    

    return 1;
}

int Activations::silu(matrix *dest, const matrix *a) {
    if(dest == NULL || a == NULL || dest->data == NULL || a->data == NULL) {throw std::invalid_argument("[matrix.silu] invalid arguments.");}
    if(dest->cols != a->cols || dest->rows != a->rows) {throw std::invalid_argument("[matrix.silu] invalid params.");}

    for(size_t i = 0; i < dest->rows; i++) {
        for(size_t j = 0; j < dest->cols; j++) {
            dest->data[i * dest->cols + j] = a->data[i * dest->cols + j] / (1 + std::exp(-a->data[i * dest->cols + j]));
        }
    }

    return 1;
}

int Activations::gelu(matrix* dest, const matrix* a) {
    if(a == NULL || a->data == NULL || dest == NULL || dest->data == NULL) {throw std::invalid_argument("[matrix.gelu] invalid arguments.");}
    if(dest->rows != a->rows || dest->cols != a->cols) {throw std::invalid_argument("[matrix.gelu] invalid dimensions.");}

    const float SQRT_OVER_2PI = 0.7978845608028654f;
    for(size_t i = 0; i < dest->rows; i++) {
        for(size_t j = 0; j < dest->cols; j++) {
            float x = a->data[i * dest->cols + j];
            float inner = SQRT_OVER_2PI * (x + 0.044715f * x * x * x);
            float gate = 0.5f * (1.0f + std::tanhf(inner));
            dest->data[i * dest->cols + j] = x * gate;
        }
    }

    return 1;
}

