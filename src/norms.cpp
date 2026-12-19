#include "norms.hpp"
#include <cmath>
#include <stdexcept>

LayerNorm::LayerNorm(const Loader& loader, const std::string& prefix, const float eps) {
    tensor_info ln_info_gamma = loader.get(prefix + ".weight");
    tensor_info ln_info_beta = loader.get(prefix + ".bias");

    if(ln_info_gamma.shape.size() != 1 || ln_info_gamma.nbytes != ln_info_gamma.shape[0] * sizeof(float)) {
        throw std::runtime_error("[LayerNorm] invalid gamma for LayerNorm");
    }

    if(ln_info_gamma.shape.size() != 1 || ln_info_beta.shape[0] != ln_info_gamma.shape[0] || ln_info_beta.nbytes != ln_info_beta.shape[0] * sizeof(float)) {
        throw std::runtime_error("[LayerNorm] invalid beta for LayerNorm");
    }

    this->eps = eps;
    this->feature_size = ln_info_gamma.shape[0];

    matrix_init(&this->gamma, 1, ln_info_gamma.shape[0]);
    matrix_init(&this->beta, 1, ln_info_gamma.shape[0]);

    std::memcpy(this->gamma.data, ln_info_gamma.start_mem_addr, ln_info_gamma.nbytes);
    std::memcpy(this->beta.data, ln_info_beta.start_mem_addr, ln_info_beta.nbytes);
}

LayerNorm::~LayerNorm() {
    matrix_destroy(&this->gamma);
    matrix_destroy(&this->beta);
}

int LayerNorm::apply(matrix* src, matrix* o) {
    if(src == NULL || src->data == NULL || o == NULL || o->data == NULL) {throw std::invalid_argument("[LayerNorm.apply] invalid arguments.");}
    if(src->rows != o->rows || src->cols != o->cols || src->cols != this->feature_size) {throw std::invalid_argument("[LayerNorm.apply] invalid params.");}

    for(size_t i = 0; i < src->rows; i++) {
        float mean = 0.0f;
        for(size_t j = 0; j < src->cols; j++) {
            mean += src->data[i * src->cols + j];
        }

        mean /= src->cols;

        float variance = 0.0f;
        for(size_t j = 0; j < o->cols; j++) {
            o->data[i * o->cols + j] = src->data[i * src->cols + j] - mean;
            variance += std::pow(src->data[i * src->cols + j] - mean, 2);
        }

        variance /= src->cols;
        
        for(size_t j = 0; j < o->cols; j++) {
            o->data[i * o->cols + j] /= std::sqrt(variance + eps);
            o->data[i * o->cols + j] = this->gamma.data[j] * o->data[i * o->cols + j] + this->beta.data[j];
        }
    }

    return 1;
}