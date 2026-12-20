#include "embeddings.hpp"
#include "matrix.hpp"
#include "weight_loader.hpp"
#include <cstring>
#include <stdexcept>

Embedding::Embedding(const Loader& loader, const std::string& prefix) {
    tensor_info embedding_info = loader.get(prefix + ".weight");
    
    if(embedding_info.shape.size() != 2 || embedding_info.nbytes != embedding_info.shape[0] * embedding_info.shape[1] * sizeof(float)) {
        throw std::runtime_error("[Embedding] error with tensor_info shape for embedding.");
    }

    // once you grab the data, mark instance variables
    this->tokens = embedding_info.shape[0];
    this->embedding_size = embedding_info.shape[1]; 

    matrix_init(&this->weights, this->tokens, this->embedding_size);
    std::memcpy(this->weights.data, embedding_info.start_mem_addr, embedding_info.nbytes);
}

Embedding::~Embedding() {
    matrix_destroy(&this->weights);
}

int Embedding::get(size_t index, matrix* o) {
    if(index < 0 || index >= this->tokens || o == NULL || o->data == NULL) {throw std::invalid_argument("[Embedding.get (index)] invalid dimensions or arguments.");}
    if(o->cols != this->embedding_size) {throw std::invalid_argument("[Embedding.get (index)] dimensions mismatch.");}

    std::memcpy(o->data, this->weights.data + index * this->embedding_size, this->embedding_size * sizeof(float));
    return 1;
}

int Embedding::get(std::vector<size_t> ids, matrix* o) {
    if(ids.size() < 1 || o == NULL || o->data == NULL) {throw std::invalid_argument("[Embedding.get (ids)] invalid dimensions or arguments.");}
    if(ids.size() != o->rows || o->cols != this->embedding_size) {throw std::invalid_argument("[Embedding.get (ids)] dimensions mismatch.");}

    for(auto& id: ids) {
        if(id >= this->tokens) {
            throw std::invalid_argument("[Embedding.get (index)] token id exceeded range.");
        }
    }

    for(size_t i = 0; i < ids.size(); i++) {
        std::memcpy(o->data + i * this->embedding_size, this->weights.data + ids[i] * this->embedding_size, this->embedding_size * sizeof(float));
    }

    return 1;
}

int Embedding::greedy_decoding(matrix* src) {
    // get the last token and then, multiply the last token [1, 768]
    // by the tranpose of the weight matrix [768, 50257] -> [1, 50257]
    // then, you can just pick the highest value and return that index
    if(src == NULL || src->data == NULL || src->cols != this->embedding_size) {throw std::invalid_argument("[Embedding.greedy_decoding] invalid arguments.");}

    matrix last_token = {
        1,
        this->embedding_size, 
        src->data + (src->rows - 1) * src->cols
    };

    matrix token_projections{};
    matrix transposed_weights{};
    matrix_init(&token_projections, 1, this->tokens);
    matrix_init(&transposed_weights, this->embedding_size, this->tokens);
    matrix_fill_zeroes(&token_projections);
    matrix_fill_zeroes(&transposed_weights);

    transpose(&transposed_weights, &weights);
    matmul_tiled(&token_projections, &last_token, &transposed_weights, 32);

    int best_index = -1;
    float best_score = -INFINITY;

    for(int logit_idx = 0; logit_idx < this->tokens; logit_idx++) {
        if(best_score < token_projections.data[logit_idx]) {
            best_index = logit_idx;
            best_score = token_projections.data[logit_idx];
        }
    }

    matrix_destroy(&token_projections);
    matrix_destroy(&transposed_weights);

    return best_index;
}