#include "embeddings.hpp"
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
    if(index < 0 || index >= this->tokens || o == NULL || o->data == NULL) {throw std::invalid_argument("[Embedding.get] invalid dimensions or arguments.");}
    if(o->cols != this->embedding_size) {throw std::invalid_argument("[Embedding.get] dimensions mismatch.");}

    std::memcpy(o->data, this->weights.data + index * this->embedding_size, this->embedding_size * sizeof(float));
    return 1;
}