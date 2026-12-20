#pragma once

#include <stdlib.h>
#include <string>
#include <vector>
#include "matrix.hpp"
#include "weight_loader.hpp"

// it would just be having a index into a table 
// in this case, whenever you load in a matrix, you just grab the embedding size (768) * 4 next bytes
// matrices would be organized like E_SIZE bytes, then another E_SIZE bytes, repeating for the amount of samples there are 

// so what we can do is have a singular embeddings matrix that is size ROWS x E_SIZE, and then load those weights 
// you don't have bias, just weights, it is literally just like loading the weights

class Embedding {
    private:
        matrix weights{};

        size_t tokens;
        size_t embedding_size;
    public:
        Embedding(const Loader& loader, const std::string& prefix);
        ~Embedding();
        int get(size_t index, matrix* o); 
        int get(std::vector<size_t> ids, matrix* o);

        int dim() {return this->embedding_size;}

        int greedy_decoding(matrix* src);

        Embedding(const Embedding&) = delete;
        Embedding& operator=(const Embedding&) = delete;
};