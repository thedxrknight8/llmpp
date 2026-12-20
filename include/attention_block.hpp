#pragma once

#include "matrix.hpp"
#include "linear.hpp"

class Attention {
    private:
        Linear c_attn;
        Linear c_proj;

        int embedding_size;
        int upsample_embedding_size;
        int head_size;
    
    public:
        Attention(const Loader& loader, const std::string& prefix);
        ~Attention() = default;
        int forward(matrix* src, matrix* o);
        int head_attention(matrix* o, matrix* q_selection, matrix* k_selection, matrix* v_selection);

        int in_dim() const {return this->embedding_size;}
        int upsample_size() const {return this->upsample_embedding_size;}

        Attention(const Attention&) = delete;
        Attention& operator=(const Attention&) = delete;
};