#pragma once

#include "matrix.hpp"
#include "mlp.hpp"
#include "attention_block.hpp"
#include "norms.hpp"
#include "weight_loader.hpp"

class Block {
    private:
        Attention attention_block;
        LayerNorm ln1;
        LayerNorm ln2;
        MLP mlp;
    public:
        Block(const Loader& loader, const std::string& prefix);
        ~Block() = default;
        int forward(matrix* src, matrix* o);

        Block(const Block&) = delete;
        Block& operator=(const Block&) = delete;
};