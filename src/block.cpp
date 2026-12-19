#include "block.hpp"
#include <cmath>

Block::Block(const Loader& loader, const std::string& prefix) :
    attention_block(loader, prefix + ".attn"),
    ln1(loader, prefix + ".ln_1"),
    ln2(loader, prefix + ".ln_2"),
    mlp(loader, prefix + ".mlp") {
    }

int Block::forward(matrix* src, matrix* o) {
    
}