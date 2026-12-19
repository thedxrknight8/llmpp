#include "embeddings.hpp"
#include "matrix.hpp"
#include "mlp.hpp"
#include "norms.hpp"
#include "weight_loader.hpp"
#include <cstdio>
#include <ctime>
#include <time.h>
#include <stdexcept>
#include "attention_block.hpp"

const int SEQ_LENGTH = 2;

int main(void) {

    Loader loader("weights/model.safetensors");

    matrix token_embedding{};
    matrix_init(&token_embedding, SEQ_LENGTH, 768);

    Embedding token_embeddings(loader, "wte");
    Embedding positional_embeddings(loader, "wpe");

    std::vector<size_t> token_ids = {0, 1};
    token_embeddings.get(token_ids, &token_embedding);

    matrix post_ln{};
    matrix_init(&post_ln, SEQ_LENGTH, 768);
    
    LayerNorm ln1(loader, "h.0.ln_1");
    ln1.apply(&token_embedding, &post_ln);

    matrix attention{};
    matrix_init(&attention, SEQ_LENGTH, 768);

    Attention attention_block{loader, "h.0.attn"};
    attention_block.forward(&post_ln, &attention);

    print_matrix(&attention);

    matrix_destroy(&attention);
    matrix_destroy(&post_ln);
    matrix_destroy(&token_embedding);

    return 0;
}