#include "embeddings.hpp"
#include "matrix.hpp"
#include "norms.hpp"
#include "tiktoken.hpp"
#include "weight_loader.hpp"
#include <cstdio>
#include <ctime>
#include <numeric>
#include <time.h>
#include <string>
#include "block.hpp"
#include "tokenizer.hpp"

const int NUM_HEADS = 12;

int main(void) {
    Tokenizer tokenizer{};
    auto enc = tokenizer.register_gpt2();

    Loader loader("weights/model.safetensors");
    Embedding token_embeddings(loader, "wte");
    Embedding positional_embeddings(loader, "wpe");
    LayerNorm ln_f(loader, "ln_f");

    auto tokens = enc->encode("Don't start this with a space (token 198).");
    std::vector<size_t> token_ids(tokens.begin(), tokens.end());

    std::vector<size_t> position_ids(token_ids.size());
    std::iota(position_ids.begin(), position_ids.end(), 0);

    int seq_length = token_ids.size();
    
    int embedding_dim = token_embeddings.dim();
    
    matrix tok_emb{};
    matrix pos_emb{};

    matrix_init(&tok_emb, seq_length, embedding_dim);
    matrix_init(&pos_emb, seq_length, embedding_dim);

    token_embeddings.get(token_ids, &tok_emb);
    positional_embeddings.get(position_ids, &pos_emb);

    matrix src{};
    matrix_init(&src, seq_length, embedding_dim);

    matrix_add_ij(&src, &tok_emb, &pos_emb);

    for(int i = 0; i < NUM_HEADS; i++) {
        matrix output{};
        matrix_init(&output, seq_length, embedding_dim);

        Block block(loader, "h." + std::to_string(i));
        block.forward(&src, &output);
        matrix_set_data(&src, output.data, output.rows * output.cols);
        matrix_destroy(&output);
    }

    matrix post_norm{};
    matrix_init(&post_norm, seq_length, embedding_dim);

    ln_f.apply(&src, &post_norm);

    int index = token_embeddings.greedy_decoding(&post_norm);

    tokens.push_back(index);
    for(auto i: tokens) {
        printf("%d\n", i);
    }

    matrix_destroy(&src);
    matrix_destroy(&post_norm);
    matrix_destroy(&tok_emb);
    matrix_destroy(&pos_emb);

    return 0;
}