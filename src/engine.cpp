#include "engine.hpp"
#include "_tiktoken.hpp"
#include "block.hpp"
#include "norms.hpp"
#include <numeric>
#include <vector>


Engine::Engine(const Loader& loader, const std::string& prefix) :
    tokenizer(),
    token_embeddings(loader, "wte"),
    positional_embeddings(loader, "wpe"),
    ln_f(loader, "ln_f")
{
    this->embedding_size = token_embeddings.dim();
    this->num_blocks = 12;

    for(int i = 0; i < 12; i++) {
        this->blocks.push_back(new Block(loader, "h." + std::to_string(i)));
    }
}

int Engine::forward(std::vector<tiktoken::Rank>& tokens, const int num_heads = 12) {
    // auto enc = tokenizer.register_gpt2();
    // this->enc = enc;
    std::vector<size_t> token_ids(tokens.begin(), tokens.end());
    std::vector<size_t> position_ids(token_ids.size());
    std::iota(position_ids.begin(), position_ids.end(), 0);
    int seq_length = token_ids.size();

    matrix tok_emb{};
    matrix pos_emb{};

    matrix_init(&tok_emb, seq_length, this->embedding_size);
    matrix_init(&pos_emb, seq_length, this->embedding_size);

    token_embeddings.get(token_ids, &tok_emb);
    positional_embeddings.get(position_ids, &pos_emb);

    matrix src{};
    matrix_init(&src, seq_length, this->embedding_size);

    matrix_add_ij(&src, &tok_emb, &pos_emb);

    for(int i = 0; i < this->num_blocks; i++) {
        matrix output{};
        matrix_init(&output, seq_length, this->embedding_size);

        this->blocks.at(i)->forward(&src, &output);
        matrix_set_data(&src, output.data, output.rows * output.cols);
        matrix_destroy(&output);
    }

    matrix post_norm{};
    matrix_init(&post_norm, seq_length, this->embedding_size);

    ln_f.apply(&src, &post_norm);

    int index = token_embeddings.greedy_decoding(&post_norm);

    matrix_destroy(&src);
    matrix_destroy(&post_norm);
    matrix_destroy(&tok_emb);
    matrix_destroy(&pos_emb);

    return index;
}

Engine::~Engine() {
    for(int i = 0; i < this->num_blocks; i++) {
        delete this->blocks[i];
    }
}