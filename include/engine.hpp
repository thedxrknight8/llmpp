#pragma once

#include "_tiktoken.hpp"
#include "block.hpp"
#include "embeddings.hpp"
#include <memory.h>
#include "norms.hpp"
#include "tiktoken.hpp"
#include "tokenizer.hpp"
#include "weight_loader.hpp"

class Engine {
    private:
        Tokenizer tokenizer;
        Embedding token_embeddings;
        Embedding positional_embeddings;
        std::vector<Block*> blocks;
        LayerNorm ln_f;

        std::shared_ptr<tiktoken::Encoding> enc;

        int embedding_size;
        int num_blocks;
    public:
        Engine(const Loader& loader, const std::string& prefix);
        ~Engine();
        int forward(std::vector<tiktoken::Rank>& tokens, const int num_heads);
        
        Engine(const Engine&) = delete;
        Engine& operator=(const Engine&) = delete;
        Tokenizer get() {return this->tokenizer;}
};