#pragma once

#include "tiktoken.hpp"
#include <memory>

class Tokenizer {
    public:
        std::shared_ptr<tiktoken::Encoding> register_gpt2();
};