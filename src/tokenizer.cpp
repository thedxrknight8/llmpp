#include "tokenizer.hpp"
#include "tiktoken.hpp"

std::shared_ptr<tiktoken::Encoding> Tokenizer::register_gpt2() {
    tiktoken::EncodingDefinition def;

    setenv("TIKTOKEN_NO_JIT", "1", 1);

    def.name = "r50k_base";
    def.pat_str = R"('(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s)";
    def.mergeable_ranks = tiktoken::load_tiktoken_bpe_from_file(
        "weights/r50k_base.tiktoken"
    );
    def.special_tokens = {{"<|endoftext|>", 50256}};
    def.explicit_n_vocab = 50257;

    tiktoken::register_encoding(def);
    return tiktoken::get_encoding(def.name);
}