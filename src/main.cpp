#include "engine.hpp"
#include "tiktoken.hpp"
#include "weight_loader.hpp"
#include <cstdio>
#include <ctime>
#include <time.h>
#include <string>

const int NUM_HEADS = 12;
const int EOS_TOKEN = 50256;
const int MAX_TOKENS = 50;

int main(void) {
    Loader loader("weights/model.safetensors");
    Engine engine(loader, "");

    auto tokenizer = engine.get();
    auto enc = tokenizer.register_gpt2();

    std::string prompt = "Hey GPT!";
    int last_token = 0;

    printf("Prompt: %s\n", prompt.c_str());
    auto tokens = enc->encode(prompt);

    for(int i = 0; i < MAX_TOKENS; i++) {
        // you only want to print the last token that was spit out
        last_token = engine.forward(tokens, 12);
        if(last_token == EOS_TOKEN) {
            break;
        }

        tokens.push_back(last_token);
        printf("%s", enc->decode({tokens.back()}).c_str());
        fflush(stdout);
    }

    return 0;
}