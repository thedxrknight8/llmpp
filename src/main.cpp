#include "engine.hpp"
#include "weight_loader.hpp"
#include <cstdio>
#include <chrono>
#include <string>

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
using Seconds = std::chrono::duration<double>;

const int NUM_HEADS = 12;
const int EOS_TOKEN = 50256;
const int MAX_TOKENS = 50;

int main(void) {
    Loader loader("weights/model.safetensors");
    Engine engine(loader, "");

    auto tokenizer = engine.get();
    auto enc = tokenizer.register_gpt2();

    std::string prompt = "What are large-language models?";
    int last_token = 0;

    TimePoint end;
    TimePoint request_start;
    TimePoint token_time;
    TimePoint first_token_time;
    TimePoint last_token_time;
    TimePoint prefill_time;

    double PREFILL = 0.0f;
    double TTFT = 0.0f;
    double TBT = 0.0f;
    bool first_token = 1;
    int generated = 0;
    
    request_start = Clock::now();
    auto tokens = enc->encode(prompt);

    printf("Prompt: %s", prompt.c_str());
    prefill_time = Clock::now();
    for(int i = 0; i < MAX_TOKENS; i++) {
        // you only want to print the last token that was spit out
        last_token = engine.forward(tokens, 12);
        if(first_token) {
            end = Clock::now();
            PREFILL = Seconds(end - prefill_time).count();
        }
        
        if(last_token == EOS_TOKEN) {
            break;
        }

        generated += 1;

        tokens.push_back(last_token);
        token_time = Clock::now();
        if(first_token) {
            first_token = 0;
            first_token_time = token_time;
            TTFT = Seconds(token_time - request_start).count();
        } 

        last_token_time = token_time;
    
        printf("%s", enc->decode({tokens.back()}).c_str());
        fflush(stdout);
    }
    
    printf("\n\nElapsed Prefill Time (sec): %f\n", PREFILL);
    printf("TTFT (sec): %f\n", TTFT);
    if(generated > 1) {
        TBT = Seconds(last_token_time - first_token_time).count();
        printf("TBT (sec): %f", TBT / (generated - 1));
    } else {
        printf("TBT (sec): N/A");
    }
    

    return 0;
}