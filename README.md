# llmpp

GPT-2 (124M) inference written from scratch in C++17, running on the CPU. The matrix operations, layers and weight loading are implemented here without a tensor or BLAS library.

## What is implemented

- Memory-mapped `safetensors` loader
- Token and position embeddings
- 12 transformer blocks: LayerNorm, 12-head causal self-attention, GELU MLP, residual connections
- Tiled matrix multiplication
- Greedy decoding
- Timing for prefill, time to first token (TTFT) and time between tokens (TBT)

Tokenization uses [tiktoken.cpp](https://github.com/KolosalAI/tiktoken.cpp), included as a submodule.

## Build and run

Requires a C++17 compiler, `make` and `curl`. On macOS with Homebrew:

```sh
brew install nlohmann-json pcre2 utf8cpp

git clone --recurse-submodules https://github.com/thedxrknight8/llmpp.git
cd llmpp
make run
```

The first `make run` downloads the GPT-2 weights (about 550 MB) from Hugging Face. Run the binary from the repository root, because it loads files from `weights/` by relative path.

The prompt and `MAX_TOKENS` are constants in [`src/main.cpp`](src/main.cpp).

## Layout

| Path | Contents |
| --- | --- |
| `src/main.cpp` | Generation loop and timing |
| `src/engine.cpp` | Full forward pass |
| `src/block.cpp`, `src/attention_block.cpp`, `src/mlp.cpp` | Transformer block |
| `src/matrix.cpp` | Matrix operations, including tiled multiplication |
| `src/weight_loader.cpp` | `safetensors` parsing |
| `include/` | Headers |
| `weights/` | Tokenizer vocabulary; model weights are downloaded here |

## Current limitations

- Single-threaded, with no explicit SIMD
- No KV cache, so each new token recomputes the whole sequence
- Greedy decoding only
- Model shape is fixed to GPT-2 124M
- Tested on Apple Silicon macOS only

## License

[MIT](LICENSE)
