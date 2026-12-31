CXX      ?= c++
CXXFLAGS ?= -O3
BREW     := $(shell brew --prefix 2>/dev/null || echo /usr/local)

CPPFLAGS += -Iinclude -Ithird_party/tiktoken/src -I$(BREW)/include -I$(BREW)/include/utf8cpp
LDFLAGS  += -L$(BREW)/lib
LDLIBS   += -lpcre2-8

BIN  := inference_engine
SRCS := $(wildcard src/*.cpp)
HDRS := $(wildcard include/*.hpp)

$(BIN): $(SRCS) $(HDRS)
	$(CXX) -std=c++17 $(CPPFLAGS) $(CXXFLAGS) $(SRCS) $(LDFLAGS) $(LDLIBS) -o $@

weights/model.safetensors:
	curl -L --fail -o $@.part https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
	mv $@.part $@

.PHONY: weights run clean

weights: weights/model.safetensors

run: $(BIN) weights
	./$(BIN)

clean:
	rm -f $(BIN)
