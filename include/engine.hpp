#pragma once
#include "matrix.hpp"
#include "weight_loader.hpp"

class Engine {
    public:
        Engine();
        ~Engine();
        int forward(Loader* loader, const std::string& weight_path, matrix* input);
};