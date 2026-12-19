#pragma once

#include "matrix.hpp"
#include "weight_loader.hpp"

class LayerNorm {
    private:
        matrix gamma;
        matrix beta;
        float eps;
    
        int feature_size;
    public:
        LayerNorm(const Loader& loader, const std::string& prefix, const float eps = 1e-5);
        ~LayerNorm();
        int apply(matrix* src, matrix* o);

};

class RMSNorm {

};