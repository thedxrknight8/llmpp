#pragma once
#include <matrix.hpp>

enum class ActivationType {
    Softmax, 
    Silu
};

namespace Activations {
    int softmax(matrix* dest, const matrix* a, int axis);
    int silu(matrix *dest, const matrix *a);
    int gelu(matrix* dest, const matrix* a);
}
