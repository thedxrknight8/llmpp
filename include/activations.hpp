#pragma once
#include <matrix.hpp>

namespace Activations {
    int softmax(matrix* dest, const matrix* a, int axis);
    int silu(matrix *dest, const matrix *a);
    int gelu(matrix* dest, const matrix* a);
}
