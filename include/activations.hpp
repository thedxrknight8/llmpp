#pragma once
#include <matrix.hpp>

enum class ActivationType {
    Softmax, 
    Silu
};

namespace Activations {
    int softmax(matrix* dest, const matrix* a, int axis);
    int silu(matrix *dest, const matrix *a);

    inline int apply_activation(ActivationType type, matrix* dest, const matrix* a, int axis = -1) {
        switch(type) {
            case ActivationType::Silu:
                return silu(dest, a);
            case ActivationType::Softmax:
                return softmax(dest, a, axis);
        }
        return -1;
    }
}
