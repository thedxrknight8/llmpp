#include "mlp.hpp"
#include "activations.hpp"
#include "matrix.hpp"
#include <stdexcept>

int MLP::forward(matrix* x, matrix* o) {
    if(x == NULL || x->data == NULL || o == NULL || o->data == NULL) {throw std::invalid_argument("[MLP.forward] invalid arguments.\n");}
    if(o->rows != x->rows || o->cols != x->cols || x->rows == input_dim || x->cols > 0) {throw std::runtime_error("[MLP.forward] invalid dimensions.\n");}

    matrix fc1_result = {};
    matrix_init(&fc1_result, this->upsample_dim, x->cols); // output out of `fc11 should be UPSAMPLE x BATCH_SIZE

    matrix gelu_result = {};
    matrix_init(&gelu_result, this->upsample_dim, x->cols);

    this->fc1.forward(x, &fc1_result); // upsample ((this->input_dim, BATCH_SIZE) -> (this->upsample_dim, BATCH_SIZE))
    Activations::gelu(&gelu_result, &fc1_result); // apply activation (no dimension change)
    this->fc2.forward(&gelu_result, o); // downsample back to token space ((this->upsample_dim, BATCH_SIZE) -> (this->input_dim, BATCH_SIZE))

    matrix_destroy(&fc1_result);
    matrix_destroy(&gelu_result);

    return 1;
}