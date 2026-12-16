#include "mlp.hpp"
#include "activations.hpp"
#include "matrix.hpp"
#include <stdexcept>

MLP::MLP(const Loader& loader, const std::string& prefix):
    fc1(loader, prefix + ".c_fc"),
    fc2(loader, prefix + ".c_proj") {
        if(fc1.out_dim() != fc2.in_dim() || fc2.out_dim() != fc1.in_dim()) {
            throw std::invalid_argument("[MLP] fc1/fc2 shapes don't chain for " + prefix);
        }
        this->input_dim = fc1.in_dim();
        this->upsample_dim = fc2.in_dim();
}

int MLP::forward(matrix* x, matrix* o) {
    if(x == NULL || x->data == NULL || o == NULL || o->data == NULL) {throw std::invalid_argument("[MLP.forward] invalid arguments.\n");}
    if(o->rows != x->rows || o->cols != x->cols || x->cols != this->input_dim || x->cols <= 0 || x->rows <= 0) {throw std::runtime_error("[MLP.forward] invalid dimensions.\n");}

    matrix fc1_result = {};
    matrix_init(&fc1_result, x->rows, this->upsample_dim); // output out of `fc1` should be BATCH_SIZE x UPSAMPLE_DIM

    matrix gelu_result = {};
    matrix_init(&gelu_result, x->rows, this->upsample_dim);

    this->fc1.forward(x, &fc1_result); // upsample ((BATCH_SIZE, this->input_dim) -> (BATCH_SIZE, this->output_dim))
    Activations::gelu(&gelu_result, &fc1_result); // apply activation (no dimension change)
    this->fc2.forward(&gelu_result, o); // downsample back to token space ((BATCH_SIZE, this->upsample_dim) -> (BATCH_SIZE, this->input_dim))

    matrix_destroy(&fc1_result);
    matrix_destroy(&gelu_result);

    return 1;
}