#include "block.hpp"
#include "norms.hpp"

Block::Block(const Loader& loader, const std::string& prefix) :
        attention_block(loader, prefix + ".attn"),
        ln1(loader, prefix + ".ln_1"),
        ln2(loader, prefix + ".ln_2"),
        mlp(loader, prefix + ".mlp") 
    {
        
    }

int Block::forward(matrix* src, matrix* o) {
    if(src == NULL || src->data == NULL || o == NULL || o->data == NULL || src->rows != o->rows || src->cols != o->cols) {throw std::invalid_argument("[Block.forward] invalid arguments.");}
    // call ln1 first on the input
    // then attention
    // and add back the result to x
    // then call ln2 on the result
    // then the MLP 
    // and add back the result to x

    matrix post_ln1{};
    matrix_init(&post_ln1, src->rows, src->cols);

    this->ln1.apply(src, &post_ln1);

    matrix post_attention{};
    matrix_init(&post_attention, src->rows, src->cols);

    this->attention_block.forward(&post_ln1, &post_attention);

    matrix residual_attention{};
    matrix_init(&residual_attention, src->rows, src->cols);

    matrix_add_ij(&residual_attention, src, &post_attention);

    matrix post_ln2{};
    matrix_init(&post_ln2, src->rows, src->cols);

    this->ln2.apply(&residual_attention, &post_ln2);

    matrix post_mlp{};
    matrix_init(&post_mlp, src->rows, src->cols);

    this->mlp.forward(&post_ln2, &post_mlp);

    matrix_add_ij(o, &residual_attention, &post_mlp);

    matrix_destroy(&post_ln1);
    matrix_destroy(&post_attention);
    matrix_destroy(&residual_attention);
    matrix_destroy(&post_ln2);
    matrix_destroy(&post_mlp);

    return 1;
}