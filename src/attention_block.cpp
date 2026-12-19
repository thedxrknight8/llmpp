#include "attention_block.hpp"
#include "activations.hpp"
#include "matrix.hpp"
#include <stdexcept>
#include <cmath>

Attention::Attention(const Loader& loader, const std::string& prefix):
    c_attn(loader, prefix + ".c_attn"),
    c_proj(loader, prefix + ".c_proj") {
        this->embedding_size = c_attn.in_dim();
        this->upsample_embedding_size = c_attn.out_dim();
        this->head_size = 12;
    }

int Attention::forward(matrix* src, matrix* o) {
    if(o == NULL || o->data == NULL || src == NULL || src->data == NULL) {throw std::invalid_argument("[Attention.forward] invalid arguments.");}
    if(o->rows != src->rows || o->cols != src->cols || o->cols != this->embedding_size || src->cols != this->embedding_size) {throw std::invalid_argument("[Attention.forward] invalid dimensions.");}

    int num_tokens = o->rows;
    matrix fused_attn{};
    matrix_init(&fused_attn, num_tokens, this->upsample_embedding_size);

    this->c_attn.forward(src, &fused_attn); // this gets you the [T, 2304]; now you must split into 3 768's
    
    matrix q{}, k{}, v{};
    matrix_init(&q, num_tokens, this->embedding_size);
    matrix_init(&k, num_tokens, this->embedding_size);
    matrix_init(&v, num_tokens, this->embedding_size);
    
    for(int t = 0; t < num_tokens; t++) {
        std::memcpy(q.data + t * this->embedding_size, fused_attn.data + t * this->upsample_embedding_size, this->embedding_size * sizeof(float));
        std::memcpy(k.data + t * this->embedding_size, fused_attn.data + t * this->upsample_embedding_size + this->embedding_size, this->embedding_size * sizeof(float));
        std::memcpy(v.data + t * this->embedding_size, fused_attn.data + t * this->upsample_embedding_size +  2 * this->embedding_size, this->embedding_size * sizeof(float));
    }
    
    // iterate over head_count times
    // each iteration, call head_attention with three arguments and the output argument
    // q_selecton, v_selection, and k_selection and then the output matrix which should be [T, 64]
    // for the concatenation of all outputs, we can have a marker indicating the start of the partition
    // then run that through the c_proj
    
    int head_dim = this->embedding_size / this->head_size;

    matrix attention_output{};
    matrix_init(&attention_output, num_tokens, this->embedding_size);

    for(int partition = 0; partition < this->head_size; partition++) {
        matrix q_selection{}, v_selection{}, k_selection{};
        matrix_init(&q_selection, num_tokens, head_dim);
        matrix_init(&v_selection, num_tokens, head_dim);
        matrix_init(&k_selection, num_tokens, head_dim);

        for(int t = 0; t < num_tokens; t++) {
            std::memcpy(q_selection.data + t * head_dim, q.data + t * q.cols + partition * head_dim, sizeof(float) * head_dim);
            std::memcpy(k_selection.data + t * head_dim, k.data + t * k.cols + partition * head_dim, sizeof(float) * head_dim);
            std::memcpy(v_selection.data + t * head_dim, v.data + t * v.cols + partition * head_dim, sizeof(float) * head_dim);
        }

        matrix h_o{};
        matrix_init(&h_o, num_tokens, head_dim);

        Attention::head_attention(&h_o, &q_selection, &k_selection, &v_selection); // this gets you [T, 64] out; you need to put this for each token into that partition's spot
        for(int t = 0; t < num_tokens; t++) {
            std::memcpy(attention_output.data + t * this->embedding_size + partition * head_dim, h_o.data + t * head_dim, head_dim * sizeof(float));
        }

        matrix_destroy(&q_selection);
        matrix_destroy(&k_selection);
        matrix_destroy(&v_selection);
        matrix_destroy(&h_o);
    }

    c_proj.forward(&attention_output, o);

    matrix_destroy(&fused_attn);
    matrix_destroy(&q);
    matrix_destroy(&k);
    matrix_destroy(&v);
    matrix_destroy(&attention_output);
    
    return 1;
}

int Attention::head_attention(matrix* o, matrix* q_selection, matrix* k_selection, matrix* v_selection) {
    // find QK_T -> this gives a [T, T] table with correlations between Q and K for the head for each token
    // then divide each element by sqrt(head_dim)
    // then mask everything where the column is greater than the row (set to -inf)
    // then perform softmax row-wise
    // then multiply the [T, T] by V which is [T, 64] -> [T, 64]
    if(o == NULL || o->data == NULL || q_selection == NULL || q_selection->data == NULL || k_selection == NULL || k_selection->data == NULL || v_selection == NULL || v_selection->data == NULL) {throw std::invalid_argument("[Attention.head_attention] invalid arguments.");}
    if(o->rows != q_selection->rows || o->rows != k_selection->rows || o->rows != v_selection->rows || o->cols != q_selection->cols || o->cols != k_selection->cols || o->cols != v_selection->cols) {throw std::invalid_argument("[Attention.head_attention] invalid dimensions.");}

    matrix k_transpose{};
    matrix_init(&k_transpose, k_selection->cols, k_selection->rows);
    transpose(&k_transpose, k_selection);

    matrix t_by_t{};
    matrix_init(&t_by_t, o->rows, o->rows);
    matrix_fill_zeroes(&t_by_t);
    
    matmul_tiled(&t_by_t, q_selection, &k_transpose, 32);
    
    for(size_t r = 0; r < t_by_t.rows; r++) {
        for(size_t c = 0; c < t_by_t.cols; c++) {
            if(c > r) {
                t_by_t.data[r * t_by_t.cols + c] = -INFINITY;
            } else {
                t_by_t.data[r * t_by_t.cols + c] /= sqrtf(q_selection->cols);
            }
        }
    }

    matrix post_softmax{};
    matrix_init(&post_softmax, t_by_t.rows, t_by_t.cols);

    Activations::softmax(&post_softmax, &t_by_t, 0);

    matrix_fill_zeroes(o);
    matmul_tiled(o, &post_softmax, v_selection, 32);
    
    matrix_destroy(&post_softmax);
    matrix_destroy(&t_by_t);
    matrix_destroy(&k_transpose);

    return 1;
}