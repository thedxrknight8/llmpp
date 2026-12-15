#pragma once

#include <stdlib.h>

typedef struct matrix {
    size_t rows;
    size_t cols;
    float* data;
} matrix;

int matrix_init(matrix* src, int rows, int cols);
int matrix_fill_random(matrix* src, float lo = 0.0f, float hi = 1.0f);
int matrix_fill_zeroes(matrix* src);
int matrix_set_data(matrix* src, float* data, size_t data_size);
int matrix_destroy(matrix* src);
void print_matrix(const matrix* src);
int matrix_compare(const matrix* lhs, const matrix* rhs);

int matrix_add_ij(matrix* dest, const matrix* a, const matrix* b);

int matmul_ikj(matrix* dest, const matrix *a, const matrix *b);
int matmul_tiled(matrix* dest, const matrix *a, const matrix *b, int T);
int matvec(matrix *dest, const matrix *a, const matrix *b);

int transpose(matrix* dest, const matrix* src);