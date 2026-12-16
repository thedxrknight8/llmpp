#include "matrix.hpp"
#include "mlp.hpp"
#include "weight_loader.hpp"
#include <cstdio>
#include <ctime>
#include <time.h>
#include <stdexcept>

const int SEQ_LENGTH = 1024;

int main(void) {

    clock_t start, end;

    Loader loader("weights/model.safetensors");

    MLP mlp(loader, "h.0.mlp");

    matrix i{};
    matrix o{};
    matrix_init(&i, SEQ_LENGTH, 768);
    matrix_fill_random(&i);
    matrix_init(&o, SEQ_LENGTH, 768);
    matrix_fill_zeroes(&o);
    start = clock();
    mlp.forward(&i, &o);
    end = clock();
    float time = ((float) (end - start)) / CLOCKS_PER_SEC;
    printf("%f", time);
    // linear_layer.forward_pass(&input, &output); // warm-up; cold-start avoidance (somewhat)

    // for(int i = 0; i < 5; i++) {

    //     matrix input = {};
    //     matrix_init(&input, SEQ_LENGTH, INPUT_FEATURES);

    //     if(!matrix_fill_random(&input)) {
    //         throw std::runtime_error("[main] `input_data` and `input` have improper dimensions.");
    //     }

    //     matrix output = {};
    //     matrix_init(&output, SEQ_LENGTH, INPUT_FEATURES);
    //     matrix_fill_zeroes(&output);

    //     start = clock();
    //     int result = mlp.forward(&input, &output);
    //     end = clock();
    //     if(result == 0) {
    //         throw std::runtime_error("[main] [mlp.forward] doesn't work.");
    //     }
    //     double forward_pass_clock = ((double) (end - start)) / CLOCKS_PER_SEC;
        
    //     printf("RUN #%d - [mlp.forward_pass] - SEQ_LENGTH = %d, INPUT_FEATURES = %d, OUTPUT_FEATURES = %d - %f seconds\n", i + 1, SEQ_LENGTH, INPUT_FEATURES, OUTPUT_FEATURES, forward_pass_clock);
    //     fflush(stdout);

    //     matrix_destroy(&input);
    //     matrix_destroy(&output);
    // }

    // pass the loader and the specified layer for each block

    return 0;
}