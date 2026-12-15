#include "matrix.hpp"
#include "linear.hpp"
#include <cstdio>
#include <ctime>
#include <time.h>
#include <stdexcept>

const int INPUT_FEATURES = 1024;
const int OUTPUT_FEATURES = 2048;

int BATCH_SIZE = 4;

int main(void) {

    clock_t start, end;

    Linear linear_layer = {INPUT_FEATURES, OUTPUT_FEATURES};
    // linear_layer.forward_pass(&input, &output); // warm-up; cold-start avoidance (somewhat)

    for(int i = 0; i < 5; i++) {

        matrix input = {};
        matrix_init(&input, INPUT_FEATURES, BATCH_SIZE);

        if(!matrix_fill_random(&input)) {
            throw std::runtime_error("[main] `input_data` and `input` have improper dimensions.");
        }

        matrix output = {};
        matrix_init(&output, OUTPUT_FEATURES, BATCH_SIZE);
        matrix_fill_zeroes(&output);

        start = clock();
        int result = linear_layer.forward(&input, &output);
        end = clock();
        if(result == 0) {
            throw std::runtime_error("[main] [linear_layer.forward_pass] doesn't work.");
        }
        double forward_pass_clock = ((double) (end - start)) / CLOCKS_PER_SEC;
        
        printf("RUN #%d - [linear_layer.forward_pass] - BATCH_SIZE = %d, INPUT_FEATURES = %d, OUTPUT_FEATURES = %d - %f seconds\n", i + 1, BATCH_SIZE, INPUT_FEATURES, OUTPUT_FEATURES, forward_pass_clock);
        fflush(stdout);

        matrix_destroy(&input);
        matrix_destroy(&output);
    }

    return 0;
}