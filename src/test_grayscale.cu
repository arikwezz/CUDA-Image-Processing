
#include "image_processing.cu"

int main() {
    unsigned char input[3] = {255, 100, 50};
    unsigned char output[1];

    unsigned char *d_input, *d_output;

    cudaMalloc(&d_input, 3);
    cudaMalloc(&d_output, 1);

    cudaMemcpy(d_input, input, 3,
               cudaMemcpyHostToDevice);

    grayscale<<<1, 1>>>(d_input, d_output, 1);

    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        printf("CUDA error: %s\n",
               cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(output, d_output, 1,
               cudaMemcpyDeviceToHost);

    printf("RGB: 255, 100, 50\n");
    printf("Grayscale: %d\n", output[0]);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
