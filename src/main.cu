
#include "image_processing.cu"
#include <vector>
#include <random>
#include <cstdlib>
#include <algorithm>
#include <fstream>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = (call); \
        if (error != cudaSuccess) { \
            fprintf(stderr, "%s\n", cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

void saveImage(const char* path,
               const unsigned char* data,
               int width, int height, int channels) {
    std::ofstream file(path, std::ios::binary);

    file << (channels == 3 ? "P6\n" : "P5\n");
    file << width << " " << height << "\n255\n";

    file.write(
        reinterpret_cast<const char*>(data),
        width * height * channels);
}

int main(int argc, char** argv) {
    int count = argc > 1 ? atoi(argv[1]) : 100000;
    int batchSize = argc > 2 ? atoi(argv[2]) : 1000;

    if (count <= 0 || batchSize <= 0 || batchSize > 10000)
        return 1;

    const int width = 64;
    const int height = 64;
    const int pixels = width * height;
    const int capacity = pixels * batchSize;

    std::vector<unsigned char> input(capacity * 3);
    std::vector<unsigned char> gray(capacity);
    std::vector<unsigned char> inverted(capacity * 3);
    std::vector<unsigned char> edges(capacity);

    unsigned char *d_input, *d_gray;
    unsigned char *d_inverted, *d_edges;

    CUDA_CHECK(cudaMalloc(&d_input, capacity * 3));
    CUDA_CHECK(cudaMalloc(&d_gray, capacity));
    CUDA_CHECK(cudaMalloc(&d_inverted, capacity * 3));
    CUDA_CHECK(cudaMalloc(&d_edges, capacity));

    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));

    printf("GPU: %s\n", device.name);
    printf("Images: %d\n", count);
    printf("Resolution: 64 x 64\n");
    printf("Batch size: %d\n", batchSize);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    double totalTime = 0;
    int processed = 0;
    unsigned long long checksum = 0;

    while (processed < count) {
        int currentBatch =
            std::min(batchSize, count - processed);

        int n = currentBatch * pixels;

        for (int i = 0; i < n * 3; i++)
            input[i] = dist(rng);

        CUDA_CHECK(cudaMemcpy(
            d_input, input.data(),
            n * 3, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));

        grayscale<<<(n + 255) / 256, 256>>>(
            d_input, d_gray, n);

        invertColors<<<(n * 3 + 255) / 256, 256>>>(
            d_input, d_inverted, n * 3);

        sobel<<<(n + 255) / 256, 256>>>(
            d_gray, d_edges,
            width, height, currentBatch);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms;

        CUDA_CHECK(cudaEventElapsedTime(
            &ms, start, stop));

        totalTime += ms;

        CUDA_CHECK(cudaMemcpy(
            gray.data(), d_gray,
            n, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            inverted.data(), d_inverted,
            n * 3, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            edges.data(), d_edges,
            n, cudaMemcpyDeviceToHost));

        for (int i = 0; i < n; i++) {
            checksum += gray[i];
            checksum += edges[i];
        }

        for (int i = 0; i < n * 3; i++) {
            if (inverted[i] != 255 - input[i]) {
                fprintf(stderr, "Verification failed\n");
                return 1;
            }

            checksum += inverted[i];
        }

        if (processed == 0) {
            saveImage("artifacts/original.ppm",
                      input.data(), width, height, 3);

            saveImage("artifacts/grayscale.pgm",
                      gray.data(), width, height, 1);

            saveImage("artifacts/inverted.ppm",
                      inverted.data(), width, height, 3);

            saveImage("artifacts/edges.pgm",
                      edges.data(), width, height, 1);
        }

        processed += currentBatch;

        printf("Processed: %d / %d\n",
               processed, count);
    }

    printf("\nProcessing completed successfully\n");
    printf("Total processed images: %d\n", processed);
    printf("Total GPU kernel time: %.3f ms\n", totalTime);
    printf("Output checksum: %llu\n", checksum);
    printf("Color inversion verification: PASSED\n");

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_inverted));
    CUDA_CHECK(cudaFree(d_edges));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
