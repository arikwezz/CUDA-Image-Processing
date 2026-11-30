
#include <cuda_runtime.h>
#include <cstdio>

__global__ void grayscale(
    const unsigned char* input,
    unsigned char* output,
    int pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < pixels) {
        float r = input[i * 3];
        float g = input[i * 3 + 1];
        float b = input[i * 3 + 2];

        output[i] = static_cast<unsigned char>(
            0.299f * r + 0.587f * g + 0.114f * b);
    }
}

__global__ void invertColors(
    const unsigned char* input,
    unsigned char* output,
    int size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        output[i] = 255 - input[i];
    }
}

__global__ void sobel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pixels = width * height;

    if (i >= pixels * count)
        return;

    int local = i % pixels;
    int x = local % width;
    int y = local / width;

    if (x == 0 || y == 0 ||
        x == width - 1 || y == height - 1) {
        output[i] = 0;
        return;
    }

    int gx =
        -input[i - width - 1]
        +input[i - width + 1]
        -2 * input[i - 1]
        +2 * input[i + 1]
        -input[i + width - 1]
        +input[i + width + 1];

    int gy =
        -input[i - width - 1]
        -2 * input[i - width]
        -input[i - width + 1]
        +input[i + width - 1]
        +2 * input[i + width]
        +input[i + width + 1];

    int magnitude = abs(gx) + abs(gy);

    output[i] = magnitude > 255 ? 255 : magnitude;
}
