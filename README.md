# GPU-Accelerated Batch Image Processing Using CUDA

## Overview
Parallel image processing using custom CUDA kernels
on an NVIDIA Tesla T4 GPU.

## Features
- Grayscale conversion
- Color inversion
- Sobel edge detection
- Batch processing
- GPU execution time measurement

## Dataset
- 100,000 synthetic RGB images
- Resolution: 64 x 64 pixels
- Batch size: 1,000 images
- Random seed: 42

## Requirements
- NVIDIA GPU
- CUDA Toolkit
- NVCC compiler
- Linux or Google Colab

## Build
    make build

## Run
    bash run.sh 100000 1000

## Command-line Arguments
The first argument specifies the number of images.
The second argument specifies the batch size.

## Results
Sample images and execution logs are saved
in the artifacts directory.

## Limitations
Synthetic images are used instead of real photographs.
GPU timing excludes memory transfers and data generation.
The default build targets the Tesla T4 architecture.
