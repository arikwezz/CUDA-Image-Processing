NVCC = nvcc
FLAGS = -O3 -arch=sm_75
TARGET = image_processing

.PHONY: all build run clean

all: build

build:
	$(NVCC) $(FLAGS) src/main.cu -o $(TARGET)

run: build
	mkdir -p artifacts
	./$(TARGET) 100000 1000

clean:
	rm -f $(TARGET)
