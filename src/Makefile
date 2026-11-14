# Lab 4 — CUDA matrix multiplication on the RTX 5060.
# Build: make        Run: ./matmul <naive|tiled> A.txt B.txt C.txt <block>

NVCC      ?= /opt/cuda/bin/nvcc
NVCCFLAGS ?= -O3 -std=c++17 -arch=native -Xcompiler -Wall
TARGET     = matmul
SRC        = main.cu

.PHONY: all clean run info

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $(TARGET) $(SRC)

# What the toolkit and the card actually are
info:
	@$(NVCC) --version | tail -2
	@nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader

run: $(TARGET)
	../labenv/bin/python gen.py 400 --out .
	./$(TARGET) tiled A.txt B.txt C.txt 16

clean:
	rm -f $(TARGET)
