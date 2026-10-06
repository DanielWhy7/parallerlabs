# Lab 2 — OpenMP parallel matrix multiplication.
# Build: make        Run: ./matmul A.txt B.txt C.txt <threads> [csv]

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
TARGET    = matmul
SRC       = main.cpp

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# Quick check on a small matrix with every available thread
run: $(TARGET)
	../labenv/bin/python gen.py 400 --out .
	./$(TARGET) A.txt B.txt C.txt $$(nproc)

clean:
	rm -f $(TARGET)
