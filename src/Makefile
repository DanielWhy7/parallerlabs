# Lab 1 — serial matrix multiplication.
# Build: make        Run: ./matmul A.txt B.txt C.txt

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
TARGET    = matmul
SRC       = main.cpp

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# Quick check on a small matrix
run: $(TARGET)
	../labenv/bin/python gen.py 400 --out .
	./$(TARGET) A.txt B.txt C.txt

clean:
	rm -f $(TARGET)
