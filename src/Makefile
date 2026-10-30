# Lab 3 — distributed MPI matrix multiplication.
# Local build (OpenMPI):   make
# Cluster build (IMPI):    make cluster

# GNU make predefines CXX as g++, so "?=" would never pick mpicxx here.
# A plain "=" still lets the command line win: make CXX=g++ ...
CXX      = mpicxx
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
TARGET    = matmul
SRC       = main.cpp

.PHONY: all clean run cluster

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# The cluster compiler is GCC 4.8.5, which has no C++17 and no AVX to target.
cluster: $(SRC)
	$(CXX) -O2 -std=c++11 -o $(TARGET) $(SRC)

run: $(TARGET)
	../labenv/bin/python gen.py 400 --out .
	mpirun -np 4 ./$(TARGET) A.txt B.txt C.txt

clean:
	rm -f $(TARGET)
