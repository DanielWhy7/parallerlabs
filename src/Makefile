# Lab 3 — distributed MPI matrix multiplication.

# GNU make predefines CXX as g++, so "?=" would never pick mpicxx here.
# A plain "=" still lets the command line win: make CXX=g++ ...
CXX      = mpicxx
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
TARGET    = matmul
SRC       = main.cpp

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

run: $(TARGET)
	../labenv/bin/python gen.py 400 --out .
	mpirun -np 4 ./$(TARGET) A.txt B.txt C.txt

clean:
	rm -f $(TARGET)
