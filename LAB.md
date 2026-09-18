# Parallel Programming — course assignments

## Lab 1 — Serial matrix multiplication (deadline 05.10.2026)

Write a C/C++ program that multiplies two square matrices.

- **Input:** file(s) containing the source matrix values.
- **Output:** a file with the resulting matrix, the execution time, the problem
  size, and similar measurements.
- **Mandatory:** automated verification of the results using third-party
  libraries or software (for example MATLAB or Python).

*Optionally, any other computational problem that can be parallelised may be
chosen as the experimental task instead.*

## Lab 2 — OpenMP (deadline 15.10.2026)

Modify the lab 1 program for parallel execution with OpenMP. Run a series of
experiments with different thread counts (1, 2, 4, 8, ...), different matrix
sizes (approximately 200, 400, 800, 1200, 1600, 2000) and different numbers of
CPU cores where the hardware allows (1, 2, 4, 8, ...); otherwise use the fixed
number of cores actually available, for example 4.

## Lab 3 — MPI (deadline 10.11.2026)

Modify the lab 1 program for parallel execution with MPI. Run a series of
experiments with different matrix sizes (approximately 200, 400, 800, 1200,
1600, 2000) and different numbers of CPU cores (1, 2, 4, 8, ...).

The MPI version must be run on the *Sergey Korolev* supercomputer.

## Lab 4 — CUDA (deadline 02.12.2026)

Modify the lab 1 program for parallel execution with CUDA. Run experiments with
different matrix sizes and different block-grid configurations.

## Lab 5 — Stanford CS149 (deadline 15.12.2026)

From <https://github.com/stanford-cs149/asst1>, implement any one of the programs
following the corresponding assignment instructions in that repository.

## How the work is graded

1. Writing and debugging the program.
2. Studying the program — determining how execution time depends on the problem
   size and on the parallelisation parameters.
3. An electronic report containing the assignment, the source code, the
   experimental results and the conclusions, published on GitHub/GitLab.
4. Defence of the report — an interview, held if the report raises doubts.

**All five completed labs are required for the course credit.**
