// Lab 4: CUDA matrix multiplication on the RTX 5060 (Blackwell, sm_120).
//
// Two kernels over double precision, so the numbers stay directly comparable
// with the serial (lab 1), OpenMP (lab 2) and MPI (lab 3) versions:
//
//   matmulNaive        one thread per element of C, every operand read from
//                      global memory inside the k loop
//   matmulTiled<TILE>  shared-memory tiles of A and B, filled cooperatively,
//                      with boundary guards so any N works
//
// Timing is split with CUDA events into host-to-device, kernel, and
// device-to-host phases, so the PCIe cost is visible separately from compute.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error: %s at %s:%d -> %s\n", #call,    \
                         __FILE__, __LINE__, cudaGetErrorString(err_));       \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------- kernels

// Naive: one thread per element of C, no reuse, uncoalesced reads of B.
__global__ void matmulNaive(const double* __restrict__ A,
                            const double* __restrict__ B,
                            double* __restrict__ C, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }

    double acc = 0.0;
    for (int k = 0; k < n; ++k) {
        acc += A[row * n + k] * B[k * n + col];
    }
    C[row * n + col] = acc;
}

// Tiled: each block loads TILE x TILE tiles of A and B into shared memory and
// reuses every loaded element TILE times.
template <int TILE>
__global__ void matmulTiled(const double* __restrict__ A,
                            const double* __restrict__ B,
                            double* __restrict__ C, int n) {
    __shared__ double As[TILE][TILE];
    __shared__ double Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    double acc = 0.0;
    const int tiles = (n + TILE - 1) / TILE;

    for (int t = 0; t < tiles; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        // boundary guards: zero-fill outside the matrix
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0;

        __syncthreads();

        for (int i = 0; i < TILE; ++i) {
            acc += As[ty][i] * Bs[i][tx];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

// ---------------------------------------------------------------- host I/O

struct MatrixData {
    int n;
    std::vector<double> v;
};

MatrixData read_matrix(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    int n = 0;
    if (!(in >> n) || n <= 0) {
        throw std::runtime_error("Bad matrix header in: " + path);
    }

    MatrixData m{n, std::vector<double>(static_cast<std::size_t>(n) * n)};
    for (std::size_t i = 0; i < m.v.size(); ++i) {
        if (!(in >> m.v[i])) {
            throw std::runtime_error("Bad matrix data in: " + path);
        }
    }
    return m;
}

void write_matrix(const std::string& path, int n, const std::vector<double>& v) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot write file: " + path);
    }

    out << n << '\n';
    out << std::setprecision(17);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            out << v[static_cast<std::size_t>(i) * n + j];
            out << (j + 1 == n ? '\n' : ' ');
        }
    }
}

// ---------------------------------------------------------------- driver

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <naive|tiled> <A> <B> <C|-> <block: 8|16|32> [metrics_csv]\n";
        return 2;
    }

    try {
        const std::string kernel = argv[1];
        const std::string a_path = argv[2];
        const std::string b_path = argv[3];
        const std::string c_path = argv[4];
        const int block = std::atoi(argv[5]);
        const std::string csv_path = (argc >= 7) ? argv[6] : "";

        if (kernel != "naive" && kernel != "tiled") {
            throw std::runtime_error("kernel must be 'naive' or 'tiled'");
        }
        if (block != 8 && block != 16 && block != 32) {
            throw std::runtime_error("block must be 8, 16 or 32");
        }

        const MatrixData A = read_matrix(a_path);
        const MatrixData B = read_matrix(b_path);
        if (A.n != B.n) {
            throw std::runtime_error("Matrix sizes differ");
        }
        const int n = A.n;
        const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(n) * n;

        double *dA = nullptr, *dB = nullptr, *dC = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));

        cudaEvent_t e0, e1, e2, e3, e4, e5;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventCreate(&e2));
        CUDA_CHECK(cudaEventCreate(&e3));
        CUDA_CHECK(cudaEventCreate(&e4));
        CUDA_CHECK(cudaEventCreate(&e5));

        // --- host to device ---
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(dA, A.v.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.v.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e1));

        // --- kernel ---
        const dim3 threads(block, block);
        const dim3 grid((n + block - 1) / block, (n + block - 1) / block);

        CUDA_CHECK(cudaEventRecord(e2));
        if (kernel == "naive") {
            matmulNaive<<<grid, threads>>>(dA, dB, dC, n);
        } else if (block == 8) {
            matmulTiled<8><<<grid, threads>>>(dA, dB, dC, n);
        } else if (block == 16) {
            matmulTiled<16><<<grid, threads>>>(dA, dB, dC, n);
        } else {
            matmulTiled<32><<<grid, threads>>>(dA, dB, dC, n);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));

        // --- device to host ---
        std::vector<double> C(static_cast<std::size_t>(n) * n);
        CUDA_CHECK(cudaEventRecord(e4));
        CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e5));
        CUDA_CHECK(cudaEventSynchronize(e5));

        const double kernel_ms = [&] {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e2, e3));
            return static_cast<double>(ms);
        }();
        const double h2d_ms = [&] {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return static_cast<double>(ms);
        }();
        const double d2h_ms = [&] {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e4, e5));
            return static_cast<double>(ms);
        }();

        // "-" means benchmark-only: skip the text dump, which costs more
        // than the kernel itself once N reaches a few thousand
        if (c_path != "-") {
            write_matrix(c_path, n, C);
        }

        const double transfer_ms = h2d_ms + d2h_ms;
        const double total_ms = transfer_ms + kernel_ms;
        const double flops = 2.0 * n * n * n;
        // cudaEventElapsedTime can legitimately return 0.0 on a tiny matrix;
        // the ratio would then be inf and poison every downstream statistic.
        const double gflops = (kernel_ms > 0.0) ? (flops / (kernel_ms * 1e6)) : 0.0;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "N=" << n
                  << " kernel=" << kernel
                  << " block=" << block
                  << " kernel_ms=" << kernel_ms
                  << " h2d_ms=" << h2d_ms
                  << " d2h_ms=" << d2h_ms
                  << " transfer_ms=" << transfer_ms
                  << " total_ms=" << total_ms
                  << " gflops=" << gflops << '\n';

        if (!csv_path.empty()) {
            std::ofstream csv(csv_path, std::ios::app);
            if (!csv) {
                throw std::runtime_error("Cannot write csv: " + csv_path);
            }
            csv << std::fixed << n << ',' << kernel << ',' << block << ','
                << std::setprecision(4) << kernel_ms << ','
                << std::setprecision(4) << h2d_ms << ','
                << std::setprecision(4) << d2h_ms << ','
                << std::setprecision(4) << transfer_ms << ','
                << std::setprecision(4) << total_ms << ','
                << std::setprecision(3) << gflops << '\n';
        }

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaEventDestroy(e2));
        CUDA_CHECK(cudaEventDestroy(e3));
        CUDA_CHECK(cudaEventDestroy(e4));
        CUDA_CHECK(cudaEventDestroy(e5));
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
