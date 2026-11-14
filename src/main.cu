// Lab 4: CUDA matrix multiplication on the RTX 5060 (Blackwell, sm_120).
//
// First version: a naive kernel, one thread per element of C, with double
// precision so the numbers stay comparable with labs 1-3. Time is measured with
// CUDA events around the kernel; the host-to-device copy is timed separately
// because at these sizes the PCIe transfer is a large part of the wall clock.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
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

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <A> <B> <C> <block: 8|16|32> [metrics_csv]\n";
        return 2;
    }

    try {
        const std::string a_path = argv[1];
        const std::string b_path = argv[2];
        const std::string c_path = argv[3];
        const int block = std::atoi(argv[4]);
        const std::string csv_path = (argc >= 6) ? argv[5] : "";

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

        cudaEvent_t h0, h1, k0, k1;
        CUDA_CHECK(cudaEventCreate(&h0));
        CUDA_CHECK(cudaEventCreate(&h1));
        CUDA_CHECK(cudaEventCreate(&k0));
        CUDA_CHECK(cudaEventCreate(&k1));

        CUDA_CHECK(cudaEventRecord(h0));
        CUDA_CHECK(cudaMemcpy(dA, A.v.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.v.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(h1));

        const dim3 threads(block, block);
        const dim3 grid((n + block - 1) / block, (n + block - 1) / block);

        CUDA_CHECK(cudaEventRecord(k0));
        matmulNaive<<<grid, threads>>>(dA, dB, dC, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(k1));
        CUDA_CHECK(cudaEventSynchronize(k1));

        std::vector<double> C(static_cast<std::size_t>(n) * n);
        CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
        write_matrix(c_path, n, C);

        float kernel_ms = 0.0f, h2d_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k0, k1));
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h0, h1));

        const double flops = 2.0 * n * n * n;
        const double gflops = flops / (static_cast<double>(kernel_ms) * 1e6);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "N=" << n
                  << " kernel=naive"
                  << " block=" << block
                  << " kernel_ms=" << kernel_ms
                  << " h2d_ms=" << h2d_ms
                  << " gflops=" << gflops << '\n';

        if (!csv_path.empty()) {
            std::ofstream csv(csv_path, std::ios::app);
            if (!csv) {
                throw std::runtime_error("Cannot write csv: " + csv_path);
            }
            csv << std::fixed << n << ",naive," << block << ','
                << std::setprecision(4) << kernel_ms << ','
                << std::setprecision(4) << h2d_ms << ','
                << std::setprecision(3) << gflops << '\n';
        }

        CUDA_CHECK(cudaEventDestroy(h0));
        CUDA_CHECK(cudaEventDestroy(h1));
        CUDA_CHECK(cudaEventDestroy(k0));
        CUDA_CHECK(cudaEventDestroy(k1));
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
