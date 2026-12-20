// Lab 2: OpenMP parallel multiplication of two square matrices.
//
// Two levels of optimisation on top of the lab 1 baseline:
//   1. the outer loop is distributed across threads (i-k-j stays cache friendly
//      per thread);
//   2. the iteration space is blocked in both i and j so each thread works on a
//      square tile of C that fits in L1/L2. collapse(2) flattens the two block
//      loops into a single parallel loop, which gives the runtime enough
//      independent work items to balance across threads even for small N.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

using Matrix = std::vector<double>;

// Side of the output tile. 64 doubles = 512 B, so the tile row of C plus the
// matching segment of a row of B stay inside L1.
constexpr long long TILE = 64;

struct MatrixData {
    std::size_t n;
    Matrix v;
};

MatrixData read_matrix(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    std::size_t n = 0;
    if (!(in >> n)) {
        throw std::runtime_error("Cannot read matrix size from: " + path);
    }
    if (n == 0) {
        throw std::runtime_error("Matrix size is zero in: " + path);
    }
    // n * n is later used as an element count; a corrupt header could wrap it
    // and allocate a buffer far smaller than the data being read into it.
    if (n > 46340) {
        throw std::runtime_error("Matrix dimension too large in: " + path);
    }

    MatrixData m{n, Matrix(n * n)};
    for (std::size_t i = 0; i < n * n; ++i) {
        if (!(in >> m.v[i])) {
            throw std::runtime_error("Bad matrix data in: " + path);
        }
    }
    return m;
}

void write_matrix(const std::string& path, const MatrixData& m) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot write file: " + path);
    }

    out << m.n << '\n';
    out << std::setprecision(17);

    for (std::size_t i = 0; i < m.n; ++i) {
        for (std::size_t j = 0; j < m.n; ++j) {
            out << m.v[i * m.n + j];
            out << (j + 1 == m.n ? '\n' : ' ');
        }
    }
}

// C = A * B with tiled, thread-parallel i-k-j.
Matrix multiply(const MatrixData& A, const MatrixData& B) {
    if (A.n != B.n) {
        throw std::runtime_error("Matrix sizes differ");
    }

    const long long n = static_cast<long long>(A.n);
    Matrix c(A.n * A.n, 0.0);

    const double* a = A.v.data();
    const double* b = B.v.data();
    double* out = c.data();

    // Each (ib, jb) pair owns a distinct tile of C, so the collapsed loop is
    // race free; the k blocks only accumulate into that private tile.
    #pragma omp parallel for collapse(2) schedule(static)
    for (long long ib = 0; ib < n; ib += TILE) {
        for (long long jb = 0; jb < n; jb += TILE) {
            const long long i_end = std::min(ib + TILE, n);
            const long long j_end = std::min(jb + TILE, n);

            for (long long kb = 0; kb < n; kb += TILE) {
                const long long k_end = std::min(kb + TILE, n);

                for (long long i = ib; i < i_end; ++i) {
                    double* row_c = out + i * n;
                    const double* row_a = a + i * n;

                    for (long long k = kb; k < k_end; ++k) {
                        const double a_ik = row_a[k];
                        const double* row_b = b + k * n;

                        for (long long j = jb; j < j_end; ++j) {
                            row_c[j] += a_ik * row_b[j];
                        }
                    }
                }
            }
        }
    }
    return c;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <A> <B> <C> <threads> [metrics_csv]\n";
        return 2;
    }

    try {
        const int threads = std::atoi(argv[4]);
        if (threads < 1) {
            throw std::runtime_error("Thread count must be >= 1");
        }
        omp_set_num_threads(threads);

        const MatrixData A = read_matrix(argv[1]);
        const MatrixData B = read_matrix(argv[2]);
        const std::string out_path = argv[3];

        const auto t0 = std::chrono::steady_clock::now();
        const Matrix C = multiply(A, B);
        const auto t1 = std::chrono::steady_clock::now();

        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double sec = ms / 1000.0;
        const double n = static_cast<double>(A.n);

        // 2*N^3 floating-point operations in a matrix product
        const double gflops = (2.0 * n * n * n) / (sec * 1e9);

        write_matrix(out_path, MatrixData{A.n, C});

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "N=" << A.n
                  << " threads=" << threads
                  << " time_ms=" << ms
                  << " time_s=" << sec
                  << " gflops=" << gflops << '\n';

        // Optional fifth argument: append a row to a CSV for the sweep script
        if (argc >= 6) {
            std::ofstream csv(argv[5], std::ios::app);
            if (!csv) {
                throw std::runtime_error("Cannot write csv: " + std::string(argv[5]));
            }
            // fixed is required here too, otherwise large values switch to
            // scientific notation and break the plots and tables
            csv << std::fixed << A.n << ',' << threads << ','
                << std::setprecision(3) << ms << ','
                << std::setprecision(6) << gflops << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
