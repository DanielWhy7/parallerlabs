// Lab 1: multiplication of two square matrices, serial baseline.
//
// The inner loops use the i-k-j order. Unlike the naive i-j-k order it walks
// both B and C row-wise, so the two working rows stay resident in L1/L2 for the
// whole inner loop instead of being evicted every iteration. For double
// precision at N >= 200 this is a multiple-fold speedup.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<double>;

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

// C = A * B, strictly serial: this is the baseline that OpenMP, MPI and CUDA
// builds will be compared against.
Matrix multiply(const MatrixData& A, const MatrixData& B) {
    if (A.n != B.n) {
        throw std::runtime_error("Matrix sizes differ");
    }

    const std::size_t n = A.n;
    Matrix c(n * n, 0.0);

    const double* a = A.v.data();
    const double* b = B.v.data();
    double* out = c.data();

    for (std::size_t i = 0; i < n; ++i) {
        double* row_c = out + i * n;   // the row of C being accumulated
        const double* row_a = a + i * n;

        for (std::size_t k = 0; k < n; ++k) {
            const double a_ik = row_a[k];  // read once per whole row of B
            const double* row_b = b + k * n;

            for (std::size_t j = 0; j < n; ++j) {
                row_c[j] += a_ik * row_b[j];
            }
        }
    }
    return c;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <A> <B> <C> [metrics_csv]\n";
        return 2;
    }

    try {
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
                  << " time_ms=" << ms
                  << " time_s=" << sec
                  << " gflops=" << gflops << '\n';

        // Optional fourth argument: append a row to a CSV for the sweep script
        if (argc >= 5) {
            std::ofstream csv(argv[4], std::ios::app);
            if (!csv) {
                throw std::runtime_error("Cannot write csv: " + std::string(argv[4]));
            }
            // fixed is required here too: without it large values switch to
            // scientific notation (2.02e+03) and break the plots and tables
            csv << std::fixed << A.n << ',' << std::setprecision(3) << ms << ','
                << std::setprecision(6) << gflops << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
