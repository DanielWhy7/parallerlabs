// Lab 3: distributed multiplication of two square matrices with MPI.
//
// First working version: row-wise decomposition with MPI_Bcast for B,
// MPI_Scatter for the row blocks of A, and MPI_Gather for the result blocks.
//
// Scatter and Gather require every rank to receive the same number of elements,
// so this version assumes N divides evenly by the rank count.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

using Matrix = std::vector<double>;

struct MatrixData {
    int n;
    Matrix v;
};

MatrixData read_matrix(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    int n = 0;
    if (!(in >> n)) {
        throw std::runtime_error("Cannot read matrix size from: " + path);
    }
    if (n <= 0) {
        throw std::runtime_error("Matrix size must be positive in: " + path);
    }

    MatrixData m{n, Matrix(static_cast<std::size_t>(n) * n)};
    for (std::size_t i = 0; i < m.v.size(); ++i) {
        if (!(in >> m.v[i])) {
            throw std::runtime_error("Bad matrix data in: " + path);
        }
    }
    return m;
}

void write_matrix(const std::string& path, int n, const Matrix& v) {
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rc = 0;
    try {
        if (argc < 4) {
            if (rank == 0) {
                std::cerr << "Usage: " << argv[0] << " <A> <B> <C> [metrics_csv]\n";
            }
            MPI_Finalize();
            return 2;
        }

        const std::string a_path = argv[1];
        const std::string b_path = argv[2];
        const std::string c_path = argv[3];
        const std::string csv_path = (argc >= 5) ? argv[4] : "";

        int n = 0;
        Matrix a_full;
        Matrix b_full;

        if (rank == 0) {
            const MatrixData A = read_matrix(a_path);
            const MatrixData B = read_matrix(b_path);
            if (A.n != B.n) {
                throw std::runtime_error("Matrix sizes differ");
            }
            n = A.n;
            a_full = A.v;
            b_full = B.v;
        }
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (n % size != 0) {
            throw std::runtime_error(
                "Matrix size " + std::to_string(n) +
                " is not divisible by the rank count " + std::to_string(size));
        }

        if (rank != 0) {
            b_full.assign(static_cast<std::size_t>(n) * n, 0.0);
        }

        const int local_rows = n / size;
        const int local_elems = local_rows * n;

        Matrix a_local(static_cast<std::size_t>(local_elems), 0.0);
        Matrix c_local(static_cast<std::size_t>(local_elems), 0.0);

        const double t0 = MPI_Wtime();

        MPI_Bcast(b_full.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatter(a_full.empty() ? nullptr : a_full.data(), local_elems, MPI_DOUBLE,
                    a_local.data(), local_elems, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        const double t1 = MPI_Wtime();

        for (int i = 0; i < local_rows; ++i) {
            double* row_c = c_local.data() + static_cast<std::size_t>(i) * n;
            const double* row_a = a_local.data() + static_cast<std::size_t>(i) * n;

            for (int k = 0; k < n; ++k) {
                const double a_ik = row_a[k];
                const double* row_b = b_full.data() + static_cast<std::size_t>(k) * n;

                for (int j = 0; j < n; ++j) {
                    row_c[j] += a_ik * row_b[j];
                }
            }
        }

        const double t2 = MPI_Wtime();

        Matrix c_full;
        if (rank == 0) {
            c_full.assign(static_cast<std::size_t>(n) * n, 0.0);
        }
        MPI_Gather(c_local.data(), local_elems, MPI_DOUBLE,
                   c_full.empty() ? nullptr : c_full.data(), local_elems, MPI_DOUBLE,
                   0, MPI_COMM_WORLD);

        const double t3 = MPI_Wtime();

        const double local_compute = t2 - t1;
        double max_compute = 0.0;
        MPI_Reduce(&local_compute, &max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            write_matrix(c_path, n, c_full);

            const double comm_ms = ((t1 - t0) + (t3 - t2)) * 1000.0;
            const double compute_ms = max_compute * 1000.0;
            const double total_ms = (t3 - t0) * 1000.0;
            const double gflops = (2.0 * n * n * n) / ((t3 - t0) * 1e9);

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "N=" << n
                      << " ranks=" << size
                      << " compute_ms=" << compute_ms
                      << " comm_ms=" << comm_ms
                      << " time_ms=" << total_ms
                      << " gflops=" << gflops << '\n';

            if (!csv_path.empty()) {
                std::ofstream csv(csv_path, std::ios::app);
                if (!csv) {
                    throw std::runtime_error("Cannot write csv: " + csv_path);
                }
                csv << std::fixed << n << ',' << size << ','
                    << std::setprecision(3) << compute_ms << ','
                    << std::setprecision(3) << comm_ms << ','
                    << std::setprecision(3) << total_ms << ','
                    << std::setprecision(6) << gflops << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error on rank " << rank << ": " << e.what() << '\n';
        rc = 1;
    }

    MPI_Finalize();
    return rc;
}
