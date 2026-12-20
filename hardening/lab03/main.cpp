// Lab 3: distributed multiplication of two square matrices with MPI.
//
// Row-wise decomposition: matrix B is broadcast in full to every rank (it is
// needed by all of them), matrix A is split into contiguous row blocks, each
// rank computes the matching block of C, and the blocks are gathered back on
// rank 0. Bcast carries N*N doubles, Scatterv/Gatherv carry only N*N/P each.
//
// Scatterv/Gatherv rather than Scatter/Gather so that N does not have to divide
// evenly by the rank count: the first (N mod P) ranks take one extra row.
//
// Matrix file format: the first line is the dimension N, followed by N lines of
// N values each.

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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

        // --- input (rank 0 only, excluded from the timing) ---
        int n = 0;
        Matrix a_full;
        Matrix b_full;

        // Rank 0 reads while everyone else waits. If rank 0 threw here the other
        // ranks would block in MPI_Bcast for ever while rank 0 ran off to
        // MPI_Finalize - a hang, not an error. Broadcast the failure first.
        int read_ok = 1;
        std::string read_err;

        if (rank == 0) {
            try {
                const MatrixData A = read_matrix(a_path);
                const MatrixData B = read_matrix(b_path);
                if (A.n != B.n) {
                    throw std::runtime_error("Matrix sizes differ");
                }
                if (A.n > 46340) {
                    throw std::runtime_error("Matrix dimension too large");
                }
                n = A.n;
                a_full = A.v;
                b_full = B.v;
            } catch (const std::exception& e) {
                read_ok = 0;
                read_err = e.what();
            }
        }

        MPI_Bcast(&read_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!read_ok) {
            if (!read_err.empty()) {
                std::cerr << "Error on rank 0: " << read_err << '\n';
            }
            MPI_Finalize();
            return 1;
        }

        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank != 0) {
            b_full.assign(static_cast<std::size_t>(n) * n, 0.0);
        }

        // --- row blocks: first (n mod size) ranks take one extra row ---
        const int base_rows = n / size;
        const int remainder = n % size;

        std::vector<int> row_counts(size), elem_counts(size), elem_displs(size);
        for (int r = 0; r < size; ++r) {
            row_counts[r] = base_rows + (r < remainder ? 1 : 0);
            elem_counts[r] = row_counts[r] * n;
        }
        elem_displs[0] = 0;
        for (int r = 1; r < size; ++r) {
            elem_displs[r] = elem_displs[r - 1] + elem_counts[r - 1];
        }

        const int local_rows = row_counts[rank];
        Matrix a_local(static_cast<std::size_t>(local_rows) * n, 0.0);
        Matrix c_local(static_cast<std::size_t>(local_rows) * n, 0.0);

        // --- distributed phase ---
        const double t0 = MPI_Wtime();

        MPI_Bcast(b_full.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(a_full.empty() ? nullptr : a_full.data(),
                     elem_counts.data(), elem_displs.data(), MPI_DOUBLE,
                     a_local.data(), local_rows * n, MPI_DOUBLE,
                     0, MPI_COMM_WORLD);

        const double t1 = MPI_Wtime();

        // local C block = A block * B, cache-friendly i-k-j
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
        MPI_Gatherv(c_local.data(), local_rows * n, MPI_DOUBLE,
                    c_full.empty() ? nullptr : c_full.data(),
                    elem_counts.data(), elem_displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        const double t3 = MPI_Wtime();

        // report the slowest rank's compute time, not rank 0's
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
