#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>

static int *allocate_matrix(int rows, int cols) {
    if (rows < 0 || cols <= 0 || (size_t)(rows > 0 ? rows : 1) > SIZE_MAX / (size_t)cols ||
        (size_t)(rows > 0 ? rows : 1) * (size_t)cols > SIZE_MAX / sizeof(int)) {
        return NULL;
    }
    /* Allocate a harmless placeholder for processes assigned zero rows. */
    return (int *)malloc((size_t)(rows > 0 ? rows : 1) * (size_t)cols * sizeof(int));
}

static void print_matrix(const char *name, const int *m, int rows, int cols) {
    printf("%s (%d x %d):\n", name, rows, cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) printf("%6d", m[i * cols + j]);
        putchar('\n');
    }
}

static void initialise_matrices(int *a, int *b, int n) {
    /* Small deterministic values make the result easy to reproduce. */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = (i + j + 1) % 10;
            b[i * n + j] = (i == j) ? 2 : ((i + 2 * j + 1) % 5);
        }
    }
}

static void serial_multiply(const int *a, const int *b, int *c, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            long long sum = 0;
            for (int k = 0; k < n; ++k)
                sum += (long long)a[i * n + k] * b[k * n + j];
            c[i * n + j] = (int)sum;
        }
    }
}

int main(int argc, char **argv) {
    int rank, processes;
    int n = 4;
    int *a = NULL, *b = NULL, *c = NULL;
    int *local_a = NULL, *local_c = NULL;
    int *send_counts = NULL, *displacements = NULL;
    int local_rows, remainder, offset;
    int valid = 1;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (rank == 0 && argc > 1) {
        char *end = NULL;
        long parsed = strtol(argv[1], &end, 10);
        if (end == argv[1] || *end != '\0' || parsed <= 0 || parsed > INT_MAX) {
            fprintf(stderr, "Usage: %s [positive_matrix_size]\n", argv[0]);
            valid = 0;
        } else {
            n = (int)parsed;
        }
    }
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!valid) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Check MPI's int element-count limit before allocating or communicating. */
    if ((long long)n * n > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Matrix is too large for MPI int counts.\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    send_counts = (int *)malloc((size_t)processes * sizeof(int));
    displacements = (int *)malloc((size_t)processes * sizeof(int));
    if (!send_counts || !displacements) {
        fprintf(stderr, "Process %d: unable to allocate distribution metadata.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    remainder = n % processes;
    offset = 0;
    for (int p = 0; p < processes; ++p) {
        int rows_for_process = n / processes + (p < remainder ? 1 : 0);
        send_counts[p] = rows_for_process * n;
        displacements[p] = offset;
        offset += send_counts[p];
    }
    local_rows = n / processes + (rank < remainder ? 1 : 0);

    local_a = allocate_matrix(local_rows, n);
    local_c = allocate_matrix(local_rows, n);
    if (!local_a || !local_c) {
        fprintf(stderr, "Process %d: unable to allocate local matrices.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (rank == 0) {
        a = allocate_matrix(n, n);
        b = allocate_matrix(n, n);
        c = allocate_matrix(n, n);
        if (!a || !b || !c) {
            fprintf(stderr, "Root: unable to allocate input/output matrices.\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        initialise_matrices(a, b, n);
    }
    /* Every process needs B for its local row-by-column products. */
    if (rank != 0) b = allocate_matrix(n, n);
    if (!b) {
        fprintf(stderr, "Process %d: unable to allocate matrix B.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    MPI_Scatterv(a, send_counts, displacements, MPI_INT,
                 local_a, local_rows * n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(b, n * n, MPI_INT, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < n; ++j) {
            long long sum = 0;
            for (int k = 0; k < n; ++k)
                sum += (long long)local_a[i * n + k] * b[k * n + j];
            local_c[i * n + j] = (int)sum;
        }
    }

    MPI_Gatherv(local_c, local_rows * n, MPI_INT,
                c, send_counts, displacements, MPI_INT, 0, MPI_COMM_WORLD);
    double local_elapsed = MPI_Wtime() - start_time;
    double max_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int *check = allocate_matrix(n, n);
        int correct = 1;
        serial_multiply(a, b, check, n);
        for (int i = 0; i < n * n; ++i) {
            if (c[i] != check[i]) { correct = 0; break; }
        }
        printf("\nDistributed Matrix Multiplication using MPI\n");
        printf("Matrix size: %d x %d | MPI processes: %d\n", n, n, processes);
        if (n <= 12) {
            print_matrix("Matrix A", a, n, n);
            print_matrix("Matrix B", b, n, n);
            print_matrix("Result C = A x B", c, n, n);
        } else {
            printf("Result matrix omitted because n > 12.\n");
        }
        printf("Serial verification: %s\n", correct ? "PASSED" : "FAILED");
        printf("Parallel elapsed time (max across processes): %.6f seconds\n", max_elapsed);
        free(check);
        free(a); free(c);
    }

    free(b);
    free(local_a); free(local_c);
    free(send_counts); free(displacements);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
