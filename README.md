# Distributed Matrix Multiplication Using MPI in C

## Objective
Implement square matrix multiplication using MPI (Message Passing Interface) in C by distributing rows of the first matrix among processes and combining their partial results.

## Approach
For matrices `A` and `B`, compute `C = A × B`.

1. MPI process 0 creates the input matrices.
2. `MPI_Scatterv` distributes contiguous row blocks of `A`. `Scatterv` is used so the matrix size does not need to be divisible by the number of processes.
3. `MPI_Bcast` sends the complete matrix `B` to every process.
4. Each process computes its assigned rows of `C` locally.
5. `MPI_Gatherv` collects the result rows at process 0.
6. Process 0 verifies the distributed result against a serial multiplication.

The program also reports the maximum elapsed time measured across MPI processes.

## Requirements
- A C compiler
- An MPI implementation, such as Open MPI or MPICH

## Compile
```bash
mpicc -O2 -Wall -Wextra -std=c11 matrix_multiply_mpi.c -o matrix_multiply_mpi
```

## Run
```bash
mpirun -np 4 ./matrix_multiply_mpi 4
```

The final argument is the matrix dimension. If omitted, the default is `4`.

Examples:
```bash
mpirun -np 2 ./matrix_multiply_mpi 5
mpirun -np 4 ./matrix_multiply_mpi 8
mpirun -np 6 ./matrix_multiply_mpi 10
```

For Open MPI when running as root inside a disposable container only, the runtime may require its explicit allow-run-as-root option. Do not use that option on a normal personal or university machine.

## Notes
- The input matrices are initialized deterministically so runs are reproducible.
- Matrices up to 12 × 12 are printed; larger results are not printed to avoid clutter.
- A serial verification is performed on process 0.
- The implementation supports more processes than matrix rows; some processes then receive zero rows.
- The implementation uses `int` matrix elements and `long long` accumulators for intermediate dot products. Extremely large dimensions or values may exceed the final `int` result range; this assignment version uses small deterministic values.

## Files
- `matrix_multiply_mpi.c` — complete MPI implementation.
- `Makefile` — build and run shortcuts.
