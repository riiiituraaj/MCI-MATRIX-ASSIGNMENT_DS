MPICC ?= mpicc
CFLAGS ?= -O2 -Wall -Wextra -std=c11
TARGET = matrix_multiply_mpi
SOURCE = matrix_multiply_mpi.c

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(MPICC) $(CFLAGS) $(SOURCE) -o $(TARGET)

run: $(TARGET)
	mpirun -np 4 ./$(TARGET) 4

clean:
	rm -f $(TARGET)

.PHONY: all run clean
