CC        ?= cc
NVCC      ?= nvcc
CUDA_ARCH ?= sm_75
CUDA_LIB  ?= /usr/local/cuda/lib64

CFLAGS    := -O3 -std=gnu99 -Wall -Wextra -Wshadow -ffp-contract=off -fopenmp -Iinclude
LDFLAGS   := -lm -fopenmp

BUILD     := build
BIN       := bin

CORE_SRC  := src/k10t_ops.c src/k10t_synth.c
STUB_SRC  := src/k10t_cuda_stub.c

.PHONY: all cuda test clean

all: $(BIN)/k10t

$(BIN):
	@mkdir -p $(BIN)

$(BUILD):
	@mkdir -p $(BUILD)

$(BIN)/k10t: src/main.c $(CORE_SRC) $(STUB_SRC) include/k10t.h | $(BIN)
	$(CC) $(CFLAGS) src/main.c $(CORE_SRC) $(STUB_SRC) -o $@ $(LDFLAGS)

$(BUILD)/k10t_cuda.o: src/k10t_cuda.cu include/k10t.h | $(BUILD)
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -DK10T_USE_CUDA -Iinclude -c $< -o $@

cuda: $(BUILD)/k10t_cuda.o | $(BIN)
	$(CC) $(CFLAGS) -DK10T_USE_CUDA src/main.c $(CORE_SRC) $(BUILD)/k10t_cuda.o -o $(BIN)/k10t $(LDFLAGS) -L$(CUDA_LIB) -lcudart -lstdc++

$(BIN)/test_k10t: tests/test_k10t.c $(CORE_SRC) $(STUB_SRC) include/k10t.h | $(BIN)
	$(CC) $(CFLAGS) tests/test_k10t.c $(CORE_SRC) $(STUB_SRC) -o $@ $(LDFLAGS)

test: $(BIN)/test_k10t
	./$(BIN)/test_k10t

clean:
	rm -rf $(BUILD) $(BIN)
