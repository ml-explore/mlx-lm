NVCC ?= nvcc
ARCH ?= native
FLAGS = -O2 -std=c++17 -lineinfo

all: litmus replay

litmus: litmus.cu
	$(NVCC) $(FLAGS) -arch=$(ARCH) litmus.cu -o litmus

replay: replay.cu npy.h
	$(NVCC) $(FLAGS) -arch=$(ARCH) replay.cu -o replay

replay_cpu: replay.cu npy.h
	g++ -O2 -std=c++17 -Wno-unknown-pragmas -x c++ replay.cu -o replay_cpu

clean:
	rm -f litmus replay replay_cpu

.PHONY: all clean
