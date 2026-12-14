# Hetero-SSSP v4
NVCC      ?= nvcc
ARCH      ?= sm_86
NVFLAGS   := -O3 -std=c++17 -arch=$(ARCH) -lineinfo --expt-relaxed-constexpr \
             -Xcompiler -fopenmp,-O3,-march=native -Xptxas -O3
LDFLAGS   := -lgomp
SRC       := src/main.cu
HDRS      := $(wildcard src/*.cuh src/*.hpp src/*.h)

all: bin/hetero_sssp

bin/hetero_sssp: $(SRC) $(HDRS)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $(SRC) $(LDFLAGS)

# ---------------- drivers for external out-of-core SSSP systems ----------------
OOC      := third_party/ooc
SUBWAY_S := $(OOC)/Subway/shared
SUBWAY_O := $(addprefix bin/subway_obj/,graph.o subgraph.o partitioner.o subgraph_generator.o gpu_kernels.o timer.o)
EXTFLAGS := -O3 -arch=$(ARCH) -Xcompiler -fopenmp,-O3 -Isrc

ooc: bin/libextgraph.a bin/emogi_hsg bin/emogi_hsg_f bin/subway_hsg

bin/ext_graph.o: src/ext_graph.cu src/ext_api.hpp src/ooc_common.hpp src/graph.hpp src/common.cuh
	@mkdir -p bin
	$(NVCC) -std=c++17 $(EXTFLAGS) -c -o $@ src/ext_graph.cu

bin/libextgraph.a: bin/ext_graph.o
	ar rcs $@ $^

bin/emogi_hsg: src/emogi_hsg.cu bin/ext_graph.o src/ext_api.hpp $(OOC)/EMOGI/sssp.cu
	$(NVCC) -std=c++17 $(EXTFLAGS) -I$(OOC)/EMOGI -o $@ src/emogi_hsg.cu bin/ext_graph.o -lgomp

bin/emogi_hsg_f: src/emogi_hsg.cu bin/ext_graph.o src/ext_api.hpp $(OOC)/EMOGI/sssp_float.cu
	$(NVCC) -std=c++17 $(EXTFLAGS) -DEMOGI_FLOAT -I$(OOC)/EMOGI -o $@ src/emogi_hsg.cu bin/ext_graph.o -lgomp

bin/subway_obj/%.o: $(SUBWAY_S)/%.cu
	@mkdir -p bin/subway_obj
	$(NVCC) -std=c++14 -O3 -arch=$(ARCH) -c -o $@ $<

bin/subway_obj/timer.o: $(SUBWAY_S)/timer.cpp
	@mkdir -p bin/subway_obj
	$(CXX) -std=c++11 -O3 -c -o $@ $<

bin/subway_hsg: src/subway_hsg.cu bin/ext_graph.o src/ext_api.hpp $(SUBWAY_O)
	$(NVCC) -std=c++14 $(EXTFLAGS) -o $@ src/subway_hsg.cu $(SUBWAY_O) bin/ext_graph.o -lgomp

# register/spill report for the kernels
ptxinfo: $(SRC) $(HDRS)
	$(NVCC) $(NVFLAGS) -Xptxas -v -c -o /dev/null $(SRC) 2>&1 | grep -E "Function properties|registers|spill" | head -60

test: tests/core_sim.cpp src/sssp_control.h src/graph.hpp src/cpu_ref.hpp src/probe.hpp
	@mkdir -p bin
	g++ -O2 -std=c++17 -fopenmp -Isrc tests/core_sim.cpp -o bin/core_sim && ./bin/core_sim | tail -3

test-hybrid: tests/hybrid_plan_test.cu $(HDRS)
	@mkdir -p bin
	$(NVCC) -O2 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -Xcompiler -fopenmp -Isrc tests/hybrid_plan_test.cu -o bin/hybrid_plan_test && ./bin/hybrid_plan_test | tail -1

clean:
	rm -rf bin

.PHONY: all clean ptxinfo test test-hybrid ooc
