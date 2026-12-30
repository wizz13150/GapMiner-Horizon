VERSION   = 0.0.1
SRC       = ./src
BIN       = ./bin
CC        = g++
NVCC      = nvcc
EV_CC     ?= gcc
CLANGXX   ?= clang++
ENABLE_CLANG_KERNEL ?= 0
ENABLE_CLANG_COLUMN_KERNEL ?= 0
# Optional research comparison only. The exact in-tree Clang kernels win the
# supported mining geometries, so portable/community builds do not depend on
# an external Intel IPP Crypto source checkout.
ENABLE_INTEL_AMS30 ?= 0
DBFLAGS   = -g
CXXFLAGS  = -Wall -Wextra -c -Winline -Wformat -Wformat-security \
            -pthread --param max-inline-insns-single=1000 -lm \
						-I/opt/AMDAPP/include
LDFLAGS   = -lm -lcrypto -lmpfr -lgmp -pthread -lcurl -ljansson \
					  -lm
CUDA_HOME ?= /usr/local/cuda
CUDA_INC   = $(CUDA_HOME)/include
CUDA_LIB   = $(CUDA_HOME)/lib64
CUDA_ARCH ?= sm_86
NVCCFLAGS ?= -std=c++14 -O3 -arch=$(CUDA_ARCH) -Xcompiler "-fPIC -pthread" -I$(CUDA_INC)
ARCHFLAGS ?= -march=x86-64 -mtune=generic
OTFLAGS   = $(ARCHFLAGS) -O3
DEPFLAGS  = -MMD -MP

.PHONY: clean test all install benchmark-cpu-crt benchmark-fermat-kernels \
	benchmark-stateful-crt-kernel \
	benchmark-avx512-paired \
	crt-offset-optimize \
	release-portable release-native release-both \
	test-mining-config test-prime-table test-crt-offset-optimizer \
	test-autotuner-profile test-gap-candidate-lazy-start \
	test-avx512-fermat test-gpu-crt-empty-row \
	test-canonical-gpu-crt-replay \
	test-gpu-crt-canonical-cuda-replay test-result-journal \
	test-r5-cross-branch-contract

# default target
all: link
	$(CC) $(ALL_OBJ) $(LEGACY_CUDA_OBJ) $(EV_OBJ) $(LDFLAGS) -o $(BIN)/gapminer

install: all
	cp $(BIN)/gapminer /usr/bin/


# development
CXXFLAGS += $(DBFLAGS) -std=gnu++11 $(DEPFLAGS)

ifeq ($(OS),Windows_NT)
CXXFLAGS += -DWINDOWS -D_WIN32_WINNT=0x0601 -fpermissive
LDFLAGS  += -lws2_32
endif

# PoWCore debugging
#CXXFLAGS += -D DEBUG

# GPU-Miner enable fast debugging
#CXXFLAGS += -D DEBUG_BASIC -D DEBUG_FAST

# GPU-Miner enable slow debugging (more tests)
#CXXFLAGS += -D DEBUG_BASIC -D DEBUG_FAST -D DEBUG_SLOW

# ChineseSieve debugging
#CXXFLAGS += -D DEBUG_PREV_PRIME

# optimization
CXXFLAGS  += $(OTFLAGS)
CXXFLAGS  += $(EXTRA_CXXFLAGS)

# CUDA backend by default for GPU integration
CXXFLAGS += -DCPU_ONLY -DGAPMINER_GPU_HOST

LDFLAGS   += $(OTFLAGS)
LDFLAGS   += $(EXTRA_LDFLAGS)

# Reproducible release flavours. The native build is intentionally separate:
# it may contain instructions unavailable on another CPU.
release-portable:
	$(MAKE) -B -j4 all DBFLAGS="" \
		ENABLE_CLANG_KERNEL=1 \
		ENABLE_CLANG_COLUMN_KERNEL=1 \
		ARCHFLAGS="-march=x86-64 -mtune=generic" \
		EXTRA_CXXFLAGS="-DNDEBUG -flto" \
		EXTRA_LDFLAGS="-flto"
	cp $(BIN)/gapminer$(if $(filter Windows_NT,$(OS)),.exe,) \
	   $(BIN)/gapminer-portable$(if $(filter Windows_NT,$(OS)),.exe,)

release-native:
	$(MAKE) -B -j4 all DBFLAGS="" \
		ENABLE_CLANG_KERNEL=1 \
		ENABLE_CLANG_COLUMN_KERNEL=1 \
		ARCHFLAGS="-march=native -mtune=native" \
		EXTRA_CXXFLAGS="-DNDEBUG -flto" \
		EXTRA_LDFLAGS="-flto"
	cp $(BIN)/gapminer$(if $(filter Windows_NT,$(OS)),.exe,) \
	   $(BIN)/gapminer-native$(if $(filter Windows_NT,$(OS)),.exe,)

# Build native first, then restore portable objects as the working default.
release-both: release-native release-portable

EV_OBJ  = $(SRC)/Evolution/src/C-Utils/Sort/src/sort.o \
					$(SRC)/Evolution/src/C-Utils/Thread-Clients/src/thread-client.o \
					$(SRC)/Evolution/src/C-Utils/Thread-Clients/src/thread-clients.o \
					$(SRC)/Evolution/src/evolution-O3.o
ALL_SRC = $(shell find $(SRC) -type f -name '*.cpp')
ALL_SRC := $(filter-out $(SRC)/GPUFermat.cpp $(SRC)/HybridSieve.cpp $(SRC)/main_cuda.cpp $(SRC)/CudaBenchmarkMain.cpp $(SRC)/gpu/cuda/tests/CudaArchitecturePolicyTest.cpp,$(ALL_SRC))
ALL_OBJ = $(ALL_SRC:%.cpp=%.o)
LEGACY_CUDA_OBJ =
CLANG_KERNEL_OBJ =
ifeq ($(ENABLE_CLANG_KERNEL),1)
CXXFLAGS += -DGAPMINER_HAVE_CLANG_AVX512_KERNEL
CLANG_KERNEL_OBJ = $(SRC)/Prp/Avx512FermatClang.o
ALL_OBJ += $(CLANG_KERNEL_OBJ)
endif
CLANG_COLUMN_KERNEL_OBJ =
ifeq ($(ENABLE_CLANG_COLUMN_KERNEL),1)
CXXFLAGS += -DGAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL
CLANG_COLUMN_KERNEL_OBJ = $(SRC)/Prp/Avx512FermatClangColumn.o
ALL_OBJ += $(CLANG_COLUMN_KERNEL_OBJ)
endif
INTEL_AMS30_OBJ =
INTEL_AMS30_SOURCE = research/intel-ipp-crypto/sources/ippcp/crypto_mb/src/rsa/internal_avx512/ifma_ams52x30_diagonal_mb8.c
INTEL_AMS30_INCLUDE = research/intel-ipp-crypto/sources/ippcp/crypto_mb/include
ifeq ($(ENABLE_INTEL_AMS30),1)
CXXFLAGS += -DGAPMINER_HAVE_INTEL_AMS30
INTEL_AMS30_OBJ = $(SRC)/Prp/IntelAms52x30.o
ALL_OBJ += $(INTEL_AMS30_OBJ)
endif
ALL_DEP = $(ALL_OBJ:%.o=%.d)

$(SRC)/GPUFermat.o:
	@echo "Legacy OpenCL GPUFermat.cpp disabled (CUDA backend active)"

%.o: %.cpp
	$(CC) $(CXXFLAGS) $< -o $@

%.cu.o: %.cu
	$(NVCC) $(NVCCFLAGS) -DUSE_CUDA_BACKEND -c $< -o $@

$(SRC)/Prp/CpuFeatures.o: $(SRC)/Prp/CpuFeatures.cpp
	$(CC) $(CXXFLAGS) -mxsave $< -o $@

$(SRC)/Prp/Avx512Fermat.o: $(SRC)/Prp/Avx512Fermat.cpp
	$(CC) $(CXXFLAGS) \
	      -mavx512f -mavx512dq -mavx512ifma $< -o $@

$(SRC)/Prp/Avx512FermatClang.o: $(SRC)/Prp/Avx512Fermat.cpp
	$(CLANGXX) $(filter-out -flto --param max-inline-insns-single=1000,$(CXXFLAGS)) \
	      -DGAPMINER_AVX512_CLANG_VARIANT \
	      -mllvm -unroll-threshold=100000 \
	      -mavx512f -mavx512dq -mavx512ifma $< -o $@

$(SRC)/Prp/Avx512FermatClangColumn.o: $(SRC)/Prp/Avx512Fermat.cpp
	$(CLANGXX) $(filter-out -flto --param max-inline-insns-single=1000,$(CXXFLAGS)) \
	      -DGAPMINER_AVX512_CLANG_COLUMN_VARIANT \
	      -DGAPMINER_AVX512_COLUMN_SQUARE \
	      -mllvm -unroll-threshold=100000 \
	      -mavx512f -mavx512dq -mavx512ifma $< -o $@

$(SRC)/Prp/IntelAms52x30.o: $(INTEL_AMS30_SOURCE)
	$(EV_CC) -c $(OTFLAGS) -DNDEBUG -D_MBX=2 \
	      -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512ifma \
	      -I$(INTEL_AMS30_INCLUDE) $< -o $@

evolution:
	$(MAKE) -C $(SRC)/Evolution evolution-O3 \
		CC="$(EV_CC)" OTFLAGS="$(OTFLAGS)"

compile: $(ALL_OBJ) $(LEGACY_CUDA_OBJ) evolution

prepare:
	@mkdir -p bin

link: prepare compile

benchmark-cpu-crt: prepare \
		$(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o $(SRC)/GapCandidate.o \
		$(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
		$(INTEL_AMS30_OBJ) \
		$(CLANG_KERNEL_OBJ) \
		$(CLANG_COLUMN_KERNEL_OBJ) \
		$(SRC)/CombinedCrt/CombinedCrtSieve.o \
		$(SRC)/CombinedCrt/ModuloEventSearch.o \
		$(SRC)/Opts.o $(SRC)/utils.o $(SRC)/PoWCore/src/PoW.o \
		$(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o
	$(CC) -std=gnu++11 -fpermissive -DCPU_ONLY \
	      $(if $(CLANG_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_AVX512_KERNEL,) \
	      $(if $(CLANG_COLUMN_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL,) \
	      $(if $(INTEL_AMS30_OBJ),-DGAPMINER_HAVE_INTEL_AMS30,) \
	      $(OTFLAGS) tools/cpu-crt-bench.cpp \
	      $(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o $(SRC)/GapCandidate.o \
	      $(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
	      $(INTEL_AMS30_OBJ) \
	      $(CLANG_KERNEL_OBJ) \
	      $(CLANG_COLUMN_KERNEL_OBJ) \
	      $(SRC)/CombinedCrt/CombinedCrtSieve.o \
	      $(SRC)/CombinedCrt/ModuloEventSearch.o \
	      $(SRC)/Opts.o $(SRC)/utils.o $(SRC)/PoWCore/src/PoW.o \
	      $(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o \
	      $(LDFLAGS) -o $(BIN)/cpu-crt-bench

benchmark-horizon-b06-cpu: prepare \
		$(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o $(SRC)/GapCandidate.o \
		$(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
		$(INTEL_AMS30_OBJ) \
		$(CLANG_KERNEL_OBJ) \
		$(CLANG_COLUMN_KERNEL_OBJ) \
		$(SRC)/CombinedCrt/CombinedCrtSieve.o \
		$(SRC)/CombinedCrt/ModuloEventSearch.o \
		$(SRC)/ResultJournal.o $(SRC)/BlockHeader.o \
		$(SRC)/utils.o $(SRC)/PoWCore/src/PoW.o \
		$(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o
	$(CC) -std=gnu++11 -fpermissive -DCPU_ONLY \
	      $(if $(CLANG_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_AVX512_KERNEL,) \
	      $(if $(CLANG_COLUMN_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL,) \
	      $(if $(INTEL_AMS30_OBJ),-DGAPMINER_HAVE_INTEL_AMS30,) \
	      $(OTFLAGS) tools/horizon-b06-cpu-crt-replay.cpp \
	      $(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o $(SRC)/GapCandidate.o \
	      $(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
	      $(INTEL_AMS30_OBJ) \
	      $(CLANG_KERNEL_OBJ) \
	      $(CLANG_COLUMN_KERNEL_OBJ) \
	      $(SRC)/CombinedCrt/CombinedCrtSieve.o \
	      $(SRC)/CombinedCrt/ModuloEventSearch.o \
	      $(SRC)/ResultJournal.o $(SRC)/BlockHeader.o \
	      $(SRC)/utils.o $(SRC)/PoWCore/src/PoW.o \
	      $(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o \
	      $(LDFLAGS) -o $(BIN)/horizon-b06-cpu-crt-replay

benchmark-fermat-kernels: prepare
	$(CC) -std=gnu++11 $(OTFLAGS) tools/fermat-kernel-bench.cpp \
	      -lgmp -lcrypto -o $(BIN)/fermat-kernel-bench

benchmark-avx512-paired: prepare \
		$(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
		$(INTEL_AMS30_OBJ) $(CLANG_KERNEL_OBJ)
	$(CC) -std=gnu++11 $(OTFLAGS) -mxsave \
	      $(if $(INTEL_AMS30_OBJ),-DGAPMINER_HAVE_INTEL_AMS30,) \
	      $(if $(CLANG_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_AVX512_KERNEL,) \
	      tools/avx512-paired-bench.cpp \
	      $(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
	      $(INTEL_AMS30_OBJ) $(CLANG_KERNEL_OBJ) \
	      -lgmp -o $(BIN)/avx512-paired-bench
	$(BIN)/avx512-paired-bench

benchmark-stateful-crt-kernel: prepare \
		$(SRC)/CombinedCrt/CombinedCrtSieve.o \
		$(SRC)/CombinedCrt/ModuloEventSearch.o
	$(CC) -std=gnu++11 $(OTFLAGS) \
	      tools/stateful-crt-kernel-bench.cpp \
	      $(SRC)/CombinedCrt/CombinedCrtSieve.o \
	      $(SRC)/CombinedCrt/ModuloEventSearch.o \
	      -o $(BIN)/stateful-crt-kernel-bench

test-packed-candidate-scan: prepare
	$(CC) -std=gnu++11 $(OTFLAGS) \
	      tools/packed-candidate-scan-test.cpp \
	      -o $(BIN)/packed-candidate-scan-test
	$(BIN)/packed-candidate-scan-test

test-gap-candidate-lazy-start: prepare $(SRC)/GapCandidate.o
	$(CC) -std=gnu++11 $(OTFLAGS) \
	      tools/gap-candidate-lazy-start-test.cpp \
	      $(SRC)/GapCandidate.o -lgmp \
	      -o $(BIN)/gap-candidate-lazy-start-test
	$(BIN)/gap-candidate-lazy-start-test

test-avx512-fermat: prepare \
		$(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
		$(INTEL_AMS30_OBJ) \
		$(CLANG_KERNEL_OBJ) \
		$(CLANG_COLUMN_KERNEL_OBJ)
	$(CC) -std=gnu++11 $(OTFLAGS) -mxsave \
	      $(if $(CLANG_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_AVX512_KERNEL,) \
	      $(if $(CLANG_COLUMN_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL,) \
	      $(if $(INTEL_AMS30_OBJ),-DGAPMINER_HAVE_INTEL_AMS30,) \
	      tools/avx512-fermat-test.cpp \
	      $(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
	      $(INTEL_AMS30_OBJ) \
	      $(CLANG_KERNEL_OBJ) \
	      $(CLANG_COLUMN_KERNEL_OBJ) \
	      -lgmp -o $(BIN)/avx512-fermat-test
	$(BIN)/avx512-fermat-test

test-combined-crt: prepare \
		$(SRC)/CombinedCrt/CombinedCrtSieve.o \
		$(SRC)/CombinedCrt/ModuloEventSearch.o
	$(CC) -std=gnu++11 $(OTFLAGS) \
	      tools/combined-crt-test.cpp \
	      $(SRC)/CombinedCrt/CombinedCrtSieve.o \
	      $(SRC)/CombinedCrt/ModuloEventSearch.o \
	      -o $(BIN)/combined-crt-test
	$(BIN)/combined-crt-test

test-mining-config: prepare $(SRC)/Opts.o $(SRC)/MiningConfig.o \
		$(SRC)/Prp/CpuFeatures.o
	$(CC) -std=gnu++11 -O2 tools/mining-config-test.cpp \
	      $(SRC)/Opts.o $(SRC)/MiningConfig.o $(SRC)/Prp/CpuFeatures.o \
	      -mxsave \
	      -pthread -o $(BIN)/mining-config-test
	$(BIN)/mining-config-test

test-prime-table: prepare $(SRC)/PoWCore/src/Sieve.o \
		$(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
		$(SRC)/utils.o
	$(CC) -std=gnu++11 -O2 tools/prime-table-test.cpp \
	      $(SRC)/PoWCore/src/Sieve.o \
	      $(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
	      $(SRC)/utils.o \
	      -lcrypto -lmpfr -lgmp -pthread -o $(BIN)/prime-table-test
	$(BIN)/prime-table-test

test-crt-offset-optimizer: prepare $(SRC)/CrtOffsetOptimizer.o
	$(CC) -std=gnu++11 -O2 tools/crt-offset-optimizer-test.cpp \
	      $(SRC)/CrtOffsetOptimizer.o -pthread \
	      -o $(BIN)/crt-offset-optimizer-test
	$(BIN)/crt-offset-optimizer-test

test-autotuner-profile: prepare \
		$(SRC)/CpuCrtAutotuner.o $(SRC)/CpuCrtBenchmark.o \
		$(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o \
		$(SRC)/GapCandidate.o \
		$(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
		$(CLANG_KERNEL_OBJ) \
		$(CLANG_COLUMN_KERNEL_OBJ) \
		$(INTEL_AMS30_OBJ) \
		$(SRC)/CombinedCrt/CombinedCrtSieve.o \
		$(SRC)/CombinedCrt/ModuloEventSearch.o \
		$(SRC)/MiningConfig.o $(SRC)/Opts.o $(SRC)/utils.o \
		$(SRC)/PoWCore/src/PoW.o \
		$(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o
	$(CC) -std=gnu++11 -fpermissive -DCPU_ONLY \
	      $(if $(CLANG_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_AVX512_KERNEL,) \
	      $(if $(CLANG_COLUMN_KERNEL_OBJ),-DGAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL,) \
	      $(if $(INTEL_AMS30_OBJ),-DGAPMINER_HAVE_INTEL_AMS30,) \
	      $(OTFLAGS) \
	      tools/autotuner-profile-test.cpp \
	      $(SRC)/CpuCrtAutotuner.o $(SRC)/CpuCrtBenchmark.o \
	      $(SRC)/ChineseSet.o $(SRC)/ChineseSieve.o \
	      $(SRC)/GapCandidate.o \
	      $(SRC)/Prp/CpuFeatures.o $(SRC)/Prp/Avx512Fermat.o \
	      $(CLANG_KERNEL_OBJ) \
	      $(CLANG_COLUMN_KERNEL_OBJ) \
	      $(INTEL_AMS30_OBJ) \
	      $(SRC)/CombinedCrt/CombinedCrtSieve.o \
	      $(SRC)/CombinedCrt/ModuloEventSearch.o \
	      $(SRC)/MiningConfig.o $(SRC)/Opts.o $(SRC)/utils.o \
	      $(SRC)/PoWCore/src/PoW.o \
	      $(SRC)/PoWCore/src/PoWUtils.o $(SRC)/PoWCore/src/Sieve.o \
	      $(LDFLAGS) -o $(BIN)/autotuner-profile-test
	$(BIN)/autotuner-profile-test

crt-offset-optimize: prepare \
		$(SRC)/ChineseRemainder.o $(SRC)/ChineseSet.o \
		$(SRC)/CrtOffsetOptimizer.o $(SRC)/utils.o \
		$(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
		$(SRC)/PoWCore/src/Sieve.o
	$(CC) -std=gnu++11 $(OTFLAGS) \
	      tools/crt-offset-optimize.cpp \
	      $(SRC)/ChineseRemainder.o $(SRC)/ChineseSet.o \
	      $(SRC)/CrtOffsetOptimizer.o $(SRC)/utils.o \
	      $(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
	      $(SRC)/PoWCore/src/Sieve.o \
	      -lcrypto -lmpfr -lgmp -pthread \
	      -o $(BIN)/crt-offset-optimize-next

ifeq ($(OS),Windows_NT)
test-gpu-crt-empty-row: prepare compile
	mkdir -p $(BIN)/gpu-empty-row-test
	$(CC) -std=gnu++11 -Wall -Wextra -Werror -O2 -shared \
	      -DGM_GPU_EMPTY_ROW_PLUGIN -Isrc/gpu/plugin/v2 \
	      tools/gpu-crt-empty-row-regression.cpp \
	      -o $(BIN)/gpu-empty-row-test/empty-row-v2.dll
	$(CC) -std=gnu++11 -Wall -Wextra -Werror \
	      -Wno-error=overloaded-virtual -O2 \
	      -DCPU_ONLY -DGAPMINER_GPU_HOST \
	      tools/gpu-crt-empty-row-regression.cpp \
	      $(filter-out $(SRC)/main.o,$(ALL_OBJ)) $(EV_OBJ) \
	      $(LDFLAGS) \
	      -o $(BIN)/gpu-crt-empty-row-regression
	GAPMINER_DISABLE_RESULT_JOURNAL=1 \
	$(BIN)/gpu-crt-empty-row-regression \
	      $(BIN)/gpu-empty-row-test/empty-row-v2.dll
else
test-gpu-crt-empty-row:
	@echo "GPU-CRT empty-row regression is Windows-only"
endif

test-canonical-gpu-crt-replay: prepare \
		$(SRC)/gpu/GapcoinTrunkPowValidGate.o \
		$(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
		$(SRC)/utils.o
	$(CC) -std=gnu++11 -Wall -Wextra -Werror -O2 \
	      tools/canonical-gpu-crt-replay.cpp \
	      $(SRC)/gpu/GapcoinTrunkPowValidGate.o \
	      $(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
	      $(SRC)/utils.o -lcrypto -lmpfr -lgmp \
	      -o $(BIN)/canonical-gpu-crt-replay
	$(BIN)/canonical-gpu-crt-replay

test-result-journal: prepare \
		$(SRC)/ResultJournal.o \
		$(SRC)/CrtGeometryIdentity.o \
		$(SRC)/BlockHeader.o $(SRC)/utils.o \
		$(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o
	$(CC) -std=gnu++11 -Wall -Wextra -Werror -O2 \
	      tools/result-journal-regression.cpp \
	      $(SRC)/ResultJournal.o $(SRC)/CrtGeometryIdentity.o \
	      $(SRC)/BlockHeader.o $(SRC)/utils.o \
	      $(SRC)/PoWCore/src/PoW.o $(SRC)/PoWCore/src/PoWUtils.o \
	      -lcrypto -lmpfr -lgmp -pthread \
	      -o $(BIN)/result-journal-regression
	$(BIN)/result-journal-regression

test-r5-cross-branch-contract: prepare compile
	$(CC) -std=gnu++11 -Wall -Wextra -Werror -O2 \
	      tools/r5-cross-branch-contract-test.cpp \
	      $(filter-out $(SRC)/main.o $(SRC)/Prp/Avx512Fermat.o,$(ALL_OBJ)) \
	      $(EV_OBJ) $(LDFLAGS) \
	      -o $(BIN)/r5-cross-branch-contract-test
	$(BIN)/r5-cross-branch-contract-test $(BIN)

ifeq ($(OS),Windows_NT)
test-gpu-crt-canonical-cuda-replay: prepare \
		$(SRC)/gpu/plugin/v2/GpuExecutorLoader.o \
		$(SRC)/gpu/plugin/v2/GpuJobBuilder.o
	$(CC) -std=gnu++11 -Wall -Wextra -Werror -O2 \
	      tools/gpu-crt-canonical-cuda-replay.cpp \
	      $(SRC)/gpu/plugin/v2/GpuExecutorLoader.o \
	      $(SRC)/gpu/plugin/v2/GpuJobBuilder.o \
	      $(LDFLAGS) \
	      -o $(BIN)/gpu-crt-canonical-cuda-replay
else
test-gpu-crt-canonical-cuda-replay:
	@echo "GPU-CRT canonical CUDA replay is Windows-only"
endif

clean:
	rm -rf $(BIN)
	rm -f $(ALL_OBJ) $(ALL_DEP)
	$(MAKE) -C $(SRC)/Evolution clean

-include $(ALL_DEP)

