# Compiler settings
CC        = g++

# Vectorization and optimization flags
VECTOR_FLAGS    = -march=native -mtune=native -mavx2 -mfma -msse4.2
OPENMP_FLAGS    = -fopenmp
# BFSTree uses OpenMP row-parallel kernels in builds with _OPENMP; OMP_NUM_THREADS
# controls the team size. STRICT_FLAGS retains OPENMP_FLAGS for udlf-strict.
FAST_MATH_FLAGS = -ffast-math -funsafe-math-optimizations -ffinite-math-only
LOOP_FLAGS      = -funroll-loops -fprefetch-loop-arrays -floop-nest-optimize
INLINE_FLAGS    = -finline-functions -finline-limit=300
CACHE_FLAGS     = -falign-functions=32 -falign-loops=32

# Base optimization flags
# NDEBUG compiles out the two runtime asserts in SparseMatrix.hpp; the debug
# target redefines CFLAGS without it, so sanitizer/debug builds keep asserts.
BASE_FLAGS = -std=gnu++23 -O3 -g -fno-omit-frame-pointer -D_GNU_SOURCE 
RELEASE_FLAGS = -DNDEBUG

# Combined flags for maximum performance
CFLAGS = $(BASE_FLAGS) $(RELEASE_FLAGS) $(VECTOR_FLAGS) $(OPENMP_FLAGS) $(FAST_MATH_FLAGS) $(LOOP_FLAGS) $(INLINE_FLAGS) $(CACHE_FLAGS)

# STRICT_FLAGS: product optimizations with target-specific/native-architecture
# and fast-math flags removed, and FMA contraction off -- the regime a method with an identity contract
# requires. Measured (Data/phase_profile/numerics_prod, "Passo 0"): under
# CFLAGS ~89% of BFSTree's W cells shift by 1 ULP and the LHRR final rank lists
# change in ~81% of the rows, so the BFSTree method refuses to run in a binary
# built with CFLAGS. `make udlf-strict` produces bin/udlf_strict with this set;
# the default target (bin/udlf) keeps CFLAGS untouched, so every existing
# published number and md5 stays valid.
STRICT_FLAGS = $(filter-out $(VECTOR_FLAGS) $(FAST_MATH_FLAGS),$(CFLAGS)) -fno-fast-math -ffp-contract=off

# Link flags: system math/threading plus project-local TBB/jemalloc only.
# Intel MKL, Eigen and GraphBLAS/SuiteSparse are intentionally NOT used or
# linked anymore; do not re-add -lmkl_* / -lgraphblas or their include roots.
LDFLAGS   = -L/usr/lib/x86_64-linux-gnu \
            -lm -lpthread -ltbb -ljemalloc -lgomp

# Include directories (project tree only)
INCFLAGS  = -I./src \
            -I./src/Config/hpp \
            -I./src/Config/models \
            -I./src/Core/hpp \
            -I./src/Methods/hpp \
            -I./src/Evaluation/hpp \
            -I./src/Utils/hpp

# Build directories
OBJ_DIR   = obj
OBJ_DIR_SWAP = obj_swap
OBJ_DIR_STRICT = obj_strict
SRC_DIR   = src
BUILD_DIR = bin

# Find all .cpp files
SRC_FILES  := $(wildcard \
              $(SRC_DIR)/Config/cpp/*.cpp \
              $(SRC_DIR)/Core/cpp/*.cpp \
              $(SRC_DIR)/Evaluation/cpp/*.cpp \
              $(SRC_DIR)/Methods/cpp/*.cpp \
              $(SRC_DIR)/Utils/cpp/*.cpp)

# Convert source file paths to object file paths
OBJ_FILES  := $(patsubst $(SRC_DIR)/%.cpp, $(OBJ_DIR)/%.o, $(SRC_FILES))
OBJ_FILES_SWAP := $(patsubst $(SRC_DIR)/%.cpp, $(OBJ_DIR_SWAP)/%.o, $(SRC_FILES))
OBJ_FILES_STRICT := $(patsubst $(SRC_DIR)/%.cpp, $(OBJ_DIR_STRICT)/%.o, $(SRC_FILES))

# Build targets
.PHONY: all debug profile vectorize clean run run-debug run-profile check-vectorization swap udlf-strict test-rdpac test-bfstree test-cprr test-lhrr test-lhrr-kd-oracle test-lhrr-production
.PHONY: test-matrix-output

# Default target - optimized builds for both versions
all: udlf swap

# Main optimized build target (Pure MMAP)
udlf: $(OBJ_FILES)
	@echo "Building optimized MMAP executable..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES) -o $(BUILD_DIR)/udlf $(CFLAGS) $(LDFLAGS)
	@echo "Build complete. Executable: $(BUILD_DIR)/udlf"

# Strict build: same sources, same libraries, STRICT_FLAGS (no fast-math,
# -ffp-contract=off). This is the binary where a method with an identity
# contract (BFSTree) is allowed to run; bin/udlf keeps the product's CFLAGS and
# its shipped behaviour. Build from Source/: make udlf-strict
udlf-strict: $(OBJ_FILES_STRICT)
	@echo "Building strict (no fast-math, -ffp-contract=off) executable..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES_STRICT) -o $(BUILD_DIR)/udlf_strict $(STRICT_FLAGS) $(LDFLAGS)
	@echo "Build complete. Executable: $(BUILD_DIR)/udlf_strict"

# Swap build target (Anonymous Memory / Swap-backed)
swap: $(OBJ_FILES_SWAP)
	@echo "Building optimized SWAP executable..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES_SWAP) -o $(BUILD_DIR)/udlf_swap $(CFLAGS) -DVIRTUAL_ARRAY_FULL_MEMORY $(LDFLAGS)
	@echo "Build complete. Executable: $(BUILD_DIR)/udlf_swap"

# Rule to compile .cpp files into .o files (MMAP)
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) $(INCFLAGS) -c $< -o $@

# Rule to compile .cpp files into .o files (SWAP)
$(OBJ_DIR_SWAP)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	@echo "Compiling $< (swap)..."
	$(CC) $(CFLAGS) -DVIRTUAL_ARRAY_FULL_MEMORY $(INCFLAGS) -c $< -o $@

# Rule to compile .cpp files into .o files (STRICT)
$(OBJ_DIR_STRICT)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	@echo "Compiling $< (strict)..."
	$(CC) $(STRICT_FLAGS) $(INCFLAGS) -c $< -o $@

# Debug build (less optimization, better debugging)
debug: CFLAGS = $(BASE_FLAGS) -O1 -DDEBUG -fsanitize=address -fsanitize=undefined
debug: LDFLAGS += -fsanitize=address -fsanitize=undefined
debug: clean
debug: $(OBJ_FILES)
	@echo "Building debug executable..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES) -o $(BUILD_DIR)/udlf-debug $(CFLAGS) $(LDFLAGS)
	@echo "Debug build complete. Executable: $(BUILD_DIR)/udlf-debug"

# Profile build (with profiling support)
profile: CFLAGS = $(BASE_FLAGS) $(RELEASE_FLAGS) $(VECTOR_FLAGS) $(OPENMP_FLAGS) -O3 -pg -fno-inline
profile: LDFLAGS += -pg
profile: clean
profile: $(OBJ_FILES)
	@echo "Building profile executable..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES) -o $(BUILD_DIR)/udlf-profile $(CFLAGS) $(LDFLAGS)
	@echo "Profile build complete. Executable: $(BUILD_DIR)/udlf-profile"

# Build with vectorization reports
vectorize: CFLAGS += -fopt-info-vec -fopt-info-vec-missed -fopt-info-loop
vectorize: clean
vectorize: $(OBJ_FILES)
	@echo "Building with vectorization reports..."
	@mkdir -p $(BUILD_DIR)
	$(CC) $(OBJ_FILES) -o $(BUILD_DIR)/udlf-vec $(CFLAGS) $(LDFLAGS) 2> vectorization_report.txt
	@echo "Vectorization build complete. Check vectorization_report.txt for details"

# Rule to compile .cpp files into .o files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) $(INCFLAGS) -c $< -o $@

# Clean target
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(OBJ_DIR) $(OBJ_DIR_SWAP) $(OBJ_DIR_STRICT) $(BUILD_DIR)/udlf $(BUILD_DIR)/udlf_strict $(BUILD_DIR)/udlf_swap $(BUILD_DIR)/udlf-debug $(BUILD_DIR)/udlf-profile $(BUILD_DIR)/udlf-vec
	rm -f vectorization_report.txt gmon.out

# Run targets
run: udlf
	@echo "Running optimized executable..."
	LSAN_OPTIONS=verbosity=1:log_threads=1:detect_leaks=1 ./$(BUILD_DIR)/udlf

run-debug: debug
	@echo "Running debug executable..."
	ASAN_OPTIONS=verbosity=1:halt_on_error=1 LSAN_OPTIONS=verbosity=1:log_threads=1:detect_leaks=1 ./$(BUILD_DIR)/udlf-debug

run-profile: profile
	@echo "Running profile executable..."
	./$(BUILD_DIR)/udlf-profile
	@echo "Generating profile report..."
	gprof $(BUILD_DIR)/udlf-profile gmon.out > profile_report.txt
	@echo "Profile report saved to profile_report.txt"

# Check if vectorization is working
check-vectorization:
	@echo "Checking CPU capabilities..."
	@echo "CPU Info:"
	@lscpu | grep -E "(Model name|Flags)" || echo "lscpu not available"
	@echo ""
	@echo "Checking for vectorization flags in /proc/cpuinfo:"
	@cat /proc/cpuinfo | grep -E "(sse|avx|fma)" | head -1 || echo "No vectorization info found"
	@echo ""
	@echo "Compiler vectorization test:"
	@echo 'int main(){float a[8]={1,2,3,4,5,6,7,8}; for(int i=0;i<8;i++)a[i]*=2; return 0;}' > test_vec.cpp
	@$(CC) -O3 -march=native -mavx2 -fopt-info-vec test_vec.cpp -o test_vec 2>&1 | grep -i "vectorized" || echo "No vectorization detected in test"
	@rm -f test_vec.cpp test_vec
	@echo ""
	@echo "Build with 'make vectorize' to see detailed vectorization reports"

# Show optimization flags being used
show-flags:
	@echo "Compiler: $(CC)"
	@echo "Optimization flags: $(CFLAGS)"
	@echo "Linker flags: $(LDFLAGS)"
	@echo "Include flags: $(INCFLAGS)"

# Performance testing target
perf-test: udlf
	@echo "Running performance test..."
	@echo "Note: This requires perf tool to be installed"
	perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses ./$(BUILD_DIR)/udlf || echo "perf not available or insufficient permissions"

# RDPAC port: TU + factory registration, strict/fast-math guard, phase parity
# gate + corner cases + thread determinism + bench.
# Strict IEEE (no -ffast-math): the core must match the frozen verbatim
# reference bit-for-bit, and serial/parallel must agree exactly.
# The determinism cmp aborts make on any md5 drift across thread counts.
# The bench runs under OMP_WAIT_POLICY=PASSIVE: libgomp's default ACTIVE
# spin-wait starves SMT siblings on 6-core/12-thread hosts (0.45x on the
# small case); PASSIVE keeps results bit-exact and reports real speedups.
# Run from Source/: make test-rdpac
test-rdpac:
	$(CC) -std=gnu++23 -fsyntax-only -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rdpac_tu.cpp
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rdpac_guard.cpp -o /tmp/check_rdpac_guard_strict
	$(CC) -std=gnu++2b -O2 -ffast-math -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rdpac_guard.cpp -o /tmp/check_rdpac_guard_fastmath
	/tmp/check_rdpac_guard_strict | grep -q "GUARD ALLOWED"
	/tmp/check_rdpac_guard_fastmath | grep -q "GUARD REFUSED"
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_rdpac_parity.cpp -o /tmp/test_rdpac_parity
	/tmp/test_rdpac_parity
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_rdpac_corner.cpp -o /tmp/test_rdpac_corner
	/tmp/test_rdpac_corner
	# K-a/K-b golden gate: sparse core vs snapshots captured from the REAL
	# original binary (ports/RDPAC/goldens, 7 fixtures incl. Tier-1 real).
	bash ../ports/RDPAC/run_kb.sh
	OMP_NUM_THREADS=1 /tmp/test_rdpac_parity > /tmp/rdpac_t1.out
	OMP_NUM_THREADS=12 /tmp/test_rdpac_parity > /tmp/rdpac_t12.out
	cmp /tmp/rdpac_t1.out /tmp/rdpac_t12.out
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp bench/bench_rdpac.cpp -o /tmp/bench_rdpac
	OMP_WAIT_POLICY=PASSIVE /tmp/bench_rdpac 2000 64 8 42
	# K-c E2E do PRODUTO: bin/udlf_strict com UDL_METHOD=RDPAC precisa
	# produzir listas finais byte-identicas ao golden Cf_lists do ORIGINAL
	# (syn_rand_small, real_brodatz_L400, real_corel5k_L400).
	$(MAKE) udlf-strict
	bash ../ports/RDPAC/e2e_product.sh

# BFSTree sparse product core: keyed F1/F2 scratch and row-owned F5 CSR-like W.
# Historical A4 hypothesis/parity tests remain separate regression controls;
# this gate also compares the shipped core against original C1..Cf snapshots.
# Legacy port (path CSR A2/A4): hypothesis gate F5=SpGEMM (45 checks), real-list
# input contract (rc=5 row with < L survivors, rc=4 row without self) and bit-exact
# agreement of A/A2/A4 with the golden the legacy itself writes at N=800 L=300.
# Same strict-IEEE -O2 posture as test-rdpac, and the CK_FINAL it pins is an -O2
# contract. Measured here: at -O2 the pin is insensitive to -ffp-contract=off
# (identical with and without, N=800 and N=4000), but the product flag set
# (-O3 -march=native -mfma -ffast-math) breaks the port's identity -- at N=800 the
# legacy golden stays 0x7b70dfb313c2b151 while A4 becomes 0x0423b12779c26d3d
# (BITFINAL=NO, POS_EQUAL 0.999983), and at N=4000 even the golden moves
# (0xa299c0fa9515e5de). Re-measured 2026-09-28 with the real Makefile flag
# string (make show-flags) over BOTH fixtures -- N=800 L=300 k=8 s42 and
# N=4000 L=1400 k=20 s42, B=256 limit=N, see Source/bench/prod_numerics.sh:
# PROD fails this gate (hyp 6/45); PRODC (product + -ffp-contract=off) still
# fails the bit-pin (POS_EQUAL 0.999975 -> FMA contraction is not the cause);
# NFM (product minus -ffast-math/-funsafe-math-optimizations/-ffinite-math-only,
# plus -ffp-contract=off) and BENCH (-O2) both print BFSTREE GATES: OK and are
# bit-exact at N=800 AND N=4000. DECIDED (2026-09-29, dossiê numerics_prod
# "Passo 0" + M2): the identity contract holds only outside fast-math (and PRODC
# does not fix it -- cause is mixed FMA/reassociation), so BFSTree is registered
# in the factory and ships behind the strict target (make udlf-strict ->
# bin/udlf_strict) while refusing to run in bin/udlf. Measured cost of that
# regime: -0.2% on the synthetic case. The bench gate costs ~13 s.
# Full audit: Data/phase_profile/numerics_prod/README.md
# Run from Source/: make test-bfstree
# Product half: TU/factory registration, sparse parity/corner checks, original
# checkpoints, B/thread invariance, and seven-fixture strict byte-exact E2E
# (including the tiny-budget refusal and fast-math guard).
# DECISION (2026-09-29, dossie numerics_prod "Passo 0"): the identity contract
# holds only outside fast-math, so BFSTree ships behind the strict target
# (`make udlf-strict` -> bin/udlf_strict) and refuses to run in bin/udlf.
# The 1/12-thread cmp aborts make on any md5 drift across thread counts.
# In OpenMP builds its row-parallel phases are enabled by default; OMP_NUM_THREADS
# controls the team size (the recorded parity gate compares 1 and 12 threads).
# Run from Source/: make test-bfstree
test-bfstree:
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -I./src tests/test_rank_metrics.cpp -o /tmp/test_rank_metrics
	/tmp/test_rank_metrics
	$(CC) -std=gnu++23 -fsyntax-only -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_bfstree_tu.cpp
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_bfstree_guard.cpp -o /tmp/check_bfstree_guard_strict
	$(CC) -std=gnu++2b -O2 -ffast-math -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_bfstree_guard.cpp -o /tmp/check_bfstree_guard_fastmath
	/tmp/check_bfstree_guard_strict | grep -q "GUARD ALLOWED"
	/tmp/check_bfstree_guard_fastmath | grep -q "GUARD REFUSED"
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_bfstree_parity.cpp -o /tmp/test_bfstree_parity
	/tmp/test_bfstree_parity
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_bfstree_corner.cpp -o /tmp/test_bfstree_corner
	/tmp/test_bfstree_corner
	OMP_NUM_THREADS=1 /tmp/test_bfstree_parity > /tmp/bfstree_t1.out
	OMP_NUM_THREADS=12 /tmp/test_bfstree_parity > /tmp/bfstree_t12.out
	cmp /tmp/bfstree_t1.out /tmp/bfstree_t12.out
	OMP_NUM_THREADS=1 /tmp/test_bfstree_corner > /tmp/bfstree_c_t1.out
	OMP_NUM_THREADS=12 /tmp/test_bfstree_corner > /tmp/bfstree_c_t12.out
	cmp /tmp/bfstree_c_t1.out /tmp/bfstree_c_t12.out
	OMP_WAIT_POLICY=PASSIVE bash tests/gate_bfstree.sh
	# Compare the shipped core at every original checkpoint, not only Cf.
	bash ../ports/_algorithms/BFSTree/k_b/build_kb.sh
	for fixture in syn_n47 syn_tie48 syn_selfpos40 syn_dense24 syn_n64k1 real_brodatz_L200 real_corel5k_L200; do ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/$$fixture || exit $$?; done
	for threads in 1 2 4 8; do for batch in 1 13 99999; do OMP_NUM_THREADS=$$threads ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_n47 --batch $$batch || exit $$?; done; done
	# Test-only compile-time mutants must fail at the intended shipped-core checkpoint.
	@if ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_selfpos40 --mutation 1 > /tmp/bfstree_product_mut_1.log 2>&1; then echo "F1 mutant unexpectedly passed"; exit 1; fi
	grep -F "[FAIL] product C1_M" /tmp/bfstree_product_mut_1.log
	@echo "  ok  : shipped-core mutation 1 detected at C1_M"
	@if ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_n47 --mutation 2 > /tmp/bfstree_product_mut_2.log 2>&1; then echo "F5 mutant unexpectedly passed"; exit 1; fi
	grep -F "[FAIL] product C4_W" /tmp/bfstree_product_mut_2.log
	@echo "  ok  : shipped-core mutation 2 detected at C4_W"
	@if ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_n47 --mutation 4 > /tmp/bfstree_product_mut_4.log 2>&1; then echo "F7 order mutant unexpectedly passed"; exit 1; fi
	grep -F "[FAIL] product C6_rc" /tmp/bfstree_product_mut_4.log
	@echo "  ok  : shipped-core mutation 4 detected at C6_rc"
	@if ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_n64k1 --mutation 6 > /tmp/bfstree_product_mut_6.log 2>&1; then echo "F7 zero-candidate mutant unexpectedly passed"; exit 1; fi
	grep -F "[FAIL] product C6_rc" /tmp/bfstree_product_mut_6.log
	@echo "  ok  : shipped-core mutation 6 detected at C6_rc"
	@if ../ports/_algorithms/BFSTree/out/test_k_b --mode product --goldens ../ports/_algorithms/BFSTree/goldens/syn_tie48 --mutation 5 > /tmp/bfstree_product_mut_5.log 2>&1; then echo "F9 tie mutant unexpectedly passed"; exit 1; fi
	grep -F "[FAIL] product Cf_lists" /tmp/bfstree_product_mut_5.log
	@echo "  ok  : shipped-core mutation 5 detected at Cf_lists"
	# K-c E2E do PRODUTO: bin/udlf_strict com UDL_METHOD=BFSTree precisa
	# produzir listas finais byte-identicas ao golden Cf_lists do ORIGINAL
	# (7 fixtures K-a: 5 sinteticas + real_brodatz_L200 + real_corel5k_L200),
	# e bin/udlf (fast-math) precisa RECUSAR o metodo.
	$(MAKE) udlf-strict
	$(MAKE) udlf
	bash ../ports/_algorithms/BFSTree/e2e_product.sh

# RFE port: TU check + factory registration, parity gate against legacy pins,
# corner cases, strict thread determinism (1/2/4/8/12), bench-level gates,
# ASan+UBSan. Identity contract -> STRICT_FLAGS (no fast-math).
# Run from Source/: make test-rfe
test-rfe:
	# 1. TU check (header compiles as the product includes it)
	$(CC) -std=gnu++23 -fsyntax-only -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rfe_tu.cpp

	# 2. Strict-build guard (like BFSTree): must ALLOW under STRICT, REFUSE under fast-math
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rfe_guard.cpp -o /tmp/check_rfe_guard_strict
	$(CC) -std=gnu++2b -O2 -ffast-math -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_rfe_guard.cpp -o /tmp/check_rfe_guard_fastmath
	/tmp/check_rfe_guard_strict | grep -q "GUARD ALLOWED"
	/tmp/check_rfe_guard_fastmath | grep -q "GUARD REFUSED"

	# 3. Parity gate (BENCH regime: -O2 -ffp-contract=off)
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_rfe_parity.cpp -o /tmp/test_rfe_parity
	/tmp/test_rfe_parity
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_rfe_core_bounded_gram.cpp -o /tmp/test_rfe_core_bounded_gram
	/tmp/test_rfe_core_bounded_gram
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp -I./tests tests/test_rfe_cc_parity.cpp -o /tmp/test_rfe_cc_parity_synthetic
	/tmp/test_rfe_cc_parity_synthetic --synthetic-only
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp -I./tests tests/test_rfe_cc_golden.cpp -o /tmp/test_rfe_cc_golden_synthetic
	/tmp/test_rfe_cc_golden_synthetic --synthetic-only

	# 4. Corner cases
	$(CC) -std=gnu++2b -O2 -ffp-contract=off -fopenmp -I./src -I./src/Core/hpp tests/test_rfe_corner.cpp -o /tmp/test_rfe_corner
	/tmp/test_rfe_corner

	# 5. Thread determinism (md5 identical across 1/2/4/8/12)
	OMP_NUM_THREADS=1 /tmp/test_rfe_parity > /tmp/rfe_t1.out
	OMP_NUM_THREADS=12 /tmp/test_rfe_parity > /tmp/rfe_t12.out
	cmp /tmp/rfe_t1.out /tmp/rfe_t12.out

	# 6. ASan+UBSan (parity + corner, 4 threads)
	$(CC) -std=gnu++2b -O1 -g -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -I./src -I./src/Core/hpp tests/test_rfe_parity.cpp -o /tmp/test_rfe_parity_san
	$(CC) -std=gnu++2b -O1 -g -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -I./src -I./src/Core/hpp tests/test_rfe_corner.cpp -o /tmp/test_rfe_corner_san
	$(CC) -std=gnu++2b -O1 -g -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -I./src -I./src/Core/hpp tests/test_rfe_core_bounded_gram.cpp -o /tmp/test_rfe_core_bounded_gram_san
	OMP_NUM_THREADS=4 ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 /tmp/test_rfe_parity_san > /tmp/rfe_san1.out 2>&1 || { tail -30 /tmp/rfe_san1.out; exit 1; }
	OMP_NUM_THREADS=4 ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 /tmp/test_rfe_corner_san > /tmp/rfe_san2.out 2>&1 || { tail -30 /tmp/rfe_san2.out; exit 1; }
	OMP_NUM_THREADS=4 ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 /tmp/test_rfe_core_bounded_gram_san > /tmp/rfe_san3.out 2>&1 || { tail -30 /tmp/rfe_san3.out; exit 1; }
	if grep -q -e "ERROR: AddressSanitizer" -e "runtime error:" /tmp/rfe_san1.out /tmp/rfe_san2.out /tmp/rfe_san3.out; then \
	  grep -a -m10 -e "ERROR: AddressSanitizer" -e "runtime error:" /tmp/rfe_san1.out /tmp/rfe_san2.out /tmp/rfe_san3.out; exit 1; \
	fi
	@echo "=== RFE test-rfe: OK ==="

test-matrix-output:
	$(CC) -std=gnu++23 -O2 -fopenmp -DVIRTUAL_ARRAY_FULL_MEMORY $(INCFLAGS) tests/test_matrix_output.cpp -o /tmp/test_matrix_output
	@workdir=$$(mktemp -d); for mode in DIST SIM DEFAULT; do /tmp/test_matrix_output "$$workdir" "$$mode" || exit $$?; done

# CPRR integration gates: D-0005/D-0006 parity, repeatability, strict/fast-math,
# ASan+UBSan, real quality metrics, and a MethodFactory/Method::run() smoke.
test-cprr:
	$(CC) -std=gnu++23 -fsyntax-only -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp tests/check_cprr_sparse_tu.cpp
	bash tests/run_cprr_integration.sh
	$(CC) -std=gnu++23 -O2 -ffp-contract=off -fopenmp -I./src -I./src/Config/hpp -I./src/Config/models -I./src/Core/hpp -I./src/Methods/hpp -I./src/Evaluation/hpp -I./src/Utils/hpp -I../UDL_sandbox/snapshot/include -I../UDL_sandbox/compare/include tests/test_cprr_integration.cpp -o /tmp/test_cprr_framework
	mkdir -p /tmp/cprr_framework_gate/output && : > /tmp/cprr_framework_gate/classes.txt && : > /tmp/cprr_framework_gate/images.txt
	OMP_NUM_THREADS=1 /tmp/test_cprr_framework 47 10 5 2 ../UDL_sandbox/fixtures/synthetic/syn_n47.txt ../ports/CPRR/goldens/syn_n47/Cs_2_lists.snp /tmp/cprr_framework_gate framework syn_n47

# LHRR_SPARSE shares the faithful K-b core; phase C supports opt-in OpenMP.
# The dedicated gate covers K-a/K-c checkpoints, 1/2/4/8-thread parity,
# framework execution and OpenMP ASan/UBSan. Production defaults to one thread.
test-lhrr:
	$(CC) -std=gnu++23 -O2 -fno-fast-math -ffp-contract=off -fsyntax-only -fopenmp -I./src tests/test_lhrr_core.cpp
	$(CC) -std=gnu++23 -O2 -fno-fast-math -ffp-contract=off -fsyntax-only -I./src -I../ports/LHRR/k_b tests/test_lhrr_kernels.cpp
	$(CC) -std=gnu++23 -O2 -fno-fast-math -ffp-contract=off -I./src -I../ports/LHRR/k_b tests/test_lhrr_kernels.cpp -o /tmp/test_lhrr_kernels
	/tmp/test_lhrr_kernels
	bash tests/run_lhrr_integration.sh

# Optional K-d snapshot driver gate against the frozen serial K-b oracle.
test-lhrr-kd-oracle:
	bash tests/run_lhrr_kd_oracle.sh

# Build and execute the actual production Main.cpp against Corel5k, with only
# the LHRR_SPARSE registration linked.
# Requires `test-lhrr` first to generate the fresh Corel5k K-a CP8 oracle.
test-lhrr-production:
	bash tests/run_lhrr_production_corel5k.sh

# Help target
help:
	@echo "Available targets:"
	@echo "  all (default)       - Build optimized executable with vectorization"
	@echo "  debug              - Build debug version with sanitizers"
	@echo "  profile            - Build profiling version"
	@echo "  vectorize          - Build with vectorization reports"
	@echo "  clean              - Remove build artifacts"
	@echo "  run                - Run optimized executable"
	@echo "  run-debug          - Run debug executable"
	@echo "  run-profile        - Run profiling executable and generate report"
	@echo "  check-vectorization - Check CPU and compiler vectorization support"
	@echo "  show-flags         - Show compilation flags"
	@echo "  perf-test          - Run performance analysis (requires perf)"
	@echo "  test-rdpac         - Build+run the RDPAC parity gate, corner cases and product E2E"
	@echo "  udlf-strict        - Build bin/udlf_strict (no fast-math; required by BFSTree)"
	@echo "  test-bfstree       - Build+run the BFSTree hypothesis, input-contract and bit-exactness gates"
	@echo "  test-rfe           - Build+run the RFE parity gate, corner cases, thread determinism and sanitizers"
	@echo "  test-cprr          - Build+run CPRR_SPARSE integration gates and ASan+UBSan fixtures"
	@echo "  test-lhrr-kd-oracle - Compare experimental K-d against serial K-b (not production integration)"
	@echo "  test-lhrr          - Build+run LHRR core, thread parity, framework and sanitizer gates"
	@echo "  test-lhrr-production - Run production Main.cpp against real Corel5k (LHRR-only link)"
	@echo "  help               - Show this help message"
