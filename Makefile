CXX = clang++
MACOSX_DEPLOYMENT_TARGET ?= 26.0
# Prefer the active toolchain's unversioned SDK when multiple SDKs are installed.
ifndef SDKROOT
SDKROOT := $(shell sdk=$$(xcrun --sdk macosx --show-sdk-path) || exit 1; \
    default="$${sdk%/*}/MacOSX.sdk"; \
    if test -d "$$default"; then sdk="$$default"; fi; \
    printf '%s\n' "$$sdk")
endif

TARGET := build/qwen4_m5
SOURCES := $(sort $(shell find src -type f \( -name '*.cpp' -o -name '*.mm' \)))
OBJECTS := $(addsuffix .o,$(patsubst src/%,build/%,$(SOURCES)))
HEADERS := $(sort $(wildcard include/qwen4/*.hpp include/qwen4/*.h))

PLATFORM_FLAGS := -arch arm64 -isysroot "$(SDKROOT)" -mmacosx-version-min=$(MACOSX_DEPLOYMENT_TARGET)
COMPILE_FLAGS := $(PLATFORM_FLAGS) -std=c++20 -O3 -fobjc-arc -ffp-contract=off
FRAMEWORKS := -framework CoreML -framework Metal -framework Foundation -framework MetalPerformancePrimitives -lpthread

.PHONY: all test bench check-headers print-sdkroot clean
all: $(TARGET)

print-sdkroot:
	@test -n "$(SDKROOT)" && printf '%s\n' "$(SDKROOT)"

# Shaders are compiled by MTL4Compiler at runtime, not by a build-time tool.
$(TARGET): $(OBJECTS) Makefile | build
	@test -n "$(strip $(SOURCES))" || { echo "Phase 1: no implementation sources in src/; run make check-headers." >&2; exit 1; }
	$(CXX) $(PLATFORM_FLAGS) $(LDFLAGS) -o $@ $(OBJECTS) $(FRAMEWORKS) $(LDLIBS)

build/%.cpp.o: src/%.cpp Makefile | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/%.mm.o: src/%.mm Makefile | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

# Measure host phases only in the separate diagnostic executable.
HOST_TIMING_OBJECTS := build/timing/main.cpp.o build/timing/engine.mm.o build/timing/metal4_runtime.mm.o
$(HOST_TIMING_OBJECTS): build/timing/%.o: src/% Makefile src/host_timing.hpp | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude -DQWEN4_HOST_TIMING $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/qwen4_host_timing: $(HOST_TIMING_OBJECTS) $(filter-out build/main.cpp.o build/engine.mm.o build/metal4_runtime.mm.o,$(OBJECTS)) Makefile | build
	$(CXX) $(PLATFORM_FLAGS) $(LDFLAGS) -o $@ $(filter %.o,$^) $(FRAMEWORKS) $(LDLIBS)

# The training collector alone can write draft features from a fixed corpus.
COLLECTOR_OBJECTS := build/collector/main.cpp.o build/collector/engine.mm.o
$(COLLECTOR_OBJECTS): build/collector/%.o: src/% Makefile tools/draft_distill/capture.hpp | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude -Itools -DQWEN4_DRAFT_COLLECTOR $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/qwen4_draft_collect: $(COLLECTOR_OBJECTS) $(filter-out build/main.cpp.o build/engine.mm.o,$(OBJECTS)) Makefile | build
	$(CXX) $(PLATFORM_FLAGS) $(LDFLAGS) -o $@ $(filter %.o,$^) $(FRAMEWORKS) $(LDLIBS)

# Isolate full-vocabulary capture and temporary layer substitution from the server.
build/profile/engine.mm.o: src/engine.mm tools/precision/profile.hpp Makefile | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude -Itools -DQWEN4_LAYER_PROFILE $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/profile_moe: build/profile/engine.mm.o $(filter-out build/main.cpp.o build/engine.mm.o,$(OBJECTS)) Makefile | build
	$(CXX) $(PLATFORM_FLAGS) $(LDFLAGS) -o $@ $(filter %.o,$^) $(FRAMEWORKS) $(LDLIBS)

build/diag/engine.mm.o: src/engine.mm tools/precision/hessian.hpp tools/precision/collect_main.hpp Makefile | build
	@mkdir -p $(@D)
	$(CXX) -Iinclude -Itools -DQWEN4_COLLECT_HESSIAN $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/collect_hessian: build/diag/engine.mm.o $(filter-out build/main.cpp.o build/engine.mm.o,$(OBJECTS)) Makefile | build
	$(CXX) $(PLATFORM_FLAGS) $(LDFLAGS) -o $@ $(filter %.o,$^) $(FRAMEWORKS) $(LDLIBS)

build/pack_mlx_qwen4: tools/pack_mlx_qwen4.cpp tools/q3_clipping.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 -O3 $(CXXFLAGS) $(LDFLAGS) -o $@ $< -lpthread $(LDLIBS)

build/pack_mtp_qwen4: tools/pack_mtp_qwen4.cpp tools/packer_destination.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 -O3 -ffp-contract=off $(CXXFLAGS) $(LDFLAGS) -o $@ $< -lpthread $(LDLIBS)

build/pack_dflash2_qwen4: tools/pack_dflash2_qwen4.cpp tools/packer_destination.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 -O3 -ffp-contract=off $(CXXFLAGS) $(LDFLAGS) -o $@ $< -lpthread $(LDLIBS)

build:
	mkdir -p $@

check-headers:
	@set -e; for header in $(HEADERS); do \
	    echo "Checking $$header"; \
	    printf '#include "%s"\n' "$${header#include/}" | \
	        $(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) \
	        -Wall -Wextra -Wpedantic -Werror -fsyntax-only -x c++ -; \
	done

.PHONY: test-fwht-q2
test-fwht-q2: build/test-fwht-q2
	./build/test-fwht-q2

build/test-fwht-q2: tests/fwht_and_q2_contract.cpp build/cpu_ref.cpp.o $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< build/cpu_ref.cpp.o $(LDLIBS)

.PHONY: test-suffix-lookup
test-suffix-lookup: build/test-suffix-lookup
	./build/test-suffix-lookup

build/test-suffix-lookup: tests/suffix_lookup.cpp src/suffix_lookup.hpp Makefile | build
	$(CXX) -Iinclude -Isrc $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

.PHONY: test-q3-clipping
test-q3-clipping: build/test-q3-clipping
	./build/test-q3-clipping

build/test-q3-clipping: tests/q3_clipping.cpp tools/q3_clipping.hpp Makefile | build
	$(CXX) $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 -O3 -ffp-contract=off $(CXXFLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

.PHONY: test-bounds test-python test-packer-output
test-packer-output: build/pack_mtp_qwen4 build/pack_dflash2_qwen4 build/test-packer-destination
	python3 -B tests/packer_output.py $^

build/test-packer-destination: tests/packer_destination.cpp tools/packer_destination.hpp Makefile | build
	$(CXX) $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 $(CXXFLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

test-python:
	python3 -B -m unittest discover -s tests -p 'test_*.py'

.PHONY: test-coding-suite
test-coding-suite: build/coding-check-js
	python3 -B tools/coding_suite/validate.py --self-test

build/coding-check-js: tools/coding_suite/checkjs.cpp Makefile | build
	$(CXX) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) $< -framework JavaScriptCore -o $@ $(LDLIBS)

test-bounds: build/test-bounds
	./build/test-bounds

build/test-bounds: tests/comparison.cpp src/verify/comparison.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

.PHONY: test-draft-shortlist
test-draft-shortlist: build/test-draft-shortlist
	./build/test-draft-shortlist

build/test-draft-shortlist: tests/draft_shortlist.cpp src/draft_shortlist.hpp Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

.PHONY: test-think-loop-guard
test-think-loop-guard: build/test-think-loop-guard
	./build/test-think-loop-guard

build/test-think-loop-guard: tests/think_loop_guard.cpp src/think_loop_guard.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(PLATFORM_FLAGS) -std=c++20 $(CXXFLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

# Optional Apple Neural Engine regression; pass BASE ENGRAM COREML_MODEL to the binary.
build/test-ane-ple: tests/ane_ple.cpp build/ane_ple.mm.o build/cpu_ref.cpp.o Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $(filter-out Makefile,$^) $(FRAMEWORKS) $(LDLIBS)

# Optional Apple Neural Engine regression; pass DFLASH2 COREML_MODEL to the binary.
build/test-ane-draft-context: tests/ane_draft_context.cpp build/ane_draft_context.mm.o build/cpu_ref.cpp.o Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $(filter-out Makefile,$^) $(FRAMEWORKS) $(LDLIBS)

build/test-ane-draft-resume: tests/ane_draft_resume.cpp $(filter-out build/main.cpp.o,$(OBJECTS)) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(filter-out build/main.cpp.o,$(OBJECTS)) $(FRAMEWORKS) $(LDLIBS)

# Optional synthetic-weight parity check (~4 GiB); run on an idle GPU.
build/test-metal-compile: tests/metal_compile.cpp build/metal4_runtime.mm.o Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< build/metal4_runtime.mm.o $(FRAMEWORKS) $(LDLIBS)

build/test-context-parking: tests/context_parking.cpp $(filter-out build/main.cpp.o,$(OBJECTS)) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(filter-out build/main.cpp.o,$(OBJECTS)) $(FRAMEWORKS) $(LDLIBS)

# Optional real-checkpoint regression; pass BASE ENGRAM MTP when invoking the binary.
build/test-mtp-parity: tests/mtp_parity.cpp $(filter-out build/main.cpp.o,$(OBJECTS)) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(filter-out build/main.cpp.o,$(OBJECTS)) $(FRAMEWORKS) $(LDLIBS)

test: $(TARGET) build/test-metal-compile test-q3-clipping test-think-loop-guard test-draft-shortlist test-bounds test-python test-packer-output
	./build/test-metal-compile
	./$(TARGET) verify

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -f $(TARGET) build/qwen4_host_timing $(HOST_TIMING_OBJECTS) $(HOST_TIMING_OBJECTS:.o=.d) build/collect_hessian build/diag/engine.mm.o build/diag/engine.mm.d build/profile_moe build/profile/engine.mm.o build/profile/engine.mm.d build/qwen4_draft_collect $(COLLECTOR_OBJECTS) $(COLLECTOR_OBJECTS:.o=.d) build/test-fwht-q2 build/test-suffix-lookup build/test-q3-clipping build/test-metal-compile build/test-context-parking build/test-ane-draft-resume build/coding-check-js build/test-think-loop-guard build/test-ane-ple build/test-ane-draft-context build/test-packer-destination build/test-bounds build/test-mtp-parity build/pack_mlx_qwen4 build/pack_mtp_qwen4 build/pack_dflash2_qwen4 $(OBJECTS) $(OBJECTS:.o=.d)

-include $(HOST_TIMING_OBJECTS:.o=.d) build/diag/engine.mm.d build/profile/engine.mm.d $(OBJECTS:.o=.d) $(COLLECTOR_OBJECTS:.o=.d)
