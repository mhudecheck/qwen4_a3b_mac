CXX = clang++
MACOSX_DEPLOYMENT_TARGET ?= 26.0
# Use the same CLT SDK as the runtime API contract; override for another toolchain.
SDKROOT ?= /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk

TARGET := build/qwen4_m5
SOURCES := $(sort $(shell find src -type f \( -name '*.cpp' -o -name '*.mm' \)))
OBJECTS := $(addsuffix .o,$(patsubst src/%,build/%,$(SOURCES)))
HEADERS := $(sort $(wildcard include/qwen4/*.hpp include/qwen4/*.h))

PLATFORM_FLAGS := -arch arm64 -isysroot "$(SDKROOT)" -mmacosx-version-min=$(MACOSX_DEPLOYMENT_TARGET)
COMPILE_FLAGS := $(PLATFORM_FLAGS) -std=c++20 -O3 -fobjc-arc -ffp-contract=off
FRAMEWORKS := -framework Metal -framework Foundation -framework MetalPerformancePrimitives -lpthread

.PHONY: all test bench check-headers clean
all: $(TARGET)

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

build/pack_mlx_qwen4: tools/pack_mlx_qwen4.cpp $(HEADERS) Makefile | build
	SDKROOT="$(SDKROOT)" $(CXX) -std=c++20 -O3 -arch arm64 -Iinclude -lpthread -o $@ $<

build/pack_mtp_qwen4: tools/pack_mtp_qwen4.cpp $(HEADERS) Makefile | build
	SDKROOT="$(SDKROOT)" $(CXX) -std=c++20 -O3 -ffp-contract=off -arch arm64 -Iinclude -lpthread -o $@ $<

build/pack_dflash2_qwen4: tools/pack_dflash2_qwen4.cpp $(HEADERS) Makefile | build
	SDKROOT="$(SDKROOT)" $(CXX) -std=c++20 -O3 -ffp-contract=off -arch arm64 -Iinclude -lpthread -o $@ $<

build:
	mkdir -p $@

check-headers:
	@set -e; for header in $(HEADERS); do \
	    echo "Checking $$header"; \
	    printf '#include "%s"\n' "$${header#include/}" | \
	        $(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) \
	        -Wall -Wextra -Wpedantic -Werror -fsyntax-only -x c++ -; \
	done

.PHONY: test-bounds
test-bounds: build/test-bounds
	./build/test-bounds

build/test-bounds: tests/comparison.cpp src/verify/comparison.hpp $(HEADERS) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $< -o $@

# Optional real-checkpoint regression; pass BASE ENGRAM MTP when invoking the binary.
build/test-mtp-parity: tests/mtp_parity.cpp $(filter-out build/main.cpp.o,$(OBJECTS)) Makefile | build
	$(CXX) -Iinclude $(CPPFLAGS) $(COMPILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(filter-out build/main.cpp.o,$(OBJECTS)) $(FRAMEWORKS) $(LDLIBS)

test: $(TARGET) test-bounds
	./$(TARGET) verify

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -f $(TARGET) build/test-bounds build/test-mtp-parity build/pack_mlx_qwen4 build/pack_mtp_qwen4 build/pack_dflash2_qwen4 $(OBJECTS) $(OBJECTS:.o=.d)

-include $(OBJECTS:.o=.d)
