# Minimal pure-GPU runner for the LG200 PS-generic carrier.
#
#   make -j build/lgpu-gpu   build the runner (uses libdrm_loonggpu if found)
#   make -j matrix           dump mnemonic/materializable/form for all 768
#   make -j verify-gpu       run the PS-generic hardware matrix (run_gpu.py)
#
# Builds with libdrm_loonggpu when found.  Point LIBDRMDIR at an uninstalled
# libdrm build in the LoongGPU tree (host convenience), or leave it empty to
# use a system-installed libdrm_loonggpu.  A build without the DRM headers
# still compiles; the hardware path then reports "drm submit layer not built".
#
# TWO COMPUTE BACKENDS (drm.cpp = v1, drm_v2.cpp = v2)
# The kernel module in the field is one of two incompatible generations:
#
#   v1  libdrm_loonggpu's device object + user queue + doorbell.  Built when
#       libdrm_loonggpu is found (-DLGPU_HAVE_LIBDRM -DLGPU_HAVE_DRM);
#       drm.cpp is the only file that needs it.
#   v2  gpuvm / VM_BIND / EXEC / syncobj timeline, no user queue.  drm_v2.cpp
#       speaks the v2 UAPI directly and needs NO libdrm at all - only
#       <drm/drm.h> for the ioctl macros (git's libdrm-dev is enough, the
#       LoongGPU library is not).  The v2 UAPI structs are transcribed in
#       loonggpu_uapi_v2.h because libdrm's <loonggpu_drm.h> is the v1 header.
#
# Selection is LGPU_DRM_API=v1|v2|auto (default auto = probe once and use v2
# when the kernel speaks it, else v1); it is read in drm_v2.cpp and documented
# in drm_v2.hpp.  Do not put it in this Makefile: it is a run-time property of
# the loaded module, not a build property, and the same binary must work on
# both.  The two builds:
#
#   # both backends, v1 selected by default on a v1 kernel (needs libdrm)
#   make -j8 LIBDRMDIR=/home/lin/work/src/loonggpu/tmp/v3-libdrm-v2-pc \
#            build/lgpu-gpu
#
#   # v2 only, no libdrm_loonggpu anywhere in the link line
#   make -j8 build/lgpu-gpu
#
# The second line is the v1-less build: with no LIBDRMDIR and no system
# libdrm_loonggpu.pc, LGPU_HAVE_LIBDRM stays undefined, drm.cpp compiles its
# stub, and only drm_v2.cpp can reach the device.
CXX ?= g++
CXXFLAGS ?= -std=c++20 -O1 -Wall -Wextra -Wno-unused-parameter -Wno-type-limits
INC := -I.

LIBDRMDIR ?=

ifneq ($(LIBDRMDIR),)
LIBDRM_PC := $(wildcard $(LIBDRMDIR)/libdrm_loonggpu-uninstalled.pc)
ifneq ($(LIBDRM_PC),)
LGPU_CFLAGS := $(shell PKG_CONFIG_PATH="$(LIBDRMDIR)" pkg-config --cflags libdrm_loonggpu)
LGPU_LIBS  := $(shell PKG_CONFIG_PATH="$(LIBDRMDIR)" pkg-config --libs libdrm_loonggpu)
LGPU_RPATH := $(shell PKG_CONFIG_PATH="$(LIBDRMDIR)" pkg-config --libs-only-L libdrm_loonggpu | sed 's/^-L//' | sed 's|^|-Wl,-rpath,|')
LGPU_DEF   := -DLGPU_HAVE_LIBDRM -DLGPU_HAVE_DRM
endif
else
LGPU_CFLAGS := $(shell pkg-config --cflags libdrm_loonggpu 2>/dev/null)
ifneq ($(LGPU_CFLAGS),)
LGPU_LIBS  := $(shell pkg-config --libs libdrm_loonggpu 2>/dev/null)
LGPU_DEF   := -DLGPU_HAVE_LIBDRM -DLGPU_HAVE_DRM
endif
endif

# mcs/loongvk_mcs.c is vendored from the LoongVK driver; see mcs/README.md.
# It is built as C++ so its symbols mangle the same way as drm.cpp's, which
# includes its header directly.
SRCS := main.cpp envelope.cpp drm.cpp drm_v2.cpp ps_packet.cpp \
        mcs/loongvk_mcs.c codec/codec.cpp codec/operand.cpp codec/semantics.cpp
CODEC_SRCS := codec/codec.cpp codec/operand.cpp codec/semantics.cpp
# Both suffixes must become build/%.o: leaving a .c path in OBJS makes the
# trailing -include read that C file as a makefile.
OBJS := $(patsubst %.c,build/%.o,$(patsubst %.cpp,build/%.o,$(SRCS)))

# The define set (LGPU_HAVE_LIBDRM and friends) decides which compute backend
# drm.cpp compiles in, and make does not track flag changes: switching LIBDRMDIR
# between two builds would otherwise reuse the other configuration's objects and
# link a binary whose v1 path is the "not built" stub.  Every object depends on
# this stamp, so a switch is a rebuild.
build/.lgpu-def: FORCE
	@mkdir -p build
	@printf '%s\n' '$(LGPU_DEF)' | cmp -s - $@ || printf '%s\n' '$(LGPU_DEF)' > $@

build/%.o: %.cpp build/.lgpu-def
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INC) $(LGPU_CFLAGS) $(LGPU_DEF) -MMD -MP -c $< -o $@

build/%.o: %.c build/.lgpu-def
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INC) $(LGPU_CFLAGS) $(LGPU_DEF) -x c++ -MMD -MP -c $< -o $@

build/lgpu-gpu: $(OBJS)
	$(CXX) $(CXXFLAGS) $(INC) $(LGPU_CFLAGS) $(LGPU_DEF) $(OBJS) $(LGPU_LIBS) $(LGPU_RPATH) -o $@

# Encoding cross-check against the vendor's own assembler (no GPU needed).
build/enc_probe: enc_probe.cpp $(patsubst %.cpp,build/%.o,$(CODEC_SRCS))
	$(CXX) $(CXXFLAGS) $(INC) -c enc_probe.cpp -o build/enc_probe.o
	$(CXX) $(CXXFLAGS) $(INC) build/enc_probe.o \
	    $(patsubst %.cpp,build/%.o,$(CODEC_SRCS)) -o $@

enc-probe: build/enc_probe
	python3 enc_probe.py

matrix: build/lgpu-gpu
	./build/lgpu-gpu --matrix

verify-gpu: build/lgpu-gpu
	python3 run_gpu.py

clean:
	rm -rf build

-include $(OBJS:.o=.d)

FORCE:

.PHONY: matrix enc-probe verify-gpu clean FORCE

build/codec_rt: codec_rt.cpp $(patsubst %.cpp,build/%.o,$(CODEC_SRCS))
	$(CXX) $(CXXFLAGS) $(INC) -c codec_rt.cpp -o build/codec_rt.o
	$(CXX) $(CXXFLAGS) $(INC) build/codec_rt.o \
	  $(patsubst %.cpp,build/%.o,$(CODEC_SRCS)) -o $@

# The hardware half of the memory forms: one submission per measured address
# rule, checked against explicit expected words.  mem_matrix.tsv is the table.
mem-matrix: build/lgpu-gpu
	python3 mem_matrix.py

codec-rt: build/codec_rt
	./build/codec_rt --all
