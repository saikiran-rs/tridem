# Tridem engine.
#   make                 for this machine's CPU                     -> tridem-engine
#   make release         both CPU builds; the server picks one      -> tridem-engine.avx512  tridem-engine.avx2
#   make CPU=avx2        one of them
#   make V=1             show the full commands
# CUDA_ARCH=86 is RTX 30 (newer cards run it too, compiled by the driver at first start).  NVCC: CUDA 12.8 or newer.
# avx512 = x86-64-v4 (Skylake-X, Ice Lake, Rocket Lake, Zen 4/5), avx2 = x86-64-v3 (Haswell and newer, Zen 1-3).
NVCC ?= nvcc
CUDA_ARCH ?= 86
CPU ?= native
ifeq ($(CPU),avx512)
ARCHFLAGS = -march=x86-64-v4 -mtune=skylake-avx512
else ifeq ($(CPU),avx2)
ARCHFLAGS = -march=x86-64-v3 -mtune=generic
else
ARCHFLAGS = -march=$(CPU)
endif
CXXFLAGS = -std=c++17 -O3 $(ARCHFLAGS)
# NC_MAXT: token rows per decode step (conversations x drafts)
NVFLAGS = -std=c++17 -O3 -arch=sm_$(CUDA_ARCH) -Xcompiler "-O3 $(ARCHFLAGS) -fopenmp" -DNC_MAXT=8 -lineinfo
LIBS = -lcublas_static -lcublasLt_static -lculibos -lpthread -ldl -lrt

O = ../build/$(CPU)-sm$(CUDA_ARCH)
OBJ = $(addprefix $O/,nc_weights.o nc_picture.o nc_cpu.o nc_vision.o nc_engine.o)
EXE = tridem-engine$(if $(filter avx512 avx2,$(CPU)),.$(CPU))

# One numbered line per step.  The compiler says nothing for minutes on the CUDA files, so every 30 s a line shows that it still works.
STEP_nc_weights = 1
STEP_nc_picture = 2
STEP_nc_cpu = 3
STEP_nc_vision = 4
STEP_nc_engine = 5
step = $(if $(V),,@)say="[$1/6] $(CPU): $2"; echo "$$say"; t=$$(date +%s); \
	(while sleep 30 && kill -0 $$$$; do echo "$$say ... $$(($$(date +%s) - t)) s"; done) 2>/dev/null & tick=$$!; \
	$3; r=$$?; kill $$tick; [ $$r != 0 ] || echo "$$say: done in $$(($$(date +%s) - t)) s"; exit $$r

$(EXE): $(OBJ)
	$(call step,6,linking $@,$(NVCC) -arch=sm_$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ $(OBJ) $(LIBS) && strip $@)

release:
	$(MAKE) CPU=avx512
	$(MAKE) CPU=avx2

$O:
	@mkdir -p $@
$O/%.o: %.cpp $(wildcard *.hpp *_prompt.inc) | $O
	$(call step,$(STEP_$*),compiling $<,$(CXX) $(CXXFLAGS) -c $< -o $@)
$O/%.o: %.cu $(wildcard *.hpp *.cuh *.inc) | $O
	$(call step,$(STEP_$*),compiling $<,$(NVCC) $(NVFLAGS) -c $< -o $@)
vistest: vistest.cu $O/nc_vision.o $O/nc_picture.o $O/nc_weights.o
	$(NVCC) $(NVFLAGS) -o $@ $^ $(LIBS)

clean:
	rm -rf ../build/*-sm* tridem-engine tridem-engine.avx512 tridem-engine.avx2 vistest
.PHONY: release clean
