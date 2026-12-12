# Проверяем формулу на полном шаге солвера, а при наличии MPI также обмен узлами.
.PHONY: sponge-test
sponge-test: aero $(if $(filter 1,$(WITH_MPI)),meshdec)
	$(running_test)
	"$(PYTHON)" qa/sponge.py --aero "$(BIN)/aero$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --meshdec "$(BIN)/meshdec$(EXE)" --mpiexec "$(MPIEXEC)") $(if $(filter cuda,$(KOKKOS_BACKEND)),--gpu $(if $(MPI_BDF1_DEVICES),--devices=$(MPI_BDF1_DEVICES)))
test: sponge-test

# Отдельный замер шага без построения сетки, ввода-вывода и газовых потоков.
.PHONY: sponge-benchmark
SPONGE_BENCH := $(BUILD)/sponge_benchmark_$(EBR_TAG)$(EXE)
$(SPONGE_BENCH): source/sponge/benchmark.cpp $(SPONGE_HEADERS) $(RES_HDR) $(KOKKOS_DEVICE_LIBRARY) \
                source/aero/partition_execution.h source/aero/partition_kernels.h source/explicit/explicit_stage.h | $(BUILD)
	$(call action,Compiling and linking,$@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(if $(filter 1,$(kokkos_gpu)),-DAERO_WITH_KOKKOS_GPU) "$<" $(LDFLAGS) $(LDLIBS) -o "$@"
sponge-benchmark: $(SPONGE_BENCH)
	"$(SPONGE_BENCH)"
