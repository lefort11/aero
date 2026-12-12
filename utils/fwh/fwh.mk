# Читаем бинарный формат через ту же библиотеку, которой пользуется солвер.
FWH_PROGRAM := $(BUILD)/fwh_$(WITH_MPI)$(EXE)
FWH_SOURCE := utils/fwh/main.cpp utils/fwh/settings.cpp utils/fwh/piece.cpp source/parallel/processes.cpp
ifeq ($(kokkos_gpu),1)
FWH_SOURCE += source/aero/partition_report.cpp
endif
FWH_DIR := $(BUILD)/fwh_$(WITH_MPI)_objects
FWH_OBJECTS := $(addprefix $(FWH_DIR)/,$(FWH_SOURCE:.cpp=.o))
ifeq ($(KOKKOS_BACKEND),cuda)
# При системной установке CUDA /usr/include уже есть в путях GCC.
# Явный -isystem перемещает его перед <cstdlib> и ломает #include_next <stdlib.h>.
ifneq ($(patsubst %/,%,$(CUDA_HOME)),/usr)
$(FWH_DIR)/utils/fwh/piece.o: private CPPFLAGS += -isystem "$(CUDA_HOME)/include"
endif
endif
$(FWH_DIR)/%.o: %.cpp | $(BUILD)
	@mkdir -p "$(@D)"
	$(compiling)
	$(MPI_HOST_CXX) $(CPPFLAGS) $(CXXFLAGS) $(if $(filter 1,$(WITH_MPI)),-DAERO_WITH_MPI $(MPI_CPPFLAGS)) $(if $(filter 1,$(kokkos_gpu)),-DAERO_WITH_KOKKOS_GPU) -MMD -MP -c "$<" -o "$@"
-include $(FWH_OBJECTS:.o=.d)
$(FWH_PROGRAM): $(FWH_OBJECTS) $(BUILD)/mesh.o $(IO_LIBRARY) $(KOKKOS_DEVICE_LIBRARY)
	$(call action,Linking,$@)
	$(MPI_HOST_CXX) $(CXXFLAGS) $(FWH_OBJECTS) $(BUILD)/mesh.o $(LDFLAGS) $(IO_LIBRARY) $(if $(filter 1,$(WITH_MPI)),$(MPI_LIBS)) $(LDLIBS) $(if $(filter Windows_NT,$(OS)),-lpsapi) -o "$@"
$(BIN)/fwh$(EXE): $(FWH_PROGRAM) publish-programs | bin-runtime
	$(publishing)
	$(publish_exe)
.PHONY: fwh
fwh: $(BIN)/fwh$(EXE)
programs all: fwh

.PHONY: fwh-test
fwh-test: fwh aero mesh_slice $(if $(filter 1,$(WITH_MPI)),meshdec)
	$(running_test)
	"$(PYTHON)" qa/fwh.py --aero "$(BIN)/aero$(EXE)" --fwh "$(BIN)/fwh$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --mpiexec "$(MPIEXEC)") $(if $(and $(filter cuda,$(KOKKOS_BACKEND)),$(MPI_BDF1_DEVICES)),--gpu-fwh "$(BIN)/fwh$(EXE)" --devices=$(MPI_BDF1_DEVICES))
	"$(PYTHON)" qa/fwh_terms.py --aero "$(BIN)/aero$(EXE)" --fwh "$(BIN)/fwh$(EXE)" --meshdec "$(BIN)/meshdec$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --mpiexec "$(MPIEXEC)") $(if $(and $(filter cuda,$(KOKKOS_BACKEND)),$(MPI_BDF1_DEVICES)),--gpu --devices=$(MPI_BDF1_DEVICES))
.PHONY: output-precision-test
output-precision-test: fwh aero visfield $(if $(filter 1,$(WITH_MPI)),meshdec)
	$(running_test)
	"$(PYTHON)" qa/output_precision.py --aero "$(BIN)/aero$(EXE)" --fwh "$(BIN)/fwh$(EXE)" --meshdec "$(BIN)/meshdec$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --mpiexec "$(MPIEXEC)") $(if $(and $(filter cuda,$(KOKKOS_BACKEND)),$(MPI_BDF1_DEVICES)),--gpu --devices=$(MPI_BDF1_DEVICES))
test: fwh-test output-precision-test
