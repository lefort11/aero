# Модель можно полностью удалить вместе с её тестовыми целями.
SA_TEST := $(BUILD)/sa_tests$(EXE)
$(SA_TEST): source/turbulence/tests/sa_gradient_test.h
ifeq ($(kokkos_gpu),1)
sa_test_gpu_flags := -DAERO_WITH_KOKKOS_GPU
$(SA_TEST): $(KOKKOS_DEVICE_LIBRARY) tests/device_cases.h tests/device_test_buffer.h
endif
$(SA_TEST): source/timestep/correction_filter.h source/turbulence/diffusion_geometry.h source/viscosity/grad.h source/reconstruction/mp5.h source/reconstruction/mp6_hybrid.h
$(SA_TEST): source/viscosity/transport.h source/turbulence/subgrid/node_scale.h source/turbulence/face_geometry.h
$(SA_TEST): source/turbulence/tests/sa_tests.cpp tests/test_checks.h source/turbulence/convection.h source/turbulence/transport.h source/turbulence/sa.h source/turbulence/sigma.h source/turbulence/ddes.h source/turbulence/hex_filter.h source/turbulence/model_math.h | $(BUILD)
	$(call action,Compiling and linking,$@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(sa_test_gpu_flags) "$<" $(LDFLAGS) $(LDLIBS) -o "$@"
.PHONY: turbulence-test turbulence-qa sa-convection-qa turbulence-zone-test
turbulence-test: $(SA_TEST)
	$(running_test)
	"$(SA_TEST)"
sa_qa_args = --aero "$(BIN)/aero$(EXE)" --meshdec "$(BIN)/meshdec$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --mpiexec "$(MPIEXEC)") $(if $(filter 1,$(kokkos_gpu)),--gpu $(if $(MPI_BDF1_DEVICES),--devices=$(MPI_BDF1_DEVICES)))
sa-convection-qa: aero meshdec
	$(running_test)
	"$(PYTHON)" qa/sa_convection.py $(sa_qa_args)
turbulence-zone-test: aero meshdec
	$(running_test)
	"$(PYTHON)" qa/turbulence_zone.py $(sa_qa_args)
turbulence-qa: aero meshdec sa-convection-qa turbulence-zone-test
	$(running_test)
	"$(PYTHON)" qa/turbulence.py $(sa_qa_args)
test: turbulence-test turbulence-qa

.PHONY: mpi-wall-test
ifeq ($(WITH_MPI),1)
SA_WALL_TEST := $(BUILD)/mpi_wall_tests_$(EBR_TAG)$(EXE)
$(AERO_OBJECT_DIR)/turbulence/tests/mpi_wall_tests.o: tests/mesh_fixture.h source/turbulence/storage.h
$(SA_WALL_TEST): $(AERO_OBJECT_DIR)/turbulence/tests/mpi_wall_tests.o $(AERO_OBJECT_DIR)/turbulence/wall.o $(AERO_OBJECT_DIR)/parallel/processes.o $(BUILD)/mesh.o $(IO_LIBRARY)
	$(call action,Linking,$@)
	$(MPI_HOST_CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(MPI_LIBS) $(LDLIBS) -o $@
mpi-wall-test: $(SA_WALL_TEST)
	"$(SA_WALL_TEST)" "$(SA_WALL_TEST).ref"
	"$(MPIEXEC)" -n 4 "$(SA_WALL_TEST)" "$(SA_WALL_TEST).ref"
test: mpi-wall-test
else
mpi-wall-test:
	$(MAKE) WITH_MPI=1 $@
endif
