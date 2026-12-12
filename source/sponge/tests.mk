# Проверяем формулу на полном шаге солвера, а при наличии MPI также обмен узлами.
.PHONY: sponge-test
sponge-test: aero $(if $(filter 1,$(WITH_MPI)),meshdec)
	$(running_test)
	"$(PYTHON)" qa/sponge.py --aero "$(BIN)/aero$(EXE)" $(if $(filter 1,$(WITH_MPI)),--mpi --meshdec "$(BIN)/meshdec$(EXE)" --mpiexec "$(MPIEXEC)") $(if $(filter cuda,$(KOKKOS_BACKEND)),--gpu $(if $(MPI_BDF1_DEVICES),--devices=$(MPI_BDF1_DEVICES)))
test: sponge-test
