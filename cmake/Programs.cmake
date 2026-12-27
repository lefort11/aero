target_link_libraries(aero_settings INTERFACE Kokkos::kokkos)
if(AERO_STATIC)
    if(WIN32 OR (NOT aero_mpi_enabled AND AERO_BACKEND STREQUAL "CPU"))
        target_link_options(aero_settings INTERFACE -static)
    else()
        target_link_options(aero_settings INTERFACE -static-libgcc -static-libstdc++)
    endif()
endif()

# Параметры MPI принадлежат только программам, которые вызывают MPI.
function(aero_mpi target definition)
    if(aero_mpi_enabled)
        target_compile_definitions(${target} PRIVATE ${definition})
        if(AERO_BACKEND STREQUAL "CUDA" AND AERO_HAS_MPIX_CUDA)
            target_compile_definitions(${target} PRIVATE AERO_MPI_QUERY_CUDA)
        endif()
        target_link_libraries(${target} PRIVATE MPI::MPI_CXX)
    endif()
endfunction()

# Подключает к цели общие объекты и библиотеки выбранного GPU.
function(aero_gpu target)
    if(TARGET aero_device)
        target_compile_definitions(${target} PRIVATE AERO_WITH_KOKKOS_GPU)
        get_target_property(kind ${target} TYPE)
        if(kind STREQUAL "STATIC_LIBRARY" AND AERO_BACKEND STREQUAL "CUDA" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Архивы CPU можно собирать, пока nvcc работает. Код GPU нужен при линковке программ.
            target_link_libraries(${target} INTERFACE "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:aero_device>")
        else()
            target_link_libraries(${target} PRIVATE aero_device)
        endif()
    endif()
endfunction()

# Настраивает цель модуля с общими параметрами сборки проекта.
function(aero_module target)
    add_library(${target} STATIC ${ARGN})
    target_link_libraries(${target} PUBLIC aero_settings)
endfunction()

add_library(codecs STATIC third_party/lzma/LzmaDec.c third_party/lzma/LzmaEnc.c
    third_party/lzma/LzFind.c third_party/lzma/CpuArch.c third_party/zstd/zstd.c)
target_compile_definitions(codecs PRIVATE Z7_ST)

aero_module(aero_io source/io/lzma_stream.cpp source/io/expression.cpp
    source/io/fields.cpp source/io/fields_mesh.cpp source/io/field_history.cpp source/io/sha256.cpp
    source/io/settings.cpp source/io/settings_boundary.cpp source/io/output_settings.cpp
    source/io/history/settings.cpp source/io/history/table.cpp source/io/staged_field_file.cpp source/io/scheduled_output.cpp
    source/io/report.cpp source/io/report_explicit.cpp source/io/visualization/tecplot.cpp
    source/io/visualization/vtk.cpp source/io/visualization/zone_files.cpp)
aero_module(aero_boundary source/bc/bc.cpp)
# Начальный коэффициент MP нужен при чтении постановки, до загрузки сетки.
aero_module(aero_mp5 source/reconstruction/mp5.cpp)
target_link_libraries(aero_io PRIVATE codecs aero_boundary aero_mp5)
aero_module(aero_mesh source/mesh/mesh.cpp)
target_link_libraries(aero_mesh PUBLIC aero_io)
aero_module(aero_riemannsolver source/riemannsolver/euler.cpp source/riemannsolver/characteristic.cpp
    source/riemannsolver/lax_friedrichs.cpp source/riemannsolver/roe.cpp)
aero_module(aero_reconstruction source/reconstruction/reconstruction.cpp
    source/reconstruction/ray_geometry.cpp source/reconstruction/stencil_builder.cpp
    source/reconstruction/curved_stencil.cpp)
target_link_libraries(aero_reconstruction PUBLIC aero_mesh aero_mp5)

aero_module(aero_solver source/initial/initial.cpp source/bc/periodic.cpp
    source/bc/periodic_stencil.cpp source/cv/cv.cpp source/timestep/timestep.cpp
    source/explicit/explicit.cpp source/explicit/explicit_euler.cpp source/explicit/ssprk3.cpp
    source/residual/residual.cpp source/turkel/preconditioner.h
    source/implicit/block_jacobi.cpp source/implicit/bicgstab.cpp
    source/implicit/bdf1_step.cpp source/implicit/spatial_jacobian.cpp
    source/multigrid/coarse_step.h source/multigrid/aggregates.cpp source/multigrid/coarse_step.cpp)
set_source_files_properties(source/residual/residual.cpp PROPERTIES COMPILE_OPTIONS "${AERO_RESIDUAL_FLAGS}")
target_link_libraries(aero_solver PUBLIC aero_reconstruction aero_riemannsolver)
if(TARGET aero_device)
    target_sources(aero_solver PRIVATE source/explicit/explicit_gpu.cpp source/timestep/timestep_gpu.cpp
        source/residual/residual_gpu.cpp)
    target_sources(aero_reconstruction PRIVATE source/reconstruction/reconstruction_gpu.cpp)
    aero_gpu(aero_solver)
    aero_gpu(aero_reconstruction)
    aero_gpu(aero_riemannsolver)
endif()

set(partition_source source/mesh/partition.cpp source/mesh/mdec.cpp
    source/mesh/leaf_balance.cpp source/parallel/processes.cpp)
# Тест матрицы MPI и проверки физических моделей используют тот же код, что и aero.
aero_module(aero_runtime ${partition_source}
    source/aero/exact_error.cpp source/aero/startup.cpp
    source/aero/solver_timings.cpp source/aero/time_loop.cpp source/aero/run_control.cpp
    source/aero/recovery.cpp source/aero/indexed_io.cpp source/aero/mpi_fields.cpp
    source/aero/solver.cpp source/aero/momentum_frame.cpp source/aero/mpi_periodic.cpp
    source/aero/mpi_periodic_match.cpp source/aero/sector.cpp source/aero/partition_state.cpp source/aero/partition_output.cpp
    source/aero/partition_operator.cpp source/aero/surface_sampling.cpp source/aero/surface_output.cpp
    source/aero/mpi_stencil.cpp source/aero/partition_report.cpp source/aero/mpi_balance.cpp
    source/aero/geometry.cpp source/aero/case_geometry.cpp
    source/sponge/settings.h source/sponge/partition.cpp
    source/viscosity/transport.h source/viscosity/aes.cpp source/viscosity/grad.cpp source/viscosity/affine_hex.cpp
    source/turbulence/sa.h source/turbulence/diffusion.cpp source/turbulence/node_scale.cpp
    source/turbulence/partition.cpp source/turbulence/wall.cpp source/turbulence/zone.cpp)
target_link_libraries(aero_runtime PUBLIC aero_solver)
if(aero_pg)
    target_sources(aero_solver PRIVATE source/petrovgalerkin/grid.cpp source/petrovgalerkin/operator.cpp)
    target_sources(aero_runtime PRIVATE source/petrovgalerkin/driver.cpp)
    if(aero_rotation)
        target_sources(aero_runtime PRIVATE source/petrovgalerkin/sliding.cpp)
    endif()
endif()
if(aero_rotation)
    target_sources(aero_io PRIVATE source/rotation/revolutions.cpp)
    target_sources(aero_runtime PRIVATE source/rotation/geometry.cpp source/rotation/blocks.cpp
                   source/rotation/sliding_grid.cpp source/rotation/sliding_operator.cpp
        source/rotation/sliding_median.cpp source/rotation/sliding_skew.cpp source/rotation/sliding_check.cpp
            source/rotation/sliding_cut.cpp source/rotation/sliding_rays.cpp source/rotation/sliding_numbering.cpp
            source/rotation/sliding_implicit.cpp source/rotation/sliding_output.cpp source/rotation/sliding.cpp)
endif()
add_executable(aero source/aero/main.cpp)
target_link_libraries(aero PRIVATE aero_runtime)

add_executable(fwh utils/fwh/main.cpp utils/fwh/settings.cpp utils/fwh/piece.cpp source/parallel/processes.cpp)
target_link_libraries(fwh PRIVATE aero_mesh)
if(TARGET aero_device)
    target_sources(aero_runtime PRIVATE source/aero/partition_gpu.cpp source/aero/partition_kernels.cpp)
    target_sources(fwh PRIVATE source/aero/partition_report.cpp)
    if(AERO_BACKEND STREQUAL "CUDA")
        target_include_directories(fwh SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
endif()
foreach(app aero_runtime aero fwh)
    aero_mpi(${app} AERO_WITH_MPI)
    aero_gpu(${app})
    if(WIN32)
        target_link_libraries(${app} PRIVATE psapi)
    endif()
endforeach()

aero_module(aero_meshdec utils/meshdec/storage.cpp utils/meshdec/ingest.cpp
    utils/meshdec/order.cpp utils/meshdec/halo.cpp utils/meshdec/archive.cpp)
target_link_libraries(aero_meshdec PUBLIC aero_io)
add_executable(meshdec utils/meshdec/main.cpp)
target_link_libraries(meshdec PRIVATE aero_meshdec)
aero_mpi(meshdec AERO_MESHDEC_MPI)
add_executable(mesh_slice utils/submesh/main.cpp ${partition_source})
target_link_libraries(mesh_slice PRIVATE aero_mesh)
add_executable(visfield utils/visfield/main.cpp utils/visfield/cli.cpp)
target_link_libraries(visfield PRIVATE aero_mesh)
add_executable(fwh_combine utils/fwh_combine/main.cpp utils/fwh_combine/config.cpp
    utils/fwh_combine/table_reader.cpp utils/fwh_combine/combine.cpp)
target_compile_features(fwh_combine PRIVATE cxx_std_17)
target_link_libraries(fwh_combine PRIVATE aero_io)
aero_module(aero_converter utils/converter/topology.cpp
    utils/converter/gmsh.cpp utils/converter/cgns.cpp utils/converter/another.cpp utils/converter/cli.cpp)
target_link_libraries(aero_converter PUBLIC aero_mesh)
if(NOT AERO_CGNS STREQUAL "OFF")
    include("${CMAKE_CURRENT_LIST_DIR}/CGNS.cmake")
endif()
add_executable(mesh_converter utils/converter/main.cpp)
target_link_libraries(mesh_converter PRIVATE aero_converter)
set(aero_programs aero mesh_converter meshdec mesh_slice visfield fwh fwh_combine)
install(TARGETS ${aero_programs} RUNTIME DESTINATION bin)
