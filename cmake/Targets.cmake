# Вспомогательные программы собираются только по запросу.
add_executable(generate_tecplot_examples EXCLUDE_FROM_ALL utils/visfield/examples/generate_examples.cpp)
target_link_libraries(generate_tecplot_examples PRIVATE aero_mesh)
add_custom_target(generate-tecplot-examples DEPENDS generate_tecplot_examples)

add_executable(sponge_benchmark EXCLUDE_FROM_ALL source/sponge/benchmark.cpp)
target_link_libraries(sponge_benchmark PRIVATE aero_settings)
aero_gpu(sponge_benchmark)
add_custom_target(sponge-benchmark COMMAND sponge_benchmark USES_TERMINAL VERBATIM)

# Короткие имена модулей указывают на библиотеки, содержащие их код.
add_custom_target(converter DEPENDS mesh_converter)
add_custom_target(tecplot DEPENDS visfield)
add_custom_target(mesh DEPENDS aero_mesh)
add_custom_target(io DEPENDS aero_io)
add_custom_target(output DEPENDS aero_io)
add_custom_target(riemannsolver DEPENDS aero_riemannsolver)
add_custom_target(reconstruction DEPENDS aero_reconstruction)
foreach(module initial bc cv timestep explicit residual implicit)
    add_custom_target(${module} DEPENDS aero_solver)
endforeach()

if(TARGET aero_device)
    string(TOLOWER "${AERO_BACKEND}" aero_device_backend)
    add_custom_target(device-check DEPENDS aero_device)
    add_custom_target(${aero_device_backend}-check DEPENDS aero_device)
    add_custom_target(kokkos-runtime DEPENDS aero_device)
endif()

# Независимые сборки и тесты могут публиковать программы в собственный
# каталог, даже когда из общего bin запущен длительный расчёт Windows.
set(AERO_PROGRAM_DIRECTORY "${PROJECT_SOURCE_DIR}/bin" CACHE PATH "Directory for copies of built programs")
set(aero_bin "${AERO_PROGRAM_DIRECTORY}")
# Для динамической сборки MinGW программы и тесты должны находить DLL без MSYS2 в PATH.
if(MINGW AND NOT AERO_STATIC)
    get_filename_component(compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(runtime_dlls)
    foreach(dll libstdc++-6 libgcc_s_seh-1 libwinpthread-1 libgomp-1)
        if(EXISTS "${compiler_dir}/${dll}.dll")
            list(APPEND runtime_dlls "${compiler_dir}/${dll}.dll")
        endif()
    endforeach()
endif()
if(runtime_dlls)
    add_custom_target(bin-runtime
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${runtime_dlls} "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${aero_bin}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${runtime_dlls} "${aero_bin}"
        VERBATIM)
    add_dependencies(aero_settings bin-runtime)
    install(FILES ${runtime_dlls} DESTINATION bin)
else()
    add_custom_target(bin-runtime COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if(TARGET kokkos-runtime AND NOT AERO_STATIC)
        add_dependencies(bin-runtime kokkos-runtime)
    endif()
endif()
# У каждого пресета свои файлы для CTest. В общем bin должны оказаться программы
# выбранного пресета, даже когда после переключения не нужна повторная линковка.
set(program_files)
foreach(app IN LISTS aero_programs)
    list(APPEND program_files "$<TARGET_FILE:${app}>")
    add_custom_command(TARGET ${app} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${aero_bin}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:${app}>" "${aero_bin}"
        VERBATIM)
endforeach()
add_custom_target(programs ALL
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${aero_bin}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${program_files} "${aero_bin}"
    DEPENDS ${aero_programs} VERBATIM)
add_custom_target(publish-programs
    COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}" --prefix "${PROJECT_BINARY_DIR}/publish"
    DEPENDS programs USES_TERMINAL VERBATIM)
