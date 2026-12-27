# Отдельные проекты не меняют BUILD_TESTING и флаги Aero. Сборка начинается
# только по зависимости от конвертера. CGNS получает уже установленную HDF5.
if(AERO_CGNS_PREFIX)
    message(STATUS "Aero CGNS: using CGNS and HDF5 from ${AERO_CGNS_PREFIX}")
    find_path(cgns_include cgnslib.h PATHS "${AERO_CGNS_PREFIX}" PATH_SUFFIXES include
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(cgns_library cgns PATHS "${AERO_CGNS_PREFIX}" PATH_SUFFIXES lib lib64
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(hdf5_library NAMES hdf5 hdf5_serial PATHS "${AERO_CGNS_PREFIX}" PATH_SUFFIXES lib lib64
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
else()
    include(ExternalProject)
    set(deps "${PROJECT_BINARY_DIR}/deps/converter")
    set(install_dir "${deps}/install")
    set(cgns_include "${install_dir}/include")
    set(cgns_library "${install_dir}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}cgns${CMAKE_STATIC_LIBRARY_SUFFIX}")
    set(hdf5_library "${install_dir}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}hdf5${CMAKE_STATIC_LIBRARY_SUFFIX}")

    # Подключает зависимость конвертера по имени, версии, контрольной сумме и заголовку.
    function(aero_converter_dependency name version sha256 header)
        string(TOLOWER "${name}" lib)
        set(archive "${PROJECT_SOURCE_DIR}/third_party/${name}-${version}.zip")
        set(prefix "${deps}")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            aero_prepare_patches(patch "${lib}-${version}-linux.patch")
            file(SHA256 "${patch}" hash)
            string(SUBSTRING "${hash}" 0 10 stamp)
            set(prefix "${deps}/${stamp}")
            aero_git_apply_command(apply_patch "${prefix}/src")
            set(patch_step PATCH_COMMAND ${apply_patch} "${patch}")
        endif()
        if(CMAKE_GENERATOR STREQUAL "Unix Makefiles")
            # Рекурсивный Make использует общий лимит заданий родительской сборки.
            set(build_command "$(MAKE)" install)
        else()
            set(build_command ${aero_compiler_env} "${CMAKE_COMMAND}" --build <BINARY_DIR> --target install --config Release)
        endif()
        # Вложенные проекты не наследуют целевую архитектуру основной сборки.
        if(APPLE AND CMAKE_OSX_ARCHITECTURES)
            list(APPEND platform_args "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}")
        endif()
        if(CMAKE_CROSSCOMPILING AND CMAKE_TOOLCHAIN_FILE)
            list(APPEND platform_args "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
        endif()
        # Установка входит в шаг сборки, поэтому её результаты объявлены в BUILD_BYPRODUCTS.
        ExternalProject_Add(aero_${lib}
            EXCLUDE_FROM_ALL TRUE
            PREFIX "${prefix}"
            URL "${archive}" URL_HASH "SHA256=${sha256}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            ${patch_step}
            CONFIGURE_COMMAND ${aero_compiler_env} "${CMAKE_COMMAND}" -S <SOURCE_DIR> -B <BINARY_DIR>
                -G "${CMAKE_GENERATOR}" "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
                "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" -DCMAKE_C_STANDARD=11 -DCMAKE_C_STANDARD_REQUIRED=ON
                -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release
                "-DCMAKE_INSTALL_PREFIX=${install_dir}"
                ${platform_args} ${ARGN}
            BUILD_COMMAND ${build_command}
            BUILD_BYPRODUCTS "${${lib}_library}" "${cgns_include}/${header}"
            INSTALL_COMMAND ""
            LOG_CONFIGURE TRUE LOG_BUILD TRUE LOG_OUTPUT_ON_FAILURE TRUE)
    endfunction()

    message(STATUS "Aero CGNS: building HDF5 1.14.6 and CGNS 4.4.0 from third_party")
    aero_converter_dependency(HDF5 1.14.6
        e78b518da9ff8bcec3a095a3ddbb9c906dfc99024593cf3d16db200d97a10b09 hdf5.h
        -DHDF5_INSTALL_LIB_DIR=lib -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
        -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF
        -DHDF5_BUILD_HL_LIB=OFF -DHDF5_ENABLE_Z_LIB_SUPPORT=OFF -DHDF5_ENABLE_SZIP_SUPPORT=OFF
        -DHDF5_ENABLE_NONSTANDARD_FEATURE_FLOAT16=OFF)
    aero_converter_dependency(CGNS 4.4.0
        72ad499936089102c1d77e3cdd78a623d61d1c6ad94c4df3b23f36db9ddfad6a cgnslib.h
        "-DCMAKE_PREFIX_PATH=${install_dir}" -DCGNS_BUILD_SHARED=OFF -DCGNS_BUILD_CGNSTOOLS=OFF
        -DCGNS_ENABLE_FORTRAN=OFF -DCGNS_ENABLE_HDF5=ON -DCGNS_ENABLE_TESTS=OFF
        DEPENDS aero_hdf5)
    add_dependencies(aero_converter aero_cgns)
endif()

target_compile_definitions(aero_converter PUBLIC AERO_WITH_CGNS)
target_include_directories(aero_converter SYSTEM PUBLIC "${cgns_include}")
target_link_libraries(aero_converter PUBLIC "${cgns_library}" "${hdf5_library}")
if(WIN32)
    target_link_libraries(aero_converter PUBLIC ws2_32 shlwapi)
else()
    target_link_libraries(aero_converter PUBLIC ${CMAKE_DL_LIBS} m)
endif()
