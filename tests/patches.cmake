# Проверяем подготовку патчей отдельно от компиляции Aero и установки зависимостей.
cmake_minimum_required(VERSION 3.25)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/Patches.cmake")
set(originals "${CMAKE_CURRENT_LIST_DIR}/../third_party")
file(GLOB names RELATIVE "${originals}" "${originals}/*.patch")

# Из архива archive извлекаем в каталог теста только файлы патча name.
# Так, в частности, не требуется создавать символьную ссылку gtest в Windows.
# Применяем подготовленную копию патча с флагами Git из ARGN и возвращаем
# в result путь к каталогу root распакованной зависимости для проверки файлов.
function(check_archive_patch result name archive root)
    list(FIND names "${name}" index)
    if(index EQUAL -1)
        message(FATAL_ERROR "Missing patch: ${name}")
    endif()
    list(GET prepared ${index} patch)
    file(STRINGS "${patch}" files REGEX "^--- a/")
    list(TRANSFORM files REPLACE "^--- a/" "${root}/")
    file(ARCHIVE_EXTRACT INPUT "${originals}/${archive}"
        DESTINATION "${PROJECT_BINARY_DIR}" PATTERNS ${files})
    set(src "${PROJECT_BINARY_DIR}/${root}")
    aero_git_apply_command(apply_patch "${PROJECT_BINARY_DIR}" ${ARGN})
    execute_process(COMMAND ${apply_patch} "${patch}" WORKING_DIRECTORY "${src}" COMMAND_ERROR_IS_FATAL ANY)
    set(${result} "${src}" PARENT_SCOPE)
endfunction()

# Обе рабочие копии имитируем в каталоге теста. Проверяем и смену формата
# при повторной конфигурации с тем же каталогом сборки.
set(PROJECT_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/build/test-patches/src")
set(PROJECT_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/build/test-patches/out")
foreach(style IN ITEMS LF CRLF)
    foreach(name IN LISTS names)
        configure_file("${originals}/${name}" "${PROJECT_SOURCE_DIR}/third_party/${name}"
            @ONLY NEWLINE_STYLE ${style})
    endforeach()
    aero_prepare_patches(prepared ${names})
    foreach(name copy IN ZIP_LISTS names prepared)
        # file(READ) может преобразовать CRLF при чтении текста. Хеш файла
        # проверяет фактические байты, которые получит git apply на этой ОС.
        file(READ "${originals}/${name}" expected)
        string(REPLACE "\r\n" "\n" expected "${expected}")
        string(SHA256 reference "${expected}")
        file(SHA256 "${copy}" actual)
        if(NOT actual STREQUAL reference)
            message(FATAL_ERROR "Unexpected patch content after ${style} checkout: ${name}")
        endif()
    endforeach()
endforeach()

# Последний вариант (CRLF) проверяем с настройкой Git for Windows,
# действующей только в процессе теста.
set(ENV{GIT_CONFIG_COUNT} 1)
set(ENV{GIT_CONFIG_KEY_0} core.autocrlf)
set(ENV{GIT_CONFIG_VALUE_0} true)
check_archive_patch(src kokkos-3.2.01-compat.patch kokkos-3.2.01.zip kokkos-3.2.01 --unidiff-zero)
# Читаем байты скрипта в шестнадцатеричном виде, чтобы увидеть CRLF и в Windows.
file(READ "${src}/bin/nvcc_wrapper" wrapper HEX)
if(wrapper MATCHES "0d0a")
    message(FATAL_ERROR "git apply introduced CRLF in nvcc_wrapper")
endif()

# В HDF5 проверяем применение патча с обычными требованиями Git к контексту.
# Пустой результат git apply возможен при поиске репозитория в родительской папке.
check_archive_patch(hdf5 hdf5-1.14.6-linux.patch HDF5-1.14.6.zip hdf5-hdf5_1.14.6)
file(READ "${hdf5}/src/H5L.c" links)
if(NOT links MATCHES "H5MM_memcpy[(]p, file_name, file_name_len[)]" OR
   NOT links MATCHES "H5MM_memcpy[(]p, norm_obj_name, norm_obj_name_len[)]")
    message(FATAL_ERROR "Unexpected HDF5 external link lengths")
endif()
file(READ "${hdf5}/src/H5FDsplitter.c" splitter)
foreach(field IN ITEMS wo_path log_file_path)
    set(dest "file_ptr->fa.${field}")
    string(FIND "${splitter}" "H5MM_memcpy(${dest}, fapl_ptr->${field}, sizeof(${dest}))" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Unexpected HDF5 splitter copy for ${field}")
    endif()
endforeach()

# При выключенной статистике HDF5 всё равно передаёт глубину поиска в макрос.
file(READ "${hdf5}/src/H5Cpkg.h" stats)
if(NOT stats MATCHES "[(]void[)][(]depth[)];")
    message(FATAL_ERROR "Missing HDF5 cache depth handling when statistics are disabled")
endif()

# Отдельно проверяем, что разбор поля по-прежнему сдвигает указатель,
# а в функции проверки сохранено сравнение с вычисленной контрольной суммой.
file(READ "${hdf5}/src/H5HFcache.c" cache)
if(NOT cache MATCHES "UINT32DECODE[(]image, stored_chksum[)];[ \n]+[(]void[)]stored_chksum;" OR
   NOT cache MATCHES "stored_chksum != computed_chksum")
    message(FATAL_ERROR "Unexpected HDF5 heap checksum handling")
endif()
