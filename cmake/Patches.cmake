# Для имён из ARGN возвращает в переменной result список путей к копиям патчей
# с LF в каталоге сборки. Исходные файлы в third_party остаются без изменений.
function(aero_prepare_patches result)
    set(prepared)
    foreach(name IN LISTS ARGN)
        set(copy "${PROJECT_BINARY_DIR}/deps/patches/${name}")
        # Git мог заменить LF на CRLF до появления .gitattributes. configure_file
        # отслеживает исходный файл, а @ONLY сохраняет выражения ${...} в патче.
        configure_file("${PROJECT_SOURCE_DIR}/third_party/${name}" "${copy}" @ONLY NEWLINE_STYLE LF)
        list(APPEND prepared "${copy}")
    endforeach()
    set(${result} "${prepared}" PARENT_SCOPE)
endfunction()

# Возвращает в result команду git apply с дополнительными флагами из ARGN.
# Каталог ceiling ограничивает поиск репозитория при работе в распакованном
# архиве. Отключаем перевод LF в CRLF только для этого вызова Git, иначе
# после применения патча может измениться даже строка запуска nvcc_wrapper.
function(aero_git_apply_command result ceiling)
    find_package(Git REQUIRED)
    set(${result} "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${ceiling}"
        "${GIT_EXECUTABLE}" -c core.autocrlf=false apply --whitespace=nowarn ${ARGN} PARENT_SCOPE)
endfunction()
