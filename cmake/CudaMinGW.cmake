# Возвращает в result каталог библиотек MSVC для x64. В консоли разработчика
# сохраняем выбранную версию инструментов, в остальных случаях спрашиваем Visual Studio.
function(aero_msvc_x64_libraries result)
    if(NOT "$ENV{VCToolsInstallDir}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{VCToolsInstallDir}" toolset)
    else()
        file(TO_CMAKE_PATH "$ENV{ProgramFiles\(x86\)}/Microsoft Visual Studio/Installer/vswhere.exe" locator)
        execute_process(COMMAND "${locator}" -latest -products "*"
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath -utf8
            OUTPUT_VARIABLE vs OUTPUT_STRIP_TRAILING_WHITESPACE ENCODING UTF-8 COMMAND_ERROR_IS_FATAL ANY)
        if(NOT vs)
            message(FATAL_ERROR "Windows CUDA requires Visual C++ x64 tools. Install them or set VCToolsInstallDir.")
        endif()
        file(TO_CMAKE_PATH "${vs}" vs)
        set(version_file "${vs}/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${version_file}")
        file(READ "${version_file}" version)
        string(STRIP "${version}" version)
        set(toolset "${vs}/VC/Tools/MSVC/${version}")
    endif()
    cmake_path(APPEND toolset lib x64 OUTPUT_VARIABLE libraries)
    set(${result} "${libraries}" PARENT_SCOPE)
endfunction()

# Создаёт для Clang описание виртуальной файловой системы overlay. Только для
# несовместимой ветки в header подменяет заголовок CUDA копией в каталоге сборки.
function(aero_cuda_mingw_overlay header overlay)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}" "${overlay}")
    file(READ "${header}" source)
    string(REPLACE "\r\n" "\n" source "${source}")
    set(guard "#elif defined(_WIN32)\n\n#if (!defined(_MSC_VER) || _MSC_VER < 1800)")
    string(FIND "${source}" "${guard}" position)
    set(roots "")
    if(NOT position EQUAL -1)
        get_filename_component(directory "${overlay}" DIRECTORY)
        set(copy "${directory}/math_functions.hpp")
        string(REPLACE "defined(_WIN32)" "defined(_WIN32) && !defined(__MINGW32__)" fixed "${guard}")
        string(REPLACE "${guard}" "${fixed}" patched "${source}")
        # Подставляем текст целиком, чтобы не раскрыть возможные @имена@ в заголовке.
        # При NEWLINE_STYLE LF CMake сам завершает последнюю строку переводом строки.
        string(REGEX REPLACE "\n$" "" patched "${patched}")
        file(CONFIGURE OUTPUT "${copy}" CONTENT "@patched@" @ONLY NEWLINE_STYLE LF)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${copy}")
        set(roots "{\"type\":\"file\",\"name\":\"${header}\",\"external-contents\":\"${copy}\"}")
    endif()
    file(CONFIGURE OUTPUT "${overlay}" CONTENT "{\"version\":0,\"roots\":[@roots@]}\n" @ONLY)
endfunction()

# Копирует библиотеки MSVC в devdir и возвращает в result список файлов,
# при изменении которых надо заново слинковать программы с CUDA.
function(aero_cuda_mingw_libraries devdir result)
    aero_msvc_x64_libraries(libraries)
    # Статическая CUDA Runtime запрашивает имена MSVC. MinGW ищет lib<имя>.a.
    # При удалении копий из дерева сборки Ninja снова запустит конфигурацию.
    set(inputs libcmt oldnames libvcruntime)
    set(outputs LIBCMT OLDNAMES vcruntime)
    set(copies)
    foreach(input output IN ZIP_LISTS inputs outputs)
        set(copy "${devdir}/lib${output}.a")
        configure_file("${libraries}/${input}.lib" "${copy}" COPYONLY)
        list(APPEND copies "${copy}")
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${copies})
    set(${result} "${copies}" PARENT_SCOPE)
endfunction()
