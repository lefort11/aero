#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <direct.h>
#else
#include <unistd.h>
#include <cstdlib>
#endif
#include "scheduled_output.h"
#include "output_paths.h"
#include <algorithm>
#include <sys/stat.h>

namespace aero {
namespace {
// Проверяет существование каталога по заданному пути.
bool directory_exists(const std::string& path) {
    struct stat info;
    return stat(path.c_str(), &info) == 0 && (info.st_mode & S_IFMT) == S_IFDIR;
}
}
// Создаёт также отсутствующие родительские каталоги пути.
void create_output_directory(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    if (directory_exists(path))
        return;
    while (path.size() > 1 && path.back() == '/')
        path.pop_back();
    const auto slash = path.rfind('/');
    if (slash != std::string::npos && slash > 0)
        create_output_directory(path.substr(0, slash));
#ifdef _WIN32
    const int result = _mkdir(path.c_str());
#else
    const int result = mkdir(path.c_str(), 0777);
#endif
    if (result && !directory_exists(path))
        throw std::runtime_error("Cannot create output directory " + path);
}
// Проверяем идентификатор файла, чтобы распознать также относительный путь и ссылки.
bool same_file(const char* input, const char* output) {
#ifdef _WIN32
    // Определяет файловую идентичность путей для защиты исходных данных от перезаписи.
    const auto identify = [](const char* path, BY_HANDLE_FILE_INFORMATION& info) {
        HANDLE h = CreateFileA(path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const auto error = GetLastError();
            if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return false;
            throw FieldError(std::string("Cannot inspect file: ") + path);
        }
        const bool ok = GetFileInformationByHandle(h, &info) != 0;
        CloseHandle(h);
        if (!ok) throw FieldError(std::string("Cannot identify file: ") + path);
        return true;
    };
    BY_HANDLE_FILE_INFORMATION a{}, b{};
    return identify(input, a) && identify(output, b) && a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
           a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
#else
    struct stat a{}, b{};
    return stat(input, &a) == 0 && stat(output, &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
#endif
}
// Создаёт временный путь для последующей публикации законченного снимка.
StagedFieldFile::StagedFieldFile(const std::string& path) : path_(path) {
    const auto directory = path.substr(0, path.find_last_of("/\\") + 1);
#ifdef _WIN32
    char temp[MAX_PATH];
    if (!GetTempFileNameA(directory.empty() ? "." : directory.c_str(), "aer", 0, temp))
        throw FieldError("Cannot create temporary file for " + path);
    temporary_ = temp;
#else
    std::string pattern = directory + ".aero-fields-XXXXXX";
    const int fd = mkstemp(&pattern[0]);
    if (fd < 0)
        throw FieldError("Cannot create temporary file for " + path);
    temporary_ = pattern;
    if (close(fd) != 0) {
        std::remove(temporary_.c_str());
        throw FieldError("Cannot close temporary file for " + path);
    }
#endif
}
// Удаляет временные файлы и каталоги, созданные объектом.
StagedFieldFile::~StagedFieldFile() {
    if (!temporary_.empty())
        std::remove(temporary_.c_str());
}
// Переименовывает законченный временный файл в итоговый путь.
void StagedFieldFile::publish(bool replace) {
#ifdef _WIN32
    if (!MoveFileExA(temporary_.c_str(), path_.c_str(), replace ? MOVEFILE_REPLACE_EXISTING : 0))
        throw FieldError("Cannot publish " + path_ + " (Windows error " + std::to_string(GetLastError()) +
                         ")");
#else
    if (replace) {
        if (std::rename(temporary_.c_str(), path_.c_str()) != 0)
            throw FieldError("Cannot replace " + path_);
    } else {
        if (link(temporary_.c_str(), path_.c_str()) != 0)
            throw FieldError("Cannot publish " + path_);
        created_ = true;
        if (std::remove(temporary_.c_str()) != 0)
            return; // Деструктор повторит попытку удалить временный файл.
    }
#endif
    created_ = !replace;
    temporary_.clear();
}
// Не трогает существовавший до попытки файл при конфликте имени.
void StagedFieldFile::withdraw() noexcept {
    if (created_ && std::remove(path_.c_str()) == 0) created_ = false;
}

}
