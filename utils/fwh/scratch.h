#pragma once
#include "settings.h"
#include "progress.h"
#include "../../source/io/scheduled_output.h"
#include "../../source/parallel/processes.h"
#include <fstream>
#include <map>
#include <memory>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/statvfs.h>
#endif

namespace aero {
namespace fwh {
// Временные файлы принадлежат рангу 0. Не публикуем их, поэтому после
// закрытия читателей StagedFieldFile удалит только созданные им копии.
class Scratch {
    // Временные копии историй по исходному пути, общие для всех читателей.
    std::map<std::string,std::unique_ptr<StagedFieldFile>> files_;

    // Возвращает число доступных байтов на диске рабочего каталога.
    static std::uint64_t available(const std::string& directory) {
#ifdef _WIN32
        ULARGE_INTEGER bytes{};
        if (GetDiskFreeSpaceExA(directory.c_str(),&bytes,nullptr,nullptr)) return bytes.QuadPart;
#else
        struct statvfs space{};
        if (!statvfs(directory.c_str(),&space)) return static_cast<std::uint64_t>(space.f_bavail)*space.f_frsize;
#endif
        throw FieldError("Cannot check free space in --scratch "+directory);
    }

    // Копирует выбранные истории в рабочий каталог и запоминает временные файлы.
    void copy(const Settings& s,const std::string& directory) {
        std::uint64_t free=available(directory),total=0;
        std::map<std::string,std::uint64_t> sizes;
        for (const auto& surface:s.surfaces) for (const auto& path:surface.history) {
            if (sizes.count(path)) continue;
            std::ifstream input(path,std::ios::binary|std::ios::ate);
            const auto length=input.tellg();
            if (length<=0) throw FieldError("Cannot read history "+path);
            const auto size=static_cast<std::uint64_t>(length);
            if (size>free-total) throw FieldError("Not enough free space in --scratch "+directory);
            sizes[path]=size;
            total+=size;
        }
        std::cout<<"Scratch: "<<sizes.size()<<" histories, "<<total/(1024*1024)<<" MiB -> "<<directory<<std::endl;
        std::vector<char> buffer(4*1024*1024);
        const bool live=terminal_columns()>0;
        for (const auto& entry:sizes) {
            const auto& path=entry.first;
            auto& target=files_[path];
            target.reset(new StagedFieldFile(directory+"/fwh-"+std::to_string(files_.size())+".fields"));
            std::ifstream in(path,std::ios::binary);
            std::ofstream out(target->temporary(),std::ios::binary);
            std::cout<<"  Copy "<<files_.size()<<"/"<<sizes.size()<<" "<<path<<" -> "<<target->temporary()<<std::endl;
            int previous=-1;
            for (std::uint64_t done=0;done<entry.second;) {
                const auto n=static_cast<std::streamsize>(std::min<std::uint64_t>(buffer.size(),entry.second-done));
                if (!in.read(buffer.data(),n)) throw FieldError("Cannot copy history "+path);
                if (!out.write(buffer.data(),n)) throw FieldError("Cannot write scratch copy of "+path);
                done+=static_cast<std::uint64_t>(n);
                const int pct=static_cast<int>(100.*static_cast<double>(done)/static_cast<double>(entry.second));
                if (live && pct!=previous) std::cout<<"\r    "<<pct<<"%"<<std::flush;
                previous=pct;
            }
            if (live) std::cout<<std::endl;
            out.close();
            if (!out) throw FieldError("Cannot finish scratch copy of "+path);
            if (in.peek()!=std::char_traits<char>::eof()) throw FieldError("History grew during copy: "+path);
        }
    }
public:
    // Готовит временные копии на ведущем ранге и согласует пути чтения между процессами.
    void prepare(Settings& settings,const Processes& world,const std::string& directory) {
        world.local([&] {
            if (!world.rank) copy(settings,directory);
            for (const auto& surface:settings.surfaces) for (const auto& path:surface.history)
                settings.scratch_paths[path]=world.rank ? std::string() : files_.at(path)->temporary();
        });
#ifdef AERO_WITH_MPI
        // Один файл для всех рангов. Каталог должен быть доступен по одному пути.
        if (world.size>1) for (auto& item:settings.scratch_paths) {
            auto& path=item.second;
            int length=static_cast<int>(path.size());
            MPI_Bcast(&length,1,MPI_INT,0,MPI_COMM_WORLD);
            path.resize(static_cast<size_t>(length));
            MPI_Bcast(&path[0],length,MPI_CHAR,0,MPI_COMM_WORLD);
        }
#endif
    }
};
}
}
