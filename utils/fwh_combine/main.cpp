#include "combine.h"
#include "../../source/io/cli_help.h"
#include <iostream>
#include <charconv>
#include <stdexcept>

// Разбирает параметры командной строки и возвращает код выполнения объединения таблиц FW-H.
int main(int argc,char** argv) {
    const char* usage="Usage: fwh_combine [--threads N] combine.txt\n"
                      "  --threads N, -j N    OpenMP threads (default: 1)\n";
    if (aero::help_requested(argc,argv)) { std::cout<<usage; return 0; }
    try {
        std::string config;
        int threads=0;
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if (arg=="--threads" || arg=="-j") {
                if (threads || ++i==argc) throw std::invalid_argument(usage);
                const std::string value=argv[i];
                const char* end=value.data()+value.size();
                const auto parsed=std::from_chars(value.data(),end,threads);
                if (parsed.ec!=std::errc{} || parsed.ptr!=end || threads<1)
                    throw std::invalid_argument("expected a positive integer for --threads");
            } else if (config.empty() && !arg.empty() && arg.front()!='-') config=arg;
            else throw std::invalid_argument(usage);
        }
        if (config.empty()) throw std::invalid_argument(usage);
#ifndef _OPENMP
        if (threads>1) throw std::invalid_argument("--threads > 1 requires an OpenMP build");
#endif
        aero::fwh_combine::combine(config,threads ? threads : 1);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"fwh_combine: "<<e.what()<<'\n';
        return 1;
    }
}
