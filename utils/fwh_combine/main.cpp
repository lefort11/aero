#include "combine.h"
#include "../../source/io/cli_help.h"
#include <iostream>

// Принимает один путь к combine.txt. Код возврата сообщает об успехе или ошибке обработки.
int main(int argc,char** argv) {
    const char* usage="Usage: fwh_combine combine.txt\n";
    if (aero::help_requested(argc,argv)) { std::cout<<usage; return 0; }
    if (argc!=2) { std::cerr<<usage; return 1; }
    try {
        aero::fwh_combine::combine(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"fwh_combine: "<<e.what()<<'\n';
        return 1;
    }
}
