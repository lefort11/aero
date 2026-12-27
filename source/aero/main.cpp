#include "../io/cli_help.h"
#include "../parallel/processes.h"
#include "console_log.h"
#include "startup.h"
#include <iostream>

namespace {
using namespace aero;

// Возвращает код ошибки запуска. В MPI сообщение печатает только процесс 0.
int report_error(const std::exception& error, int rank) {
    if (rank == 0) {
        std::cerr << "\naero: " << error.what() << '\n';
    }
    return 1;
}

// Один текст обслуживает запрос справки и ошибки аргументов командной строки.
void print_usage(std::ostream& out) {
    out << "Usage: aero [--input=DIR --output=DIR] [OPTIONS] [FILE:KEY=VALUE ...]\n\n"
           "  --input=DIR      Read main.txt and the other case files from DIR.\n"
           "  --output=DIR     Write fields and recovery files to DIR.\n"
           "                   Supply both paths together. If both are omitted, use the current directory.\n"
           "  --geometry-only  Export control-volume geometry.\n"
           "  --interactive    Pause for editing missing boundary conditions.\n"
           "  --recover [0|1]  Resume from the latest valid checkpoint or the specified slot.\n"
           "  FILE:KEY=VALUE   Override a setting for this run. The .txt suffix is optional.\n"
           "  -h, --help       Show this help.\n\n"
           "Examples:\n"
           "  aero --input=case --output=results main:cfl=0.4 gas:gamma=1.4\n"
           "  aero --input=. --output=.\n";
}

// Разбирает argc и argv на всех процессах world. Возвращает код завершения.
// Справку сопровождают только ошибки командной строки, до открытия журнала.
int run_application(int argc, char** argv, const Processes& world) {
    const bool help = help_requested(argc, argv);
    if (argc == 1 || help) {
        if (world.rank == 0) print_usage(help ? std::cout : std::cerr);
        return help ? 0 : 1;
    }

    RunDirectories directories;
    try {
        world.local([&] { directories = parse_run_arguments(argc, argv); });
    } catch (const std::exception& error) {
        if (world.rank == 0) {
            std::cerr << "aero: " << error.what() << "\n\n";
            print_usage(std::cerr);
        }
        return 1;
    }

    ConsoleLog log;
    try {
        world.local([&] {
            if (world.rank == 0) {
                create_output_directory(directories.output);
                log.open(directories.output + "/aero.log");
            }
        });
        return run_case(directories, world);
    } catch (const std::exception& error) {
        // Сообщаем причину до закрытия журнала и коллективного завершения MPI.
        return report_error(error, world.rank);
    }
}
}

// Инициализирует MPI по аргументам argc и argv и возвращает код завершения решателя.
int main(int argc, char** argv) {
    try {
        aero::Processes world(argc, argv);
        return run_application(argc, argv, world);
    } catch (const std::exception& error) {
        return report_error(error, 0);
    }
}
