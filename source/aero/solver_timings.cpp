#include "solver_timings.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_check.h"
#endif
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <ostream>
#include <sstream>

namespace aero {
namespace {
// Выводит интервалы каждого ранга отдельно. У полностью локального обмена
// тоже есть стоимость постановки, но нет пересылаемых между рангами байтов.
// До сбора отчётов профилирование отключено на всех процессах.
void report_mpi(const Processes& world,MpiProfile& profile,std::ostream& out) {
    profile.finish();
    std::string text;
    world.local([&] {
        std::ostringstream data;
        data.imbue(std::locale::classic());
        data<<std::scientific<<std::setprecision(9);
        const char* names[]={"compute","service","pack","unpack","gpu_to_host","host_to_gpu",
                             "mpi_post","mpi_waitall","mpi_collective","mpi_check"};
        static_assert(sizeof(names)/sizeof(*names)==MpiProfile::Count,"Missing MPI profile label");
        // Счётчики sent и received описывают трафик. Время учтено в фазах MPI.
        const auto row=[&](const char* name,const MpiProfile::Counter& c) {
            data<<"mpi_detail\t"<<world.rank<<'\t'<<name<<'\t'<<c.calls<<'\t'<<c.seconds<<'\t'<<c.bytes<<'\n';
        };
        for (int i=0;i<MpiProfile::Count;++i)
            row(names[i],profile[static_cast<MpiProfile::Phase>(i)]);
        row("sent",profile.sent);
        row("received",profile.received);
        text=data.str();
    });
    const auto reports=world.gather_text(std::move(text));
    if (world.rank) return;
    out<<"mpi_detail\trank\tphase\tcalls\tseconds\tbytes\n";
    for (const auto& report:reports) out<<report;
}
}

// Настраивает сбор времён фаз и профилирование неявного решателя.
SolverTimings::SolverTimings(const Processes& world, bool enabled, bool cuda, std::uint64_t first_step)
    : world_(world), enabled_(enabled), cuda_(cuda), first_(first_step) {
    if (!enabled_)
        return;
    const char* profile = std::getenv("AERO_PROFILE_BDF");
    profile_bdf_ = profile && std::strcmp(profile,"1")==0;
#ifdef AERO_WITH_MPI
    // Синхронизируем старт единственного общего интервала замера.
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    start_ = WallTimer::Clock::now();
}
// Связывает таймеры фаз BDF с общей статистикой решателя.
implicit::PhaseTiming SolverTimings::bdf_phases() {
    if (!profile_bdf_) return {};
    implicit::PhaseTiming timing{seconds_.data()+ImplicitFirst,calls_.data()+ImplicitFirst,nullptr};
#ifdef AERO_WITH_KOKKOS_GPU
    if (cuda_) timing.wait=[] { gpu::checked(gpu::wait(nullptr)); };
#endif
    return timing;
}
// После последнего шага собирает минимум, среднее и максимум времени по процессам.
void SolverTimings::report(std::uint64_t last_step, std::ostream& out) {
    if (!enabled_)
        return;
    seconds_[Total] = std::chrono::duration<double>(WallTimer::Clock::now() - start_).count();
    if (auto* detail=MpiProfile::current()) report_mpi(world_,*detail,out);
    calls_[Total] = 1;
    // При продолжении считаем только шаги текущего запуска.
    const auto steps = last_step - first_;
    auto phases=seconds_;
    // Общий таймер сборки захватывает также вязкие ядра. Вычитаем их
    // на каждом ранге до MPI_MIN/MAX, чтобы строки отчёта можно было складывать.
    phases[ImplicitFirst+implicit::PhaseTiming::Matrix]-=phases[ImplicitFirst+implicit::PhaseTiming::ViscousMatrix];
    auto low = phases, sum = phases, high = phases;
#ifdef AERO_WITH_MPI
    MPI_Reduce(phases.data(), low.data(), Count, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(phases.data(), sum.data(), Count, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(phases.data(), high.data(), Count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
#endif
    // Редукции завершены на всех процессах. Таблицу печатает процесс 0.
    if (world_.rank)
        return;
    const char* names[] = {"flux_compute",    "stage_update", "halo_exchange",  "flux_exchange", "cfl",
                           "output_readback", "fields_write", "recovery_write", "sa_transport", "les_closure",
                           "matrix_convective_and_graph", "matrix_viscous", "precondition_setup", "bicgstab",
                           "preconditioned_predictor", "integration"};
    std::ostringstream table;
    table.imbue(std::locale::classic());
    table << (cuda_ ? "GPU" : "CPU") << " timings: ranks=" << world_.size << " start_step=" << first_
          << " end_step=" << last_step << " steps=" << steps
          << "\nphase\tcalls_per_rank\tmin_s\tmean_s\tmax_s\tmax_s_per_step\n"
          << std::scientific << std::setprecision(9);
    for (int i = 0; i < Count; ++i) {
        if (i>=ImplicitFirst && i<Total && !profile_bdf_) continue;
        table << names[i] << '\t' << calls_[i] << '\t' << low[i] << '\t' << sum[i] / world_.size << '\t'
              << high[i] << '\t';
        if (steps)
            table << high[i] / static_cast<double>(steps);
        else
            table << "n/a";
        table << '\n';
    }
    out << table.str();
}
}
