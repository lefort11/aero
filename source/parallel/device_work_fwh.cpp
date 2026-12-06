#define AERO_BUILD_DEVICE_WORK
#include "device_execution.h"
#include "../../utils/fwh/kernel.h"

namespace aero {
namespace fwh {
// Команда Kokkos суммирует площадки для одного отсчёта одного микрофона.
// На хосте и устройстве вычисляется одна и та же Integral::contribution.
const char* aero_fwh_integrate(int device,Integral data,size_t rows,double* pressure) {
    return device_work::on_device(nullptr,[&](const device_work::Execution& exec) {
        using Policy=Kokkos::TeamPolicy<device_work::Execution>;
        using Team=Policy::member_type;
        const size_t limit=65535;
        for (size_t first=0;first<rows;first+=limit) {
            const int league=static_cast<int>(std::min(rows-first,limit));
            Kokkos::parallel_for("FW-H: surface integral",Policy(exec,league,Kokkos::AUTO()),
                KOKKOS_LAMBDA(const Team& team) {
                    const size_t row=first+static_cast<size_t>(team.league_rank());
                    double sum=0.;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team,data.points),
                        [&](size_t i,double& partial) { partial+=data.contribution(row,i); },sum);
                    if (team.team_rank()==0) pressure[row]+=sum;
                });
        }
        exec.fence(); // После возврата вызывающий освобождает массив текущего блока.
    },device);
}
}
}
