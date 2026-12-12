#pragma once
#include "profile.h"
#include "sem/execution.h"
#include "../../tests/test_checks.h"
#include <iostream>
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_arrays.h"
#endif

namespace aero {
namespace sem_test {
using aero_test::require;

// Контрольная плоскость нормальна к y, начало сдвинуто. На ней проверяем два
// источника среднего поля и обе геометрии, независимо от размеров реальной задачи.
struct Plane {
    BoundaryPatches patches;             // Правила и источник среднего состояния.
    std::vector<ProfileState> profiles;   // Рабочая копия внешнего газа.
    sem::Inlets inlets;                   // Список активных площадок.

    // У плоского входа опорный газ постоянен, у круглого задаётся таблицей с SA.
    Plane(bool closed, unsigned seed) {
        FreeBoundaryRules rules{};
        rules.reference = {false,31,{1.,1.,0.,2.,0.}};
        patches.by_patch.push_back(patches.add_free(rules));
        BoundaryProfile profile;
        profile.axis = {{0.,1.,0.}};
        profile.center = {{1.,2.,3.}};
        profile.uniform = !closed;
        profile.columns = closed ? AllColumns : GasColumns;
        if (closed) profile.rows = {{0.,1.,2.,0.,1.,.04},{4.,1.,2.,0.,1.,.04}};
        auto p = std::make_shared<sem::Options>();
        p->geometry = closed ? sem::Geometry::Cylindrical : sem::Geometry::Cartesian;
        p->transverse = {{1.,0.,0.}};
        p->rms = {{.12,.08,.04}};
        p->length = {{.5,.4,.3}};
        p->windowed = closed;
        p->window = {{1.,2.,3.}};
        p->period = closed ? 32u : 0u;
        p->convection = 2.;
        p->ramp_time = 1.;
        p->seed = seed;
        profile.synthetic = p;
        patches.profiles.push_back(profile);
    }

    // Добавляет площадку в физических координатах с тем же центром и базисом, что в решателе.
    void add(double first, double second) {
        const CvVector axes[] = {{1,0,0},{0,1,0},{0,0,1}};
        CvBoundary piece{};
        piece.point = patches.profiles[0].center + Coordinate{{first,0.,-second}};
        append_boundary_profile(profiles,patches,piece,3,axes,1.4,inlets);
    }

    // Вычисляет внешнее состояние на заданной стадии без продвижения поля в объёме.
    void at(double time) { sem::apply(inlets,time,profiles.data()); }
};

// Проверяет неизменность среднего газа и независимость результата от порядка стадий.
inline void check_series(bool closed) {
    Plane data(closed,93), other(closed,94);
    data.add(2.,0.);
    other.add(2.,0.);
    auto& gas = data.profiles.front().gas;
    const auto base = data.profiles.front();
    const double mean = base.gas.enthalpy;
    data.at(3.1);
    const auto sample = gas;
    data.at(0.);
    require(gas.velocity[1]==2. && gas.enthalpy==mean,"SEM ramp starts at mean profile");
    data.at(.5);
    const auto half = gas;
    data.at(3.1);
    other.at(3.1);
    require(gas.enthalpy==sample.enthalpy && sample.enthalpy!=half.enthalpy &&
            sample.enthalpy!=other.profiles.front().gas.enthalpy,"SEM stage replay and seed");
    require(gas.density==base.gas.density && gas.pressure==base.gas.pressure &&
            gas.sound_speed==base.gas.sound_speed && data.profiles.front().nutilde==base.nutilde,
            "SEM preserves thermodynamic state and SA");
    require(std::abs(gas.enthalpy-mean+2.-.5*euler_detail::dot(3,gas.velocity,gas.velocity))<1.e-13,
            "SEM total enthalpy");
    // Образцы разнесены больше чем на три продольных шага, перекрытия вихрей нет.
    constexpr unsigned samples = 40000;
    double sum[3]{}, square[3]{};
    for (unsigned i=0; i<samples; ++i) {
        data.at(1.13+i*1.013);
        const double local[] = {gas.velocity[1]-2.,gas.velocity[0],-gas.velocity[2]};
        for (unsigned k=0; k<3; ++k) {
            sum[k] += local[k];
            square[k] += local[k]*local[k];
        }
    }
    std::cout << (closed ? "SEM cylindrical" : "SEM Cartesian") << " RMS";
    for (unsigned k=0; k<3; ++k) {
        const double target = data.patches.profiles[0].synthetic->rms[k];
        const double rms = std::sqrt(square[k]/samples);
        require(std::abs(sum[k]/samples)<.025*target && std::abs(rms/target-1.)<.025,"SEM mean and RMS");
        std::cout << " " << rms;
    }
    std::cout << "\n";
}

// На равномерной окружности осевой расход внешнего профиля сохраняется в каждой реализации.
inline void check_ring() {
    Plane data(true,86);
    for (unsigned i=0; i<256; ++i) {
        const double a = sem::circumference*i/256.;
        data.add(2.*std::cos(a),2.*std::sin(a));
    }
    data.add(0.,0.);
    data.add(1.,0.);
    data.add(3.,0.);
    data.add(2.,-1.e-10);
    require(data.inlets.count()==257,"SEM compact window");
    for (double t : {.3,1.,2.83,33.2}) {
        data.at(t);
        double flow = 0.;
        for (unsigned i=0; i<256; ++i) flow += data.profiles[i].gas.velocity[1]-2.;
        require(std::abs(flow)<1.e-11,"SEM ring mean");
        for (unsigned i=256; i<259; ++i)
            require(data.profiles[i].gas.velocity[1]==2.,"SEM support");
        const auto& start = data.profiles.front().gas;
        const auto& end = data.profiles.back().gas;
        for (unsigned k=0; k<3; ++k)
            require(std::abs(start.velocity[k]-end.velocity[k])<1.e-8,"SEM azimuthal seam");
    }
}

#ifdef AERO_WITH_KOKKOS_GPU
// Сопоставляет полные обновления общей таблицы на хосте и на выбранном устройстве.
inline void compare_device(int device, bool closed) {
    Plane host(closed,155);
    for (int i=-300; i<300; ++i) host.add(i*.01,.03*i/10.);
    Plane card = host;
    gpu::DeviceArrays storage;
    storage.device = device;
    const auto view = card.inlets.upload(storage,card.patches.view(card.profiles));
    for (double time : {0.,.24,2.4,1.2,2.4}) {
        host.at(time);
        card.at(time);
        gpu::checked(gpu::copy(card.profiles.data(),view.profiles,sizeof(ProfileState)*view.profile_count,
                               gpu::Copy::ToHost));
        for (std::size_t i=0; i<host.profiles.size(); ++i) {
            const auto& a = host.profiles[i].gas;
            const auto& b = card.profiles[i].gas;
            for (unsigned k=0; k<3; ++k)
                require(std::abs(a.velocity[k]-b.velocity[k])<1.e-13,"SEM device velocity");
            require(std::abs(a.enthalpy-b.enthalpy)<1.e-13,"SEM device enthalpy");
        }
    }
}
#endif
}
}
