#pragma once
#include "../diagnostic_fields.h"
#include "../../residual/residual_detail.h"
#include "../../viscosity/transport.h"
#include "../../viscosity/stress.h"
#ifdef AERO_HAS_ROTATION
#include "../../rotation/viscous_load.h"
#endif

namespace aero {
namespace history {
// Локальная либо суммарная нагрузка до нормировки.
struct Load {
    Coordinate force;  // Сила в осях импульса, в единицах силы задачи.
    double torque;     // Проекция момента на положительную ось блока.
    Coordinate moment; // Момент относительно center в исходных декартовых осях, сила × длина.
};

// Разность скоростей на ребре для диагностических градиентов принятого поля.
AERO_HOST_DEVICE inline void velocity_jump(const double* u, const double* v, unsigned dim, bool linear, double* jump) {
    for (unsigned a=0;a<dim;++a)
        jump[a]=linear ? v[a+1]-u[a+1] : v[a+1]/v[0]-u[a+1]/u[0];
}

// Суммирует силу газа на теле. Геометрия уже содержит лишь собственные площадки ранга.
struct Force {
    using value_type=Coordinate;             // Три компоненты силы в базисе импульса.
    residual_detail::Geometry grid;          // Площадки, знаки рёбер и параметры уравнений.
    const double* state;                     // Принятый слой консервативных переменных.
    const double* volumes;                   // Объёмы контрольных ячеек.
    const MeshIndex* faces;                  // Индексы выбранных граничных площадок.
    double pressure;                         // Давление фона, ноль для пульсаций Linear.
    viscosity::Law law;                      // Действующий закон молекулярной вязкости.
    const EulerFluxResult* sipg_wall;        // Вязкая сила Д2 на газ по граничным площадкам либо nullptr.
#ifdef AERO_HAS_ROTATION
    rotation::StressGeometry shear; // При движении задаёт звезду узла и плечи касательных сил.
#endif

    // Обнуляет частичную сумму рабочего потока.
    AERO_HOST_DEVICE void init(Coordinate& sum) const { sum.fill(0.); }
    // Объединяет две части редукции Kokkos без временного поля на сетке.
    AERO_HOST_DEVICE void join(volatile Coordinate& a,const volatile Coordinate& b) const {
        for (unsigned k=0;k<3;++k) a.values[k]+=b.values[k];
    }
    // На площадке f стенки wall восстанавливает градиент по медианному объёму.
    // При вязкости mu добавляет силу к sum и по запросу её момент к moment.
    AERO_HOST_DEVICE void add_stress(MeshIndex f,const residual_detail::Surface& wall, double mu,
                                     Coordinate& sum,Coordinate* moment) const {
        const auto i=wall.begin;
        const auto* u=grid.node_row(state,i);
        double gradient[3][3]{};
        MeshIndex begin,end;
        double volume;
#ifdef AERO_HAS_ROTATION
        if (shear.stars) {
            const auto& row=shear.stars[f];
            begin=row.begin;
            end=row.end;
            volume=row.volume;
        } else
#else
        (void)f; (void)moment;
#endif
        {
            begin=grid.offsets[i];
            end=grid.offsets[i+1];
            volume=volumes[i];
        }
        for (auto k=begin;k<end;++k) {
            MeshIndex j;
            double factor=.5;
            Coordinate area{};
#ifdef AERO_HAS_ROTATION
            if (shear.stars) {
                j=shear.edges[k].other;
                area=shear.edges[k].area;
            } else
#endif
            {
                const auto entry=grid.incidence[k];
                if (entry.face()>=grid.edges) continue;
                const auto& face=grid.surfaces[entry.face()];
                j=i==face.begin ? face.end : face.begin;
                factor=entry.outward_flux(.5);
                for (unsigned b=0;b<grid.dim;++b) area[b]=face.area[b];
            }
            double jump[3]{};
            velocity_jump(u,grid.node_row(state,j),grid.dim,false,jump);
            for (unsigned a=0;a<grid.dim;++a)
                for (unsigned b=0;b<grid.dim;++b) gradient[a][b]+=factor*jump[a]*area[b];
        }
        const viscosity::Stress stress(gradient);
        for (unsigned a=0;a<grid.dim;++a)
            for (unsigned b=0;b<grid.dim;++b) {
                const double tensor=stress(a,b);
                sum[a]-=mu*tensor*wall.area[b]/volume;
#ifdef AERO_HAS_ROTATION
                if (moment && shear.moments) shear.accumulate(f,a,b,-mu*tensor/volume,*moment);
#endif
            }
    }
    // Добавляет к sum силу на площадке с номером index в списке стенок.
    // Возвращает избыточное давление для расчёта момента из того же состояния.
    // При недопустимом газе бесконечность служит признаком ошибки редукции.
    AERO_HOST_DEVICE double add_face(MeshIndex index, Coordinate& sum,Coordinate* moment=nullptr) const {
        const auto wall=grid.surfaces[faces[index]];
        double gas[6];
        if (!diagnostic::primary_from_state(grid.dim,grid.node_row(state,wall.begin),grid.options.gamma,
                                             grid.options.background,gas)) {
            sum[0]=HUGE_VAL;
            return HUGE_VAL;
        }
        const double p=gas[diagnostic::Pressure];
        for (unsigned a=0;a<grid.dim;++a) sum[a]+=(p-pressure)*wall.area[a];
        if (law.inverse_reynolds>0. && grid.patches.by_patch[wall.patch].type()==BoundaryType::Wall) {
            const auto f=faces[index]-grid.edges;
            if (sipg_wall) {
                // В неподвижной Д2 поток Нитше уже проинтегрирован по площадке.
                // Сила газа на тело противоположна вкладу стенки в баланс газа.
                for (unsigned a=0;a<grid.dim;++a) sum[a]-=sipg_wall[f].flux[a+1];
            } else add_stress(f,wall,law.dynamic_viscosity(p/gas[diagnostic::Density]),sum,moment);
        }
        return p-pressure;
    }

    // Обычная редукция сил использует только сумму sum. Нормаль направлена из газа.
    AERO_HOST_DEVICE void operator()(MeshIndex index, Coordinate& sum) const {
        add_face(index,sum);
    }
};

// Выполняет одну редукцию по диапазону range на выбранном исполнителе.
// Тип оператора force определяет, какие интегральные нагрузки записываются в sum.
template<class Range, class Work>
inline void integrate(const Range& range, const Work& force, typename Work::value_type& sum) {
    Kokkos::parallel_reduce("Aero: wall forces",range,force,sum);
}
}
}
