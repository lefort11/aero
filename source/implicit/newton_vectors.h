#ifndef AERO_IMPLICIT_NEWTON_VECTORS_H
#define AERO_IMPLICIT_NEWTON_VECTORS_H
#include "../timestep/node_step.h"
#include "../timestep/correction_filter.h"
#include <Kokkos_Core.hpp>
#include <cfloat>
#include "../sponge/steady.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/implicit.h"
#endif
#include "../residual/residual_detail.h"

namespace aero {
namespace implicit {
// Поля текущего шага. Один вызов обрабатывает все компоненты одного узла.
struct NewtonUpdate {
    // Операции над узловыми полями на этапах решения уравнения Ньютона.
    enum Operation { StartInFrame, RestoreInFrame, InitialRhs, SavedInitialRhs, FormRhs, AddCorrection, PredictCorrection, RestoreStart, Predict, RelaxPrediction, UndoPrediction, SpatialRate, MassNorm,
                     FilterTemporal, FilterSpatial, ApplyFilteredNewton };
    // Связность для сборки узловой невязки.
    residual_detail::Geometry grid;
    const EulerFluxResult* flux; // Потоки в тех же ориентациях, что при явном обновлении.
    // Объёмы узлов, масштабирующие временной вклад.
    const double* volumes;
    // Поле, сохранённое начало шага, правая часть и поправка Ньютона.
    double *state, *start, *rhs, *correction;
    const double* previous;  // U_(n-1), хранится в компактной нумерации собственных узлов.
    double dt; // Шаг, на котором решается уравнение баланса.
    double leading, history_weight; // Коэффициенты разностей (U-U_n) и (U_n-U_(n-1)).
    // Выбранное преобразование узловых векторов.
    Operation operation;
    const MeshIndex* owned; // Номера узлов в полном поле для компактных строк решателя.

    double relaxation; // Доля пробной поправки при ослаблении вязкого предиктора.

    // Узловые псевдошаги текущей сборки.
    NodeSteps local_steps;
#ifdef AERO_HAS_ROTATION
    rotation::ImplicitFrame frame; // Источник steady либо поворот старых слоёв BDF.
    double previous_dt;           // Длительность предшествующего физического шага, с.
#endif
    sponge::SteadySource absorption; // Пустая таблица для BDF и при выключенном слое.
    // Учитывает разрешимую часть компоненты только при проверке сходимости.
    // Неконечные величины не маскируем. Подписанная правая часть остаётся исходной.
    AERO_HOST_DEVICE static double resolved(double value,double scale) {
        return scale<=DBL_MAX && ::fabs(value)<=32.*DBL_EPSILON*scale ? 0. : value;
    }

    // Дополняет выходящий баланс узла node и, при запросе, масштаб
    // округления magnitude. И полная невязка, и локальная проба предиктора
    // должны учитывать один и тот же источник по текущему полю.
    AERO_HOST_DEVICE void add_absorption(MeshIndex node,double* balance,double* magnitude=nullptr) const {
        if (!absorption.rows.count) return;
        const auto width=grid.components();
        absorption.add_balance(node,volumes[node],width,state+node*width,balance,magnitude);
    }

    // Собираем баланс узла и сразу определяем наибольшую по модулю компоненту.
    // spatial[k] содержит сумму исходящих потоков через все грани контрольного объёма.
    AERO_HOST_DEVICE double residual_norm(MeshIndex row) const {
        const unsigned width = grid.components();
        if (operation == MassNorm) return ::fabs(rhs[row*width]);
        const MeshIndex node = owned ? owned[row] : row;
        if (operation == SavedInitialRhs) {
            // В начале BDF1 временной член равен нулю. Подписанный баланс
            // принятого слоя уже лежит в rhs после проверки критерия steady.
            double largest = 0.;
            for (unsigned k = 0; k < width; ++k) {
                start[row*width+k] = state[node*width+k];
                const double scale=::fabs(start[row*width+k])*(volumes[node]/local_steps.at(node,dt));
                accumulate_infinity_norm(resolved(rhs[row*width+k],scale), largest);
            }
            return largest;
        }
        double spatial[5] = {},magnitude[5]={};
        bool valid;
#ifdef AERO_HAS_ROTATION
        // У шайб общий поток с каждого перекрытия уже распределён между владельцами.
        if (frame.rates) {
            for (unsigned k=0;k<width;++k) {
                spatial[k]=flux[row].flux[k];
                if (operation==SpatialRate) magnitude[k]=flux[row].max_wave_speed*::fabs(state[node*width+k]);
            }
            valid=true;
        } else
#endif
            valid=residual_detail::assemble_node_residual(grid,node,flux,spatial,operation==SpatialRate?magnitude:nullptr);
#ifdef AERO_HAS_ROTATION
        const bool prescribed=grid.options.wall_state(node,grid.dim).velocity!=nullptr;
        if (!prescribed && frame.frozen && frame.at(node).omega)
            frame.source(node,grid.dim,volumes[node],state+node*width+1,spatial);
        // Повороты применяются к копиям. U_n и U_(n-1) лежат каждый в своих осях.
        double recent[5],older[5];
        const bool project=!prescribed && operation!=SpatialRate && !frame.frozen && frame.at(node).omega!=0.;
        if (project) {
            frame.history(node,grid.dim,dt,operation==InitialRhs?state+node*width:start+row*width,recent);
            if (history_weight!=0.) frame.history(node,grid.dim,dt+previous_dt,previous+row*width,older);
        }
#endif
        // Один и тот же баланс поступает в норму steady, правую часть
        // Ньютона и ограничение на грубую сетку.
        add_absorption(node,spatial,operation==SpatialRate?magnitude:nullptr);
        // На начальном слое разность равна нулю. Критерий установления
        // и баланс для multigrid вообще не содержат временного члена.
        turkel::TimeBlock time{};
        double pressure=0.;
        const bool precondition=grid.options.turkel_min_mach && operation==FormRhs;
        if (precondition) {
            const double* accepted=start+row*width;
            if (!time.prepare(grid.dim,accepted,grid.options.gamma,grid.options.turkel_min_mach,true))
                return HUGE_VAL;
            grid.options.wall_state(node,grid.dim).project_time(time);
            pressure=time.project(state+node*width,accepted);
        }
        double largest = 0.;
        for (unsigned k = 0; k < width; ++k) {
            double value;
            if (operation == SpatialRate) {
                // Критерий выхода на стационар использует скорость изменения поля.
                value = valid ? resolved(spatial[k],magnitude[k]) / volumes[node] : HUGE_VAL;
                // Грубая система суммирует подписанные интегральные балансы.
                // Нормировка на объём нужна только критерию останова steady.
                if (rhs) rhs[row*width+k] = valid ? -spatial[k] : HUGE_VAL;
            } else {
                const MeshIndex i = row * width + k;
                const double current = state[node * width + k];
                // На первой итерации копируем принятое поле для баланса BDF и отката.
                // Ровно тот же узел уже понадобился для вычисления правой части.
                if (operation == InitialRhs) start[i] = current;
                double change;
#ifdef AERO_HAS_ROTATION
                if (project) {
                    change=leading*(current-recent[k]);
                    if (history_weight!=0.) change-=history_weight*(recent[k]-older[k]);
                } else
#endif
                {
                    change = leading * (current - start[i]);
                    if (history_weight != 0.) change -= history_weight * (start[i] - previous[i]);
                }
                if (precondition) change+=time.correction(k,pressure);
                value = valid ? -((volumes[node] / local_steps.at(node, dt)) * change + spatial[k]) : HUGE_VAL;
                rhs[i] = value;
                // При LTS масштаб определяется фактическим шагом этого узла.
                double scale=::fmax(::fabs(current),::fabs(start[i]));
                if (history_weight!=0.) scale=::fmax(scale,::fabs(previous[i]));
                value=resolved(value,(volumes[node]/local_steps.at(node,dt))*scale);
            }
            // Любая неконечная компонента должна прервать принятие шага на всех процессах.
            accumulate_infinity_norm(value, largest);
        }
        // После принятия слоя вектор поправки свободен. Оставляем узловую
        // норму для следующего LTS, не пересчитывая и не копируя потоки.
        if (operation == SpatialRate && correction) correction[row] = largest;
        return largest;
    }

    // Вносит уже найденную поправку в поле либо восстанавливает сохранённое состояние.
    AERO_HOST_DEVICE void operator()(MeshIndex row) const {
        const MeshIndex node = owned ? owned[row] : row;
        const unsigned width = grid.components();
#ifdef AERO_HAS_ROTATION
        if (operation==StartInFrame || operation==RestoreInFrame) {
            double* saved=start+row*width;
            double* current=state+node*width;
            if (operation==StartInFrame)
                for (unsigned k=0;k<width;++k) saved[k]=current[k];
            // На стенке скорость уже задана в базисе нового слоя.
            if (grid.options.wall_state(node,grid.dim).velocity) {
                for (unsigned k=0;k<width;++k) current[k]=saved[k];
                return;
            }
            frame.history(node,grid.dim,dt,saved,current);
            return;
        }
#endif
        // Обратная временная матрица предиктора равна dt/V · P.
        // Пространственный предиктор уже использует матрицу с P⁻¹.
        turkel::TimeBlock time{};
        double pressure=0.;
        const bool temporal=grid.options.turkel_min_mach && (operation==Predict || operation==FilterTemporal);
        if (temporal) {
            pressure=time.prepare(grid.dim,start+row*width,grid.options.gamma,grid.options.turkel_min_mach,false)
                ? time.project(rhs+row*width) : HUGE_VAL;
        }
        for (unsigned k = 0; k < width; ++k) {
            const MeshIndex i = row * width + k;
            double& current = state[node * width + k];
            // Другие операции могут не иметь правой части.
            double balance=0.;
            if (operation==Predict || operation==FilterTemporal) {
                balance=rhs[i];
                if (temporal) balance+=time.correction(k,pressure);
            }
            switch (operation) {
            case StartInFrame:
            case RestoreInFrame:
            case InitialRhs:
            case SavedInitialRhs:
            case FormRhs:
            case SpatialRate: return; // Эти операции обслуживает residual_norm().
            case MassNorm: return;    // Читает уже сохранённую компоненту непрерывности.
            case RestoreStart: current = start[i]; break;
            case Predict:
                // Один шаг последовательных приближений к балансу BDF. Обратная
                // временная диагональ равна dt/(a*V). Сохраняем состояние до пробы.
                correction[i] = current;
                current += (local_steps.at(node, dt)/leading/volumes[node])*balance;
                break;
            case FilterTemporal:
            case FilterSpatial: {
                // correction хранит состояние до предыдущей пробы. Пока его не
                // перезаписали, current−correction есть последнее принятое изменение.
                const double previous_change=relaxation!=0. ? current-correction[i] : 0.;
                const double delta=operation==FilterSpatial ? rhs[i] :
                    (local_steps.at(node,dt)/leading/volumes[node])*balance;
                correction[i]=current;
                if (operation==FilterSpatial && viscosity::WallData::dependent(grid.options.wall,node,k,width)) break;
                current+=CorrectionFilter::change(delta,previous_change);
                break;
            }
            case ApplyFilteredNewton: {
                // На выходе BiCGSTAB поправка уже содержит сдвиг от истории.
                // Сохраняем в том же векторе сдвиг для возможной следующей итерации.
                const double before=current;
                if (!viscosity::WallData::dependent(grid.options.wall,node,k,width))
                    current+=CorrectionFilter::weight()*correction[i];
                correction[i]=CorrectionFilter::shift(current-before);
                break;
            }
            case RelaxPrediction:
                current = correction[i] + relaxation * (current - correction[i]);
                break;
            case UndoPrediction: current = correction[i]; break;
            case PredictCorrection:
            case AddCorrection: {
                const double change=correction[i];
                if (operation==PredictCorrection) correction[i]=current;
                // Приближённая матрица Ньютона может связать стенку с соседями.
                // Предписанное значение импульса сохраняется при каждой поправке.
                if (viscosity::WallData::dependent(grid.options.wall,node,k,width)) break;
                current += change; break;
            }
            }
        }
        grid.options.wall_state(node,grid.dim).impose(grid.dim,state+node*width);
    }
};

// Отрицательную невязку нужно и сохранить для решателя, и проверить по норме.
// Один исполнитель обрабатывает узел целиком. Норма по процессу получается
// при том же обходе, без повторного чтения всего вектора из памяти карты.
template<class Execution>
double form_residual_and_norm(const Execution& exec, MeshIndex rows, NewtonUpdate update) {
    if (!rows) return 0.;
    using Range = Kokkos::RangePolicy<Execution,Kokkos::IndexType<MeshIndex>>;
    const auto range = Kokkos::Experimental::require(Range(exec,0,rows),
                                  Kokkos::Experimental::WorkItemProperty::HintLightWeight);
    double norm = 0.;
    Kokkos::parallel_reduce("Aero: Newton residual and norm",range,KOKKOS_LAMBDA(MeshIndex row,double& largest) {
        const double node_norm = update.residual_norm(row);
        if (node_norm > largest) largest = node_norm;
    },Kokkos::Max<double>(norm));
    return norm;
}

}
}
#endif
