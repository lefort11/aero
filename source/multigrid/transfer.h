#pragma once
#include "../timestep/node_step.h"
#include "../mesh/mesh_index.h"
#include "../viscosity/wall.h"
#include "../mesh/compact_table.h"
#include "../riemannsolver/euler.h"
#include "../turkel/preconditioner.h"

namespace aero {
namespace multigrid {
// Эти операции компилируются для обоих исполнителей. Одна задача обрабатывает
// одну компоненту агрегата. Записи разных задач не пересекаются.
struct Transfer {
    // Выбор переноса, построения пробного поля или проверки состояния.
    enum Operation { RestrictResidual, RestrictProduct, Prolong, SmoothingRhs, SaveField, TrialField,
                     HistoryDirection, HistoryTrial, CheckGas };
    IndexArray<MeshIndex> offsets; // Диапазон собственных строк агрегата.
    IndexArray<MeshIndex> members; // Строки в компактной нумерации Ньютона.
    const MeshIndex* owned;   // Перевод строки в узел массива состояния, если работает MPI.
    const unsigned char* wall; // Маска прилипания. У закреплённого импульса поправка равна нулю.
    viscosity::WallData motion; // Связи прилипания и температуры в узлах тонкой сетки.
    unsigned width;           // Плотность, компоненты импульса и энергия переносятся единым блоком.
    // Объёмы мелких контрольных объёмов для исключения временной диагонали.
    const double* volumes;
    NodeSteps steps;          // Те же узловые псевдошаги, что при последней сборке матрицы.
    double dt;                // Глобальный шаг или общий множитель локальных шагов.

    // Действие над одной компонентой агрегата.
    Operation operation;
    double* coarse;           // Одна компонента поправки или суммы невязок на агрегат.
    double* fine;             // Компактный вектор исходной сетки.
    double* product;          // Образ поправки под действием матрицы Ньютона.
    double* state;            // Полное состояние, включая узлы обмена.
    double* inverse_mass;     // Два обратных массовых коэффициента на агрегат, для скаляров и для незакреплённого импульса.
    double* smoother;         // Исходная невязка, затем поправка сглаживателя на мелкой сетке.
    const double* start;      // Поле до обычного мелкосеточного шага в нумерации собственных строк.
    double fraction;          // Множитель агрегатной поправки или изменения газа за обычный псевдошаг.
    double gamma;             // Отношение теплоёмкостей для проверки допустимости пробы Эйлера.
    double turkel_min_mach;   // Нижняя граница β той же матрицы, что использует Ньютон.
    TimeOrigin origin;        // Газ, по которому зафиксирован временной блок.

    // Вычитает из произведения матрицы временной блок узла node.
    // Возвращает пространственную компоненту k компактной строки row.
    // Для сглаживания fine меняется на месте, поэтому все компоненты
    // этой строки записывает один исполнитель после общей проекции.
    AERO_HOST_DEVICE double turkel_product(MeshIndex row,MeshIndex node,unsigned k) const {
        const auto offset=row*width;
        const double mass=volumes[node]/steps.at(node,dt);
        turkel::TimeBlock time;
        if (!origin.state || !time.prepare(width-2,origin.at(row,node,width),gamma,turkel_min_mach,true))
            return HUGE_VAL;
        motion.at(wall,node,width-2).project_time(time);
        const double pressure=time.project(fine+offset);
        if (operation==RestrictProduct)
            return product[offset+k]-mass*(fine[offset+k]+time.correction(k,pressure));
        for (unsigned j=0;j<width;++j) {
            const auto index=offset+j;
            const bool fixed=dependent(node,j);
            const double spatial=product[index]-mass*(fine[index]+time.correction(j,pressure));
            fine[index]=fixed ? 0. : smoother[index]-spatial;
        }
        return 0.;
    }

    // У Ньютона матрица содержит временную диагональ, у стационарной задачи — только J.
    // Для одного узла используем ту же массу и тот же псевдошаг, что при сборке матрицы.
    AERO_HOST_DEVICE double spatial_product(MeshIndex index, MeshIndex node) const {
        return product[index] - (volumes[node]/steps.at(node,dt))*fine[index];
    }

    // Возвращает признак зависимой компоненты k в узле node тонкой сетки.
    AERO_HOST_DEVICE bool dependent(MeshIndex node,unsigned k) const {
        return viscosity::WallData::dependent(wall,node,k,width);
    }
    // Вычисляет одну компоненту ограниченного или продлённого вектора.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        const MeshIndex aggregate = i / width;
        const unsigned k = static_cast<unsigned>(i % width);
        double sum = 0., mass = 0.;
        for (MeshIndex j = offsets[aggregate]; j < offsets[aggregate+1]; ++j) {
            const MeshIndex row = members[j], node = owned ? owned[row] : row;
            const MeshIndex index = row*width+k;
            const bool fixed=dependent(node,k);
            if (turkel_min_mach && (operation==RestrictProduct || operation==SmoothingRhs)) {
                if (operation==SmoothingRhs ? !k : !fixed) sum+=turkel_product(row,node,k);
                continue;
            }
            switch (operation) {
            case CheckGas:
                if (k == 0) {
                    EulerState gas;
                    if (euler_state(width-2,state+node*width,gamma,&gas) != EulerStatus::Success) sum = 1.;
                }
                break;
            case RestrictResidual:
                // Для постсглаживания нужна невязка после обычного шага.
                smoother[index] = fine[index];
                if (!fixed) {
                    sum += fine[index]; // Интегральная невязка уже содержит площадь каждой грани.
                    mass += volumes[node] / steps.at(node, dt);
                }
                break;
            case RestrictProduct:
                // Из (J + V/dt) P e вычитаем временную часть до суммирования.
                if (!fixed) sum += spatial_product(index,node);
                break;
            case Prolong:
                // На изотермической стенке все изменения определяются поправкой плотности.
                if (wall && wall[node]>=viscosity::WallData::first) {
                    if (!k) {
                        fine[index]=coarse[i];
                        motion.at(wall,node,width-2).impose(width-2,fine+index);
                    }
                    break;
                }
                fine[index] = fixed ? 0. : coarse[i]; break;
            case HistoryDirection:
                fine[index] = fixed ? 0. : state[node*width+k]-start[index];
                break;
            case SmoothingRhs:
                // После продолжения e остаётся дефект b−JPe. Именно его должен
                // погасить сглаживатель, включая скачки на стыках агрегатов.
                fine[index] = fixed ? 0. : smoother[index] - spatial_product(index,node);
                break;
            case SaveField:
                fine[index] = state[node*width+k];
                break;
            case HistoryTrial:
            case TrialField: {
                // Каждую пробу строим заново от принятого газа. При нулевой доле
                // восстанавливаем исходные биты даже при переполнении поправки.
                double value = fine[index];
                if (!fixed && fraction != 0.) {
                    const double change = operation == HistoryTrial ? value-start[index] : coarse[i]+smoother[index];
                    value += fraction*change;
                }
                // Обмен с MPI и копирование на хост идут сразу после этой операции.
                // Исполнитель плотности записывает также весь заданный импульс.
                // Его собственные исполнители пропускают запись, исключая гонку на GPU.
                if (fraction!=0. && wall && wall[node] && (motion.velocity || wall[node]>1)) {
                    if (fixed) break;
                    if (!k) {
                        auto* u=state+node*width;
                        u[0]=value;
                        motion.at(wall,node,width-2).impose(width-2,u);
                        break;
                    }
                }
                state[node*width+k] = value;
                break;
            }
            }
        }
        // Для предварительного масштабирования энергии используем массу плотности.
        // Вклад закреплённых компонент исключён из правой части и произведения выше.
        if (operation == RestrictResidual && k<2) inverse_mass[2*aggregate+k] = mass > 0. ? 1./mass : 0.;
        if (operation == RestrictResidual || operation == RestrictProduct) coarse[i] = sum;
        if (operation == CheckGas) coarse[i] = sum;
    }
};

// Общие действия над короткими векторами грубого уровня.
struct VectorUpdate {
    // Доступные поэлементные преобразования грубого вектора.
    enum Operation { Clear, ScaleResidual, Add };
    // Операция текущего запуска ядра.
    Operation operation;
    double* target;          // Вектор, который обновляем.
    const double* source;    // Направление поиска или невязка.
    const double* diagonal;  // Обратная масса агрегата для предварительного масштабирования.
    double factor;           // Коэффициент при добавляемом направлении.
    unsigned width;          // Компоненты газа разделяют две массы каждого агрегата.
    // Обновляет одну компоненту рабочего вектора грубосеточной коррекции.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        switch (operation) {
        case Clear: target[i] = 0.; break;
        case ScaleResidual: {
            const auto aggregate=i/width;
            const auto component=i%width;
            const auto momentum=component>0 && component+1<width;
            target[i] = source[i]*diagonal[2*aggregate+unsigned(momentum)];
            break;
        }
        case Add: target[i] += factor*source[i]; break;
        }
    }
};
}
}
