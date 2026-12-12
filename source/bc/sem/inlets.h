#pragma once
#include "geometry.h"
#include "update.h"
#include <algorithm>
#include <stdexcept>

namespace aero {
namespace sem {
// Привязывает физическую координату к ближайшему центру решётки.
// Все центры, в том числе продольные, выбираются на хосте до запуска ядра.
struct Position {
    double center;   // Целый номер центра до периодического приведения.
    Weights weights; // Веса левого, среднего и правого вихрей.

    // У половинной координаты один из крайних весов в точности равен нулю.
    explicit Position(double coordinate)
        : center(std::floor(coordinate+.5)), weights(Weights::around(coordinate-center)) {}
};

// Одна секция bc.txt. Разные секции могут иметь разные масштабы и скорости конвекции.
struct Inlet {
    std::shared_ptr<const Options> options; // Неизменные параметры секции.
    std::vector<Site> sites;                // Геометрия на CPU до переноса или на весь расчёт CPU.
    Update update{};                        // Постоянные указатели, проекции и переменные веса стадии.
    MeshIndex count = 0;                    // Число площадок сохраняется и после выгрузки геометрии.

    // Одинаковая для всех площадок ось сразу включает нормировку парной разности.
    Inlet(const BoundaryProfile& profile, const CvVector* axes) : options(profile.synthetic) {
        const auto axis = vector(profile.axis);
        update.period = options->period;
        const double rms = options->rms[0] / (update.period ? std::sqrt(2.) : 1.);
        for (unsigned k=0; k<3; ++k) update.axis[k] = axis.dot(axes[k])*rms;
    }

    // Переводит ближайший центр в циклическую нумерацию хеша, в том числе левее нуля.
    static unsigned index(const Position& position) {
        return static_cast<unsigned>(static_cast<int>(position.center));
    }

    // Один раз вычисляет веса поперечного сечения и проекции в базис импульса.
    void append(MeshIndex piece, const EulerState& gas, const CvVector* axes, const SectionPoint& point) {
        const Position row(point.row), column(point.column);
        Site site{};
        site.piece = piece;
        site.row_index = index(row);
        site.column_index = (update.period && column.center==0. ? update.period : index(column))-1u;
        site.second = column.weights;
        site.enthalpy = gas.enthalpy;
        for (unsigned k=0; k<3; ++k) {
            site.first.w[k] = row.weights.w[k]*point.amplitude;
            site.mean[k] = gas.velocity[k];
            site.first_axis[k] = point.first.dot(axes[k])*options->rms[1];
            site.second_axis[k] = point.second.dot(axes[k])*options->rms[2];
        }
        sites.push_back(site);
        count = sites.size();
    }

    // Время физическое, поэтому повторная стадия и рестарт не расходуют случайных чисел.
    // Сдвиг на 3..N-3 исключает общие знаки в двух тройках данного сечения.
    void prepare(double time) {
        const auto& p = *options;
        const double distance = time*p.convection/p.length[0];
        if (!(distance >= 0. && distance < 4503599627370496.))
            throw std::invalid_argument("SEM: axial grid coordinate outside the exact integer range");
        const Position plane(distance);
        const double ramp = time < p.ramp_time ? smooth(time/p.ramp_time) : 1.;
        for (unsigned i=0; i<3; ++i) {
            const auto id = static_cast<MeshIndex>(plane.center)+i;
            const unsigned key = mix(static_cast<unsigned>(id) ^ mix(p.seed+static_cast<unsigned>(id>>32)));
            const unsigned shift = p.period ? 3u+mix(key^0x9e3779b9u)%(p.period-5u) : 0u;
            update.layers[i] = {key, shift, ramp*plane.weights.w[i]};
        }
    }
};

// Владелец компактных входов одного MPI-процесса. Пустой список не выделяет память.
class Inlets {
    std::vector<Inlet> groups_; // Одна запись на реально представленную на процессе секцию.

public:
    // Привязывает площадку к секции после проверки пространственной огибающей.
    void append(const BoundaryProfile& profile, MeshIndex piece, const EulerState& gas, const CvVector* axes,
                const Coordinate& offset, double radius) {
        SectionPoint point{};
        if (!point.project(*profile.synthetic,profile.axis,offset,radius)) return;
        std::size_t index = 0;
        while (index < groups_.size() && groups_[index].options != profile.synthetic) ++index;
        if (index == groups_.size()) groups_.emplace_back(profile,axes);
        groups_[index].append(piece,gas,axes,point);
    }

    // Суммирует активные площадки для диагностики пустого входа на всей сетке.
    MeshIndex count() const {
        MeshIndex total = 0;
        for (const auto& group : groups_) total += group.count;
        return total;
    }

    // Учитывает геометрию в пробной раскладке GPU и загружает её при окончательной.
    // Устройство пишет в ту же таблицу, которую читают штатные граничные потоки.
    template<class Storage>
    BoundaryPatchView upload(Storage& storage, BoundaryPatchView view) {
        ProfileState* profiles = nullptr;
        view = upload_boundary_patches(storage,view,&profiles);
        for (auto& group : groups_) {
            group.update.profiles = profiles;
            group.update.sites = storage.upload(group.sites);
            if (group.update.sites) std::vector<Site>().swap(group.sites);
        }
        return view;
    }

    // Готовит только скалярные параметры. CPU читает исходный список без его копирования.
    template<class Launch>
    void visit(double time, ProfileState* profiles, const Launch& launch) {
        for (auto& group : groups_) {
            group.prepare(time);
            auto work = group.update;
            const bool device = work.sites != nullptr;
            if (!device) {
                work.sites = group.sites.data();
                work.profiles = profiles;
            }
            launch(work,group.count,device);
        }
    }
};
}
}
