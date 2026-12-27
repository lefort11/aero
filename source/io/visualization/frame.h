#pragma once
#include "../fwh/sources.h"
#include "../fields.h"
#include <fstream>
#include <iomanip>

namespace aero {
// Снимок хранит абсолютную скорость в осях своей исходной сетки. Эти данные
// используются обоими визуализаторами, в том числе при отдельном запуске visfield.
class DisplayFrame {
    Coordinate center_{}; // Точка на оси в единицах длины сетки.
    Coordinate axis_{}; // Единичное направление оси, ноль у обычного снимка.
    fwh::Spin spin_{}; // Один поворот на весь кадр.
    const Field* velocity_[3]{}; // Столбцы компонент скорости в произвольном порядке.
public:
    // Связывает закон движения и снимок. Без снимка оставляет исходные координаты.
    DisplayFrame(const FieldSnapshot* snapshot,const fwh::Motion* motion) {
        if (!snapshot || !motion || !motion->attached() || !motion->angle(snapshot->time)) return;
        axis_=motion->axis;
        center_=motion->center;
        spin_=fwh::spin(*motion,snapshot->time);
        for (const auto& f:snapshot->fields) {
            const int k=component(f);
            if (k<0) continue;
            for (const auto* v:velocity_) if (v && (v->location!=f.location || v->values.size()!=f.values.size()))
                throw FieldError("Velocity components must share the same entities");
            if (velocity_[k]) throw FieldError("Duplicate velocity component: "+f.name);
            velocity_[k]=&f;
        }
        // Вдоль оси поворота недостающая компонента не влияет на две остальные.
        for (int k=0;k<3;++k) if (velocity_[k]) for (int j=0;j<3;++j) if (!velocity_[j]) {
            Coordinate unit{};
            unit[j]=1.;
            if (std::abs(vector(unit)[k])>1.e-14)
                throw FieldError("Laboratory velocity requires the other velocity components in this snapshot");
        }
    }

    // Возвращает true только при фактическом повороте сетки относительно файла.
    bool active() const { return dot3(axis_,axis_)>0.; }
    // Определяет номер компоненты скорости или −1 для скаляра.
    int component(const Field& f) const {
        if (!active() || f.components.size()!=1) return -1;
        return f.name=="ux"?0:f.name=="uy"?1:f.name=="uz"?2:-1;
    }
    // Столбец k для совместного чтения векторов из файла MPI.
    const Field* velocity(unsigned k) const {return velocity_[k];}
    // Поворачивает уже абсолютную скорость u. Добавки скорости сетки здесь нет.
    Coordinate vector(Coordinate u) const {return spin_.apply(axis_,u);}
    // Преобразует координаты x в лабораторные вокруг центра выбранного блока.
    Coordinate point(Coordinate x) const {return center_+vector(x-center_);}
    // Собирает значение компоненты k в узле или ячейке i без копирования поля.
    double speed(unsigned k,std::size_t i) const {
        Coordinate u{};
        for (unsigned j=0;j<3;++j) if (const auto* f=velocity_[j]) {
            // При встроенном экспорте снимок ещё хранит double. Поворачиваем
            // те же компоненты, которые visfield прочитает из файла этой точности.
            const auto v=f->values[i];
            u[j]=f->precision==FieldPrecision::Float32 ? static_cast<float>(v) : v;
        }
        return vector(u)[k];
    }
};

// Записывает рядом со снимком его привязку к сетке и началу отсчёта времени.
// На каждом снимке оставляем и готовый угол, включая фиксированную фазу steady.
inline void write_motion(const std::string& path,const FieldSnapshot& snapshot,const fwh::Motion& motion) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<"AEROMOTION 1\n"<<snapshot.mesh_sha256<<'\n'
       <<snapshot.step<<' '<<snapshot.time<<' '<<motion.angle(snapshot.time)<<'\n';
    for (double x:motion.center) out<<x<<' ';
    out<<'\n';
    for (double x:motion.axis) out<<x<<' ';
    out<<'\n';
    out.close();
    if (!out) throw FieldError("Cannot write motion: "+path);
}

// В отсутствие описания старые снимки по-прежнему читаются в исходных осях.
// Сверяет отпечаток, номер и время для защиты от подмены кадра с тем же именем.
inline fwh::Motion read_motion(const std::string& path,const FieldSnapshot& snapshot) {
    std::ifstream in(path);
    fwh::Motion law;
    if (!in) return law;
    in.imbue(std::locale::classic());
    std::string magic,digest;
    unsigned version=0;
    std::uint64_t step=0;
    double time=0.;
    in>>magic>>version>>digest>>step>>time>>law.phase;
    for (auto& x:law.center) in>>x;
    for (auto& x:law.axis) in>>x;
    if (!in || magic!="AEROMOTION" || version!=1 || digest!=snapshot.mesh_sha256 ||
        step!=snapshot.step || time!=snapshot.time || !std::isfinite(law.phase) ||
        !std::isfinite(coordinate_length(law.center)) || !(std::abs(coordinate_length(law.axis)-1.)<1.e-12))
        throw FieldError("Invalid or mismatched snapshot motion: "+path);
    return law;
}
}
