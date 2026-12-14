#pragma once
#include "../face_geometry.h"
#include <algorithm>
#include "../../mesh/mesh.h"
#include <cfloat>
#include <cstring>

namespace aero {
namespace turbulence {
// Максимум четырёх высот тетраэдра равен 3V / min(A), где A — площадь грани.
// Векторы рёбер отсчитываются от общей вершины; результат не зависит от её номера.
inline double tetrahedron_max_height(const Coordinate& a,const Coordinate& b,const Coordinate& c) {
    const auto bc=cross3(b,c);
    const double smallest=std::min(std::min(coordinate_length(cross3(a,b)),coordinate_length(cross3(a,c))),
                                  std::min(coordinate_length(bc),coordinate_length(cross3(b-a,c-a))));
    if (!(smallest>0.)) throw MeshError("DDES: tetrahedron has a zero-area face");
    return std::abs(dot3(a,bc))/smallest;
}

// Четыре самые длинные пары центров и верхняя граница для остальных пар.
struct NodeDiameter {
    float remaining=-1.f; // Верхняя оценка квадрата длины пятой пары, отрицательна без оценки.
    unsigned char left[4]{},right[4]{}; // Номера концов относительно начала строки.
    // Округление наружу сохраняет строгую границу, в том числе для малых площадей.
    void set_upper(double square) {
        if (square>FLT_MAX) { remaining=HUGE_VALF; return; }
        if (square>0. && square<FLT_MIN) { remaining=FLT_MIN; return; }
        remaining=static_cast<float>(square);
        if (remaining<square) remaining=::nextafterf(remaining,HUGE_VALF);
    }
};
// Кандидаты для близких направлений вихря. При выходе из доказанного
// углового диапазона максимальную проекцию снова ищем среди всех пар.
struct DirectionRange {
    std::int16_t axis[3]{}; // Компоненты центра области на равномерной сетке внутри единичной сферы.
    std::uint16_t radius_high=0; // Старшие биты положительного float, нижние биты округлены к нулю.
    unsigned char left[4]{},right[4]{}; // Индексы четырёх максимальных проекций.
    // Разность между текущей точной осью и центром сохранённой области.
    AERO_HOST_DEVICE Coordinate displacement(const Coordinate& current) const {
        constexpr double unit=1./32766.;
        return {{current[0]-axis[0]*unit,current[1]-axis[1]*unit,current[2]-axis[2]*unit}};
    }
    // Возвращает квадрат радиуса. Мантисса влияет только на размер области поиска.
    AERO_HOST_DEVICE double radius_squared() const {
        const std::uint32_t bits=static_cast<std::uint32_t>(radius_high)<<16;
        float value;
        ::memcpy(&value,&bits,sizeof(value));
        return value;
    }
    // После округления центра сужаем радиус на величину сдвига. Формат float
    // влияет только на число попаданий в область, сохраняющую точный максимум.
    AERO_HOST_DEVICE void set(const Coordinate& current,double radius) {
        for(unsigned j=0;j<3;++j) axis[j]=static_cast<std::int16_t>(current[j]*32766.);
        const double safe=::fmax(0.,radius-coordinate_length(displacement(current)));
        const double squared=safe*safe*(1.-4.*FLT_EPSILON);
        const float bounded=squared>=FLT_MIN ? static_cast<float>(squared) : 0.f;
        std::uint32_t bits;
        ::memcpy(&bits,&bounded,sizeof(bits));
        radius_high=static_cast<std::uint16_t>(bits>>16);
    }
};
// Повторяющийся фрагмент узловой связности. Центры элементов и граней имеют
// раздельные опорные номера, чтобы их разности повторялись на регулярных участках.
struct CenterPattern {
    std::uint32_t first,cells,count; // Начало относительных номеров, число элементов и общая длина.
};
// Привязывает общий список относительных номеров к центрам конкретного узла.
struct CenterAddress {
    std::uint32_t cell,face,pattern; // Опорный элемент, опорная грань и форма строки узла.
};
// Геометрия контрольной ячейки и рабочие поля узлового подсеточного фильтра.
struct NodeScale {
    // У первого внешнего ряда SLA датчик нужен внутреннему соседу. Геометрия
    // проекций в этом ряду уже не нужна, длину берём из объёма.
    enum class Zone : unsigned char { Outside, Inside, TiltOnly };
    const Zone* zone=nullptr; // По одному байту на узел только для частично активного направленного фильтра.
    // Пустая маска означает обычный расчёт по настройкам модели во всех узлах.
    AERO_HOST_DEVICE bool inside(MeshIndex n) const { return !zone || zone[n]==Zone::Inside; }
    bool active=false; // Геометрия связана с узлами пространственного оператора.
    GasFaces graph{}; // Общий с газом ориентированный граф площадок.
    MeshIndex edges=0; // Число внутренних площадок в начале таблицы.
    const double* volume=nullptr; // Объёмы контрольных ячеек в нумерации решателя.
    const double* edge_length=nullptr; // Статический масштаб узла по рёбрам или высотам тетраэдров.
    const Coordinate* centers=nullptr; // Центры элементов и граней в базисе решателя.
    const NodeDiameter* bounds=nullptr; // Оценки диаметра только для поперечных масштабов.
    DirectionRange* directions=nullptr; // Для каждой строки пишет только её собственный исполнитель.
    IndexArray<MeshIndex> offsets,indices; // Диапазоны центров и их номера для каждого узла.
    const CenterAddress* address=nullptr; // Упакованные ссылки для повторяющихся строк сетки.
    const CenterPattern* patterns=nullptr; // Геометрия расположения номеров, общая для группы узлов.
    const std::uint32_t* relative=nullptr; // Разности номеров внутри каждого образца связности.
    double* tilt=nullptr; // Локальный VTM, включая значения соседей после обмена MPI.

    // В общей сетке соседние строки ссылаются на общий центр. После обмена
    // периодических смещений каждая строка хранит свои локальные координаты.
    struct CenterList {
        const NodeScale& grid; // Координаты центров и выбранная раскладка индексов.
        MeshIndex first,count; // Начало строки и число примыкающих центров.
        std::uint32_t cell,face,split; // Опорные номера и граница между элементами и гранями.
        // Восстанавливает исходный номер центра только целочисленными операциями.
        AERO_HOST_DEVICE Coordinate point(MeshIndex i) const {
            const auto entry=first+i;
            if (grid.relative) return grid.centers[(i<split ? cell : face)+grid.relative[entry]];
            return grid.centers[grid.indices ? grid.indices[entry] : entry];
        }
    };
    // Раскрывает описание строки один раз перед вычислением проекций.
    AERO_HOST_DEVICE CenterList points(MeshIndex n) const {
        if (address) {
            const auto row=address[n];
            const auto pattern=patterns[row.pattern];
            return {*this,pattern.first,pattern.count,row.cell,row.face,pattern.cells};
        }
        return {*this,offsets[n],offsets[n+1]-offsets[n],0,0,0};
    }
    // Даёт общей проверке диаметра доступ к четырём предвыбранным диагоналям.
    template<class Pairs> struct LongPairs {
        const CenterList& list; // Строка геометрии текущего узла.
        const Pairs& bound; // Пары для текущей строки.
        // Возвращает вектор по двум локальным номерам центров.
        AERO_HOST_DEVICE Coordinate long_diagonal(unsigned k) const {
            return list.point(bound.left[k])-list.point(bound.right[k]);
        }
    };

    // Характерная длина по мере контрольной ячейки в размерности задачи.
    AERO_HOST_DEVICE double volume_length(MeshIndex n,unsigned dim) const {
        return dim==3 ? ::cbrt(volume[n]) : dim==2 ? ::sqrt(volume[n]) : volume[n];
    }
    // Корень вычисляется лишь когда модель действительно использует объёмный масштаб.
    AERO_HOST_DEVICE double volume_square(MeshIndex n,unsigned dim) const {
        const double length=volume_length(n,dim);
        return length*length;
    }
    // Размер узла поперёк единичной оси. Для Delta_omega нужна толщина вдоль
    // оси, для Delta_omega_tilde и SLA — наибольшее расстояние между проекциями.
    AERO_HOST_DEVICE double directional_square(MeshIndex n,Scale scale,const Coordinate& axis,unsigned dim) const {
        const auto list=points(n);
        if (!list.count) return volume_square(n,dim);
        double result;
        if (bounds && bounds[n].remaining>=0.) {
            auto& range=directions[n];
            const auto change=range.displacement(axis);
            if (dot3(change,change)<range.radius_squared()) {
                const LongPairs<DirectionRange> pairs{list,range};
                double best=0.;
                for(unsigned k=0;k<4;++k) best=::fmax(best,transverse_square(axis,pairs.long_diagonal(k)));
                return best/3.;
            }
            const LongPairs<NodeDiameter> geometry{list,bounds[n]};
            if (try_transverse_filter(geometry,axis,bounds[n].remaining,result)) return result;
            LongestPairs ranked;
            const auto count=static_cast<unsigned>(list.count);
            for(unsigned i=1;i<count;++i) {
                const auto current=list.point(i);
                for(unsigned j=0;j<i;++j)
                    ranked.consider(i,j,transverse_square(axis,current-list.point(j)));
            }
            // Проекция любой диагонали меняется не более чем на её длину,
            // умноженную на изменение оси. Зазор между первой и пятой проекциями
            // допускает две такие ошибки. Запас покрывает округления double.
            const double longest=coordinate_length(geometry.long_diagonal(0));
            const double gap=::sqrt(ranked.square[0])-::sqrt(ranked.square[4])-64.*DBL_EPSILON*longest;
            const double radius=gap>0. && longest>0. ? .49*gap/longest : 0.;
            range.set(axis,radius);
            for(unsigned k=0;k<4;++k) {
                range.left[k]=static_cast<unsigned char>(ranked.left[k]);
                range.right[k]=static_cast<unsigned char>(ranked.right[k]);
            }
            return ranked.square[0]/3.;
        }
        const auto origin=list.point(0);
        double low=0.,high=0.,diameter=0.;
        for (MeshIndex p=1;p<list.count;++p) {
            const auto current=list.point(p);
            if (scale==Scale::Omega) {
                const double height=dot3(current-origin,axis);
                low=::fmin(low,height);
                high=::fmax(high,height);
            } else {
                for (MeshIndex q=0;q<p;++q)
                    diameter=::fmax(diameter,transverse_square(axis,current-list.point(q)));
            }
        }
        if (scale==Scale::Omega) return high>low ? volume[n]/(high-low) : volume_square(n,dim);
        return diameter/3.;
    }
    // Адаптер позволяет использовать общую формулу ориентации по завихренности.
    struct Extent {
        const NodeScale& grid; // Узловые геометрические таблицы.
        MeshIndex node; // Узел, в котором вычисляется масштаб.
        unsigned dim; // Размерность объёмного масштаба при неопределённом вихре.
        // Возвращает квадрат выбранного линейного масштаба.
        AERO_HOST_DEVICE double length_squared(Scale scale,unsigned,const Coordinate& axis) const {
            if (scale==Scale::Min || scale==Scale::Max) {
                const double value=grid.edge_length[node];
                return value*value;
            }
            if (scale==Scale::Vol || !grid.inside(node)) return grid.volume_square(node,dim);
            return grid.directional_square(node,scale,axis,dim);
        }
    };
    // Узловой градиент скорости по теореме Гаусса. На внутренней площадке
    // берём полусумму скоростей концов, на граничной — значение самого узла.
    template<class Gas>
    AERO_HOST_DEVICE double gradient(MeshIndex n,unsigned dim,const Gas* gas,VelocityGradient& grad,
                                     double* stage_frequency=nullptr) const {
        // Размерность определяется сеткой. Границы циклов заданы вместимостью
        // тензора, чтобы каждое слагаемое на GPU попадало в свой регистр.
        const auto row=graph.row(n);
        double speed=0.,area=0.;
        for (auto k=row.first;k<row.end;++k) {
            const auto side=graph.incidence[k];
            if (side.face()>=edges) continue;
            const auto term=graph.read(n,k,edges,dim);
            for (unsigned j=0;j<3;++j) if (j<dim) area+=::fabs(term.area[j]);
            for (unsigned i=0;i<3;++i) if (i<dim) {
                const double value=gas[term.neighbour].velocity[i];
                speed=::fmax(speed,::fmax(::fabs(value),::fabs(gas[n].velocity[i])));
                for (unsigned j=0;j<3;++j) if (j<dim)
                    grad(i,j)+=(value-gas[n].velocity[i])*term.area[j];
            }
        }
        // Девять производных в 3D используют один объём. Прямое деление
        // сохраняет диапазон для ячеек, у которых обратный объём переполняется.
        const bool scale_by_inverse=volume[n]>=DBL_MIN;
        const double inverse=(scale_by_inverse || stage_frequency) ? reciprocal(volume[n]) : 0.;
        // Частота SA строится из интегралов производных. Записываем её до
        // масштабирования тензора точно с тем же множителем, что и в строке переноса.
        if (stage_frequency) stage_frequency[n]=production_frequency(dim,grad,inverse);
        if (scale_by_inverse) {
            for (unsigned i=0;i<3;++i) if (i<dim)
                for (unsigned j=0;j<3;++j) if (j<dim) grad(i,j)*=inverse;
        } else {
            for (unsigned i=0;i<3;++i) if (i<dim)
                for (unsigned j=0;j<3;++j) if (j<dim) grad(i,j)/=volume[n];
        }
        return (16.*DBL_EPSILON*speed)*(area/volume[n]);
    }
    // Осредняем VTM узла и ближайших соседей по исходным рёбрам.
    AERO_HOST_DEVICE double mean_tilt(MeshIndex n) const {
        double sum=tilt[n];
        MeshIndex count=1;
        const auto row=graph.row(n);
        for(auto k=row.first;k<row.end;++k) {
            const auto side=graph.incidence[k];
            if (side.face()>=edges) continue;
            const auto face=graph.faces[side.face()];
            sum+=tilt[face.begin==n ? face.end : face.begin];
            ++count;
        }
        return sum/static_cast<double>(count);
    }
};
}
}
