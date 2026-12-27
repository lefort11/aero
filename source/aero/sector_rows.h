#pragma once
#include "../mesh/turn.h"
#include "../bc/sector_image.h"
#include "../residual/residual_detail.h"
#include "../parallel/device_api.h"

namespace aero {

// Операции над парой используют одну раскладку и один план обмена. При
// проекции среднее берётся после переноса обеих половин в один базис.
struct SectorField {
    enum Mode { Gas, Scalar, Minimum, Viscous }; // Поправка газа, скаляр SA, шаг, диффузия.
    Mode mode; // Для градиента складываем векторы, для поправок берём среднее.
    double* data; // Изменяемый массив в памяти выбранного исполнителя.
    unsigned width; // Число компонент одной записи.
    bool compact; // Выбор между номерами строк СЛАУ и номерами узлов сетки.

    // Возвращает начало записи узла на выбранном уровне нумерации.
    AERO_HOST_DEVICE double* at(const SectorNode& row) const {
        return data+width*(compact?row.compact():row.node);
    }

    // Сохраняет компоненты поля или строку AES с мерой ограничения CFL.
    AERO_HOST_DEVICE void gather(const SectorNode& row,double* out) const {
        if (mode==Viscous) {
            const auto& r=reinterpret_cast<viscosity::Row*>(data)[row.node];
            for (unsigned j=0;j<width-1;++j) out[j]=r.residual[j];
            out[width-1]=r.cfl_rate;
            return;
        }
        for (unsigned j=0;j<width;++j) out[j]=at(row)[j];
    }

    // Присоединяет снимок соседа. На оси проектирует вектор на неподвижное подпространство.
    AERO_HOST_DEVICE void join(const SectorNode& row,const double* other,rotation::Turn turn) const {
        const bool viscous=mode==Viscous;
        const bool vector=mode==Gas || viscous;
        const unsigned offset=vector?1u:0u;
        const unsigned n=viscous?width-1:width;
        const unsigned dim=vector?n-2:n;
        double* dst;
        if (viscous) {
            auto& r=reinterpret_cast<viscosity::Row*>(data)[row.node];
            dst=r.residual;
            if (row.step()) r.cfl_rate+=other[n];
        } else
        dst=at(row);
        if (!row.step()) {
            if (vector) {
                const double a=euler_detail::dot(dim,dst+offset,turn.axis.begin());
                for (unsigned j=0;j<dim;++j) dst[offset+j]=a*turn.axis[j];
            }
            return;
        }
        double value[5]{};
        for (unsigned j=0;j<n;++j) value[j]=other[j];
        if (vector) {
            turn.sine*=-row.step();
            turn.apply(dim,value+offset);
        }
        for (unsigned j=0;j<n;++j) {
            if (mode==Minimum) dst[j]=::fmin(dst[j],value[j]);
            else dst[j]=(dst[j]+value[j])*(viscous?1.:.5);
        }
    }
};

// Обновляет только опоры, действительно используемые реконструкцией на текущей стадии.
struct SectorImages {
    const SectorImage* images; // Таблица доноров и поворотов.
    Coordinate axis; // Ось в базисе компонент импульса.
    MeshIndex first; // Первая свободная строка за обычным ореолом MPI.
    unsigned dim; // Размерность расчёта.
    double* field; // Поле с выделенным местом для повёрнутых опор.
    EulerState* gas; // Необязательный кэш, если остальные строки уже актуальны.
    double gamma; // Показатель адиабаты.
    bool scalar; // У SA одно значение, поворот компонент не требуется.

    // Копирует скаляры донора i и поворачивает только импульс. При необходимости обновляет кэш.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        const auto image=images[i];
        if (scalar) {
            field[first+i]=field[image.source];
            return;
        }
        auto* dst=field+(first+i)*(dim+2);
        for (unsigned c=0;c<dim+2;++c) dst[c]=field[image.source*(dim+2)+c];
        rotation::Turn{axis,image.sine,image.cosine}.apply(dim,dst+1);
        if (gas) residual_detail::decode_gas_row(dim,dst,gamma,gas[first+i]);
    }
};

// Локальная часть суммы на срезе. Обычные потоки по рёбрам уже получены со всех рангов.
struct SectorBalance {
    const SectorNode* rows; // Строки собственных узлов среза.
    residual_detail::Geometry grid; // Связность и меры площадок.
    EulerFluxResult* flux; // Готовые потоки, на срезах изначально нулевые.
    double* sums; // На строку приходится d+2 компонент потока и сумма для CFL.
    rotation::Turn turn; // От первого среза ко второму в базисе импульса.
    SectorField field; // При заданном data согласуем отдельное поле вместо интегрального потока.

    // Собирает локальный вклад i без записи в соседние контрольные объёмы.
    AERO_HOST_DEVICE void gather(MeshIndex i,double* row) const {
        if (field.data) {
            field.gather(rows[i],row);
            return;
        }
        const auto node=rows[i].node;
        const unsigned width=grid.components();
        if (!residual_detail::assemble_node_residual(grid,node,flux,row)) row[0]=HUGE_VAL;
        double sigma=0.;
        for (auto k=grid.offsets[node];k<grid.offsets[node+1];++k) {
            const auto f=grid.incidence[k].face();
            sigma+=flux[f].max_wave_speed*grid.surfaces[f].measure;
        }
        row[width]=sigma;
    }

    // Добавляет парный вклад в пустую запись среза i. На оси оставляем
    // только осевую проекцию суммы импульса, не удваивая скаляры и CFL.
    AERO_HOST_DEVICE void complete(MeshIndex i,const double* src) const {
        const auto row=rows[i];
        if (field.data) { field.join(row,src,turn); return; }
        const unsigned width=grid.components();
        auto& dst=flux[row.face];
        dst.components=width;
        if (row.step()) {
            for (unsigned c=0;c<width;++c) dst.flux[c]=src[c];
            auto back=turn;
            back.sine*=-row.step();
            back.apply(grid.dim,dst.flux+1);
            dst.max_wave_speed=src[width]/grid.surfaces[row.face].measure;
        } else {
            const double axial=euler_detail::dot(grid.dim,src+1,turn.axis.begin());
            for (unsigned k=0;k<grid.dim;++k) dst.flux[1+k]=axial*turn.axis[k]-src[1+k];
        }
    }

    // На одном исполнителе обе суммы живут в регистрах одного потока.
    // Два чтения завершаются до записи, шов не требует атомарных операций.
    // При наличии буфера MPI флаг finish выбирает фазу до или после обмена.
    AERO_HOST_DEVICE void process(MeshIndex i,bool finish) const {
        const auto row=rows[i];
        if (sums) {
            const unsigned stride=field.data?field.width:grid.dim+3;
            if (finish) complete(i,sums+stride*row.mate);
            else gather(i,sums+stride*i);
        } else if (row.step()>=0) {
            double a[6]{},b[6]{};
            gather(i,a);
            if (row.step()) {
                gather(row.mate,b);
                complete(row.mate,a);
                complete(i,b);
            } else complete(i,a);
        }
    }
};

// Для одной плоскости direction задаёт нормаль. На пересечении двух
// плоскостей в 3D это касательная к их общей прямой.
struct SymmetryNode {
    MeshIndex node; // Местный узел плоскости симметрии.
    Coordinate direction; // Единичное направление, в углу без степеней свободы нулевое.
    Coordinate velocity; // Скорость сетки в базисе импульса, единицы длины за единицу времени.
    bool tangent; // Сохраняем проекцию на направление вместо её удаления.

    // Добавляет ограничение с единичной нормалью normal в пространстве размерности d.
    // Повторные части одной плоскости не ограничивают касательное движение.
    void intersect(Coordinate normal,unsigned d) {
        if (tangent) {
            if (std::abs(dot3(direction,normal))>1.e-10) direction={};
            return;
        }
        const auto line=cross3(direction,normal);
        const double length=coordinate_length(line);
        if (length<=1.e-10) return;
        tangent=true;
        direction=d==3 ? line*(1./length) : Coordinate{};
    }
};

// Проекция узлового импульса после явной стадии. Масса и полная энергия уже
// обновлены по интегральным потокам, в том числе с работой движущейся плоскости.
struct SymmetryUpdate {
    const SymmetryNode* rows; // Отдельная запись на узел даже в углах.
    unsigned dim; // Размерность расчёта.
    bool linear; // В Linear хранятся пульсации скорости вместо импульса.
    double* field; // Изменяемое консервативное поле.
    EulerState* gas; // Необязательный кэш текущей стадии.
    double gamma; // Показатель адиабаты.

    // Удаляет нормальную часть относительной скорости узла i и освежает его кэш.
    AERO_HOST_DEVICE void operator()(MeshIndex i) const {
        const auto& row=rows[i];
        double* u=field+row.node*(dim+2);
        Coordinate relative{};
        for (unsigned k=0;k<dim;++k) relative[k]=u[k+1]-row.velocity[k]*u[0];
        const auto along=row.direction*dot3(row.direction,relative);
        for (unsigned k=0;k<dim;++k)
            u[k+1]=row.tangent ? row.velocity[k]*u[0]+along[k] : u[k+1]-along[k];
        if (gas && !linear) residual_detail::decode_gas_row(dim,u,gamma,gas[row.node]);
    }
};

#if defined(AERO_WITH_KOKKOS_GPU) || defined(AERO_BUILD_DEVICE_WORK)
namespace device_work {
extern "C" {
// Ставит проекцию count узлов в очередь устройства, возвращает текст ошибки или nullptr.
AERO_DEVICE_ENTRY const char* aero_device_symmetry(const SymmetryUpdate&,MeshIndex count);
// Запускает обновление count опор на GPU. Возвращает сообщение ошибки или nullptr.
AERO_DEVICE_ENTRY const char* aero_device_sector_images(const SectorImages&,MeshIndex count);
// Ставит сборку либо дополнение count строк шва в очередь GPU. nullptr означает успех.
AERO_DEVICE_ENTRY const char* aero_device_sector_balance(const SectorBalance&,MeshIndex count,bool complete);
}
}
#endif
}
