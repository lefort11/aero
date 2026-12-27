#pragma once
#include "../mesh/mesh_index.h"
#include "../parallel/kernel_math.h"

namespace aero {
namespace viscosity {
// Связи в узле прилипания. Скорость выражена в базисе газа. Для
// неподвижной изотермической стенки вектор скорости хранить не требуется.
struct WallState {
    const double* velocity; // d компонент скорости стенки, nullptr соответствует покою.
    double internal; // Удельная внутренняя энергия стенки, нуль для адиабатической.

    // Нужна ли проекция, зависящая от плотности, помимо нулевого импульса.
    AERO_HOST_DEVICE bool prescribed() const { return velocity || internal>0.; }
    // Возвращает заданную полную энергию на единицу массы в данном узле.
    AERO_HOST_DEVICE double specific(unsigned d) const {
        double energy=internal;
        if (velocity) for (unsigned j=0;j<d;++j) energy+=.5*velocity[j]*velocity[j];
        return energy;
    }
    // После изменения плотности восстанавливает заданные компоненты U.
    // Это же отображение действует на приращения и на столбцы якобиана.
    AERO_HOST_DEVICE void constrain(unsigned d,double* u) const {
        for (unsigned j=0;j<d;++j) u[1+j]=velocity?u[0]*velocity[j]:0.;
        if (internal>0.) u[d+1]=u[0]*specific(d);
    }
    // Для прохода по всем узлам меняет лишь строки с заданными связями.
    // Нулевой импульс обычной неподвижной стенки уже закреплён в невязке.
    AERO_HOST_DEVICE void impose(unsigned d,double* u) const {
        if (prescribed()) constrain(d,u);
    }
    // Проецирует поправку ранга один к временной матрице Туркеля на связь E с ρ.
    // Меняется только направление поправки в time. Единичная часть массы остаётся обратимой.
    template<class Time>
    AERO_HOST_DEVICE void project_time(Time& time) const {
        if (internal>0.) time.gas.enthalpy=specific(time.dim);
    }
    // При старте в узле адиабатической стенки сохраняется внутренняя энергия.
    // Изотермическая связь полностью задаёт E, независимо от исходной температуры.
    AERO_HOST_DEVICE void initialize(unsigned d,double* u) const {
        if (internal>0.) { impose(d,u); return; }
        for (unsigned j=1;j<=d;++j) {
            u[d+1]-=.5*(u[j]/u[0])*u[j];
            u[j]=0.;
        }
        impose(d,u);
        if (velocity) for (unsigned j=0;j<d;++j) u[d+1]+=.5*velocity[j]*u[1+j];
    }
    // Заменяет зависимые строки баланса. Для движущейся теплоизолированной
    // стенки сохраняется работа реакции, для заданного T энергия следует за массой.
    AERO_HOST_DEVICE void project(unsigned d,double* row) const {
        if (internal>0.) { impose(d,row); return; }
        if (velocity) for (unsigned j=0;j<d;++j) {
            const double momentum=velocity[j]*row[0];
            row[d+1]+=velocity[j]*(momentum-row[1+j]);
            row[1+j]=momentum;
        }
    }
    // Проецирует столбцы плотного или упакованного пространственного блока.
    // Масса временного слоя добавляется после проекции.
    template<class Block>
    AERO_HOST_DEVICE void matrix(unsigned d,Block block) const {
        const unsigned width=d+2;
        for (unsigned c=0;c<width;++c) {
            double column[5];
            for (unsigned k=0;k<width;++k) column[k]=block[k*width+c];
            project(d,column);
            for (unsigned k=1;k<width;++k) block.set(k*width+c,column[k]);
        }
    }
    // Доступ к локальному диагональному блоку в том же формате, что и у соседей.
    struct Diagonal {
        double* data; // Коэффициенты по строкам в локальной памяти исполнителя.
        // Читает коэффициент с линейным индексом k.
        AERO_HOST_DEVICE double operator[](unsigned k) const {return data[k];}
        // Заменяет коэффициент k значением x.
        AERO_HOST_DEVICE void set(unsigned k,double x) const {data[k]=x;}
    };
};

// Массивы общие для невязки, неявного шага и переноса multigrid.
// Отдельных массивов температур у обычной адиабатической задачи нет.
struct WallData {
    const double* velocity; // Скорость по узлам блока, nullptr для неподвижной сетки.
    const double* thermal; // Справочник внутренних энергий по коду маски AES.
    // Значения от 2 до 254 индексируют справочник. Для остальных температур
    // код 255 адресует запасную часть таблицы по узлу без ограничения числа меток.
    enum : unsigned { first=2, overflow=255 };
    // Признак заданной компоненты k в строке ширины width, включая энергию при T=const.
    AERO_HOST_DEVICE static bool dependent(const unsigned char* wall,MeshIndex i,unsigned k,unsigned width) {
        return wall && wall[i] && k && (k+1<width || wall[i]>=first);
    }
    // Возвращает связи в узле i размерности d. Для внутренней точки они пусты.
    AERO_HOST_DEVICE WallState at(const unsigned char* wall,MeshIndex i,unsigned d) const {
        const unsigned code=wall?wall[i]:0;
        const double e=code<first?0.:thermal[code==overflow?overflow-first+i:code-first];
        return {code && velocity?velocity+i*d:nullptr,e};
    }
};
}
}
