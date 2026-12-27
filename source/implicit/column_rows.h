#pragma once
#include "../parallel/index_rows.h"
#include "../cv/flux_surface.h"
#include "index_list.h"
#include "../viscosity/grad.h"

namespace aero {
namespace implicit {
// Приёмник индексов CSR. Выбор разрядности делает владелец массива до запуска.
struct ColumnOutput {
    MeshIndex* wide; // Полный формат либо nullptr.
    std::uint32_t* narrow; // Сокращённый формат либо nullptr.
    // Сохраняет индекс v в позиции k. Пределы проверяются по размеру графа.
    AERO_HOST_DEVICE void set(MeshIndex k,MeshIndex v) const {
        if (wide) wide[k]=v;
        else narrow[k]=static_cast<std::uint32_t>(v);
    }
    // Возвращает представление для сборщика производных без копирования.
    IndexList view() const {return narrow?IndexList(narrow):IndexList(wide);}
};

// Одна нумерация столбцов для штатной сетки и подвижного графа.
// Матрица содержит только собственные строки, столбцы включают ореол.
struct ColumnRows {
    MeshIndex edges=0; // Номер первой физической площадки.
    const MeshIndex* owned=nullptr; // Из номера строки в номер узла, nullptr для сплошных строк.
    residual_detail::SurfaceTable faces{}; // Концы направленных и обычных рёбер.
    IndexArray<MeshIndex> offsets{}; // Границы строк инцидентности по узлам.
    residual_detail::FaceIncidence incidence{}; // Номера площадок в исходном порядке.
    viscosity::CellTable cells{}; // Элементы для полного графа AES.
    IndexArray<MeshIndex> starts{},entries{}; // Границы и индексы вхождений элементов.
    // Отображает локальную строку r в узел сетки.
    AERO_HOST_DEVICE MeshIndex node(MeshIndex r) const {return owned?owned[r]:r;}
    // Считает верхнюю границу длины строки до удаления повторов, включая диагональ.
    AERO_HOST_DEVICE MeshIndex capacity(MeshIndex r) const {
        const auto i=node(r);
        auto n=1+offsets[i+1]-offsets[i];
        if (starts) for (auto k=starts[i];k<starts[i+1];++k) n+=cells[entries[k]/8].count;
        return n;
    }
    // Возвращает соседний узел в позиции p или i для границы и петли.
    AERO_HOST_DEVICE MeshIndex other(MeshIndex i,MeshIndex p) const {
        const auto f=incidence[p].face();
        if (f>=edges) return i;
        const auto& e=faces[f];
        return e.begin==i?e.end:e.begin;
    }
    // Строит в dst строку r с диагональю впереди. Возвращает число уникальных блоков.
    AERO_HOST_DEVICE MeshIndex gather(MeshIndex r,MeshIndex* dst) const {
        const auto i=node(r);
        MeshIndex n=1;
        dst[0]=i;
        for (auto p=offsets[i];p<offsets[i+1];++p) {
            const auto j=other(i,p);
            if (j!=i) dst[n++]=j;
        }
        if (starts) for (auto k=starts[i];k<starts[i+1];++k) {
            const auto& cell=cells[entries[k]/8];
            for (unsigned j=0;j<cell.count;++j) if (cell.node[j]!=i) dst[n++]=cell.node[j];
        }
        row_loop::order(dst+1,n-1,row_loop::Earlier{});
        MeshIndex count=1;
        for (MeshIndex j=1;j<n;++j) if (dst[j]!=dst[count-1]) dst[count++]=dst[j];
        return count;
    }
    // Переносит строку в CSR с позиции start и отмечает повторные площадки.
    // Старший бит в рабочей строке свободен, так как её номера адресуют массивы
    // узлов в памяти. В постоянный массив столбцов этот бит не попадает.
    AERO_HOST_DEVICE void write(MeshIndex r,MeshIndex start,MeshIndex* src,MeshIndex n,
                                ColumnOutput columns,ColumnOutput neighbour) const {
        constexpr MeshIndex used=MeshIndex(1)<<63;
        for (MeshIndex j=0;j<n;++j) columns.set(start+j,src[j]);
        const auto i=node(r);
        for (auto p=offsets[i];p<offsets[i+1];++p) {
            const auto j=other(i,p);
            if (i==j) {neighbour.set(p,0);continue;}
            MeshIndex a=1,b=n;
            while (a<b) {
                const auto k=a+(b-a)/2;
                if ((src[k]&~used)<j) a=k+1;
                else b=k;
            }
            neighbour.set(p,2*(start+a)+MeshIndex((src[a]&used)!=0));
            src[a]|=used;
        }
    }
};

// Буферы на текущей карте. Между проходами хост читает только итоговые длины.
struct ColumnPlan {
    ColumnRows input; // Геометрия на активном исполнителе.
    MeshIndex count=0; // Число собственных строк.
    MeshIndex* raw=nullptr; // Начала строк до удаления повторов.
    MeshIndex* scratch=nullptr; // Кандидаты столбцов текущего графа.
    MeshIndex* sizes=nullptr; // Число различных столбцов каждой строки.
    MeshIndex* rows=nullptr; // Границы итоговых строк CSR.
    ColumnOutput columns{},neighbour{}; // Номера узлов и коды вхождений в матрице.
    // Выполняет один проход после выделения его выходов. Номер шага задаёт
    // владелец, в том числе для ранга без собственных строк.
    template<class Space> void run(const Space& exec,unsigned pass) const {
        const auto q=*this;
        if (pass==0) {
            row_loop::prefix(exec,count,KOKKOS_LAMBDA(MeshIndex r){return q.input.capacity(r);},raw);
        } else if (pass==1) {
            row_loop::for_indices(exec,"Aero: unique matrix columns",count,KOKKOS_LAMBDA(MeshIndex r) {
                q.sizes[r]=q.input.gather(r,q.scratch+q.raw[r]);
            });
            row_loop::scan(exec,count,sizes,rows);
        } else {
            row_loop::for_indices(exec,"Aero: CSR neighbour slots",count,KOKKOS_LAMBDA(MeshIndex r) {
                q.input.write(r,q.rows[r],q.scratch+q.raw[r],q.sizes[r],q.columns,q.neighbour);
            });
        }
    }
};
}
}
