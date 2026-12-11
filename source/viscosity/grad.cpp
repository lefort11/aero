#include "grad.h"
#include "pair_metric_storage.h"
#include "volume_simplices.h"
#include "../mesh/mesh.h"
#include <algorithm>
#include <cmath>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace aero {
namespace viscosity {
namespace metric_pages {
bool use_mapping(std::size_t bytes) {
#if defined(_WIN32) || defined(__linux__)
    return bytes >= 1024*1024;
#else
    (void)bytes;
    return false;
#endif
}

void* map(std::size_t bytes) {
#ifdef _WIN32
    if (void* p=VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE)) return p;
#elif defined(__linux__)
    void* p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p!=MAP_FAILED) return p;
#else
    (void)bytes;
#endif
    throw std::bad_alloc();
}

void unmap(void* ptr,std::size_t bytes) noexcept {
#ifdef _WIN32
    (void)bytes;
    VirtualFree(ptr,0,MEM_RELEASE);
#elif defined(__linux__)
    munmap(ptr,bytes);
#else
    (void)ptr;
    (void)bytes;
#endif
}

// first_byte — конец ранее освобождённых страниц. Округляем только конец
// нового префикса, чтобы соседняя ячейка могла дочитать всю свою метрику.
std::size_t discard(void* ptr,std::size_t first_byte,std::size_t end_byte) {
#if defined(_WIN32) || defined(__linux__)
    static const std::size_t page=[]() -> std::size_t {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize;
#else
        const long size=sysconf(_SC_PAGESIZE);
        if (size<=0) throw std::runtime_error("AES: cannot determine page size");
        return static_cast<std::size_t>(size);
#endif
    }();
    const auto end=end_byte/page*page;
    if (first_byte<end) {
        auto* start=static_cast<unsigned char*>(ptr)+first_byte;
#ifdef _WIN32
        if (!VirtualFree(start,end-first_byte,MEM_DECOMMIT))
            throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),"AES: VirtualFree");
#else
        if (madvise(start,end-first_byte,MADV_DONTNEED)!=0)
            throw std::system_error(errno,std::generic_category(),"AES: madvise");
#endif
    }
    return end;
#else
    (void)ptr;
    (void)first_byte;
    return end_byte;
#endif
}
}
namespace {
// Сохраняем только 28 различных пар восьми вершин. Для каждой пары подряд лежат 9 производных.
using PairProducts = FixedTensor<double,28,3,3>;
// AES использует след произведения градиентов для теплопроводности и полную
// матрицу для напряжений. Оба направления пары получаются из одной матрицы.
PairMetric make_metric(const PairProducts& products, unsigned pair_id, unsigned dim, double gamma, double prandtl, double (&diffusion)[2]) {
    PairMetric pair{};
    double trace = 0.;
    for (unsigned m = 0; m < dim; ++m) trace += products(pair_id,m,m);
    const double thermal = trace * gamma / prandtl;
    pair.heat = thermal / (gamma - 1.);
    diffusion[0] = diffusion[1] = std::abs(thermal);
    for (unsigned m = 0; m < dim; ++m)
        for (unsigned n = 0; n < dim; ++n)
            pair.stress(m, n) = PairMetric::stress_entry(m,n,trace,products(pair_id,m,n),products(pair_id,n,m));
    // Для прямой пары берём максимум сумм модулей по строкам, для обратной — по столбцам.
    for (unsigned m = 0; m < dim; ++m) {
        double row = 0., column = 0.;
        for (unsigned n = 0; n < dim; ++n) {
            row += std::abs(pair.stress(m, n));
            column += std::abs(pair.stress(n, m));
        }
        diffusion[0] = std::max(diffusion[0], row);
        diffusion[1] = std::max(diffusion[1], column);
    }
    return pair;
}
// Накапливает парные произведения и средние градиенты по симплексам элемента.
struct Geometry {
    // Обрабатываемый геометрический элемент.
    const Element& element;
    // Число пространственных направлений.
    unsigned dim;
    // Попарные интегралы градиентов базисных функций.
    PairProducts products;
    // Приёмник средних градиентов элемента.
    MeanGradient* mean;

    // Инвертируем матрицу рёбер симплекса. Столбцы обратной матрицы — градиенты
    // линейных базисных функций; первая функция дополняет остальные до единицы.
    void simplex(double weight, unsigned a, unsigned b, unsigned c = 0, unsigned d = 0) {
        const unsigned vertex[] = {a,b,c,d};
        FixedMatrix<double,3,6> matrix{};
        FixedMatrix<double,4,3> gradient{};
        for (unsigned i = 0; i < dim; ++i) {
            for (unsigned j = 0; j < dim; ++j)
                matrix(i, j) = element.position[vertex[i+1]][j] - element.position[a][j];
            matrix(i, dim+i) = 1.;
        }
        double determinant = 1.;
        for (unsigned j = 0; j < dim; ++j) {
            unsigned pivot = j;
            for (unsigned i = j+1; i < dim; ++i)
                if (std::abs(matrix(i, j)) > std::abs(matrix(pivot, j))) pivot = i;
            if (pivot != j) std::swap_ranges(matrix.row(j),matrix.row(j)+2*dim,matrix.row(pivot));
            const double scale = matrix(j, j);
            if (!scale) throw MeshError("AES: degenerate simplex in cell " + std::to_string(element.id));
            determinant *= scale;
            for (unsigned k = 0; k < 2*dim; ++k) matrix(j, k) /= scale;
            for (unsigned i = 0; i < dim; ++i) {
                if (i == j) continue;
                const double factor = matrix(i, j);
                for (unsigned k = 0; k < 2*dim; ++k) matrix(i, k) -= factor*matrix(j, k);
            }
        }
        for (unsigned i = 1; i <= dim; ++i)
            for (unsigned j = 0; j < dim; ++j) {
                gradient(i, j) = matrix(j, dim+i-1);
                gradient(0, j) -= gradient(i, j);
            }
        const double volume = std::abs(determinant) / (dim == 3 ? 6. : dim == 2 ? 2. : 1.);
        if (mean) {
            mean->volume += weight*volume;
            for (unsigned i=0;i<=dim;++i) for (unsigned j=0;j<dim;++j)
                mean->basis[vertex[i]][j] += weight*volume*gradient(i, j);
        }
        if (!(volume > 0. && std::isfinite(volume))) throw MeshError("AES: invalid simplex volume");
        for (unsigned i = 0; i <= dim; ++i)
            for (unsigned j = 0; j <= dim; ++j) {
                // Для обратного направления достаточно транспонировать эту же матрицу.
                if (vertex[i] >= vertex[j]) continue;
                const auto pair_id=Cell::pair_offset(8,vertex[i],vertex[j]);
                for (unsigned m = 0; m < dim; ++m)
                    for (unsigned n = 0; n < dim; ++n)
                        products(pair_id,m,n) += weight*volume*gradient(i, m)*gradient(j, n);
            }
    }
    // Каждая тройка вершин четырёхугольника входит в одно из двух разбиений.
    void quadrilateral() {
        for (unsigned omit = 0; omit < 4; ++omit) {
            unsigned v[3], n = 0;
            for (unsigned i = 0; i < 4; ++i) if (omit != i) v[n++] = i;
            simplex(.5, v[0], v[1], v[2]);
        }
    }
    // Разбивает элемент на симплексы и суммирует геометрические коэффициенты градиентов.
    void build() {
        const auto n = element.count;
        if (dim==3) {
            if (for_volume_tetrahedra(element,[&](double weight,unsigned a,unsigned b,unsigned c,unsigned d) {
                simplex(weight,a,b,c,d);
            })) return;
        } else {
            if (n == dim+1) { simplex(1.,0,1,2,3); return; }
            if (dim == 2 && n == 4) { quadrilateral(); return; }
        }
        throw MeshError("AES: unsupported topology in cell " + std::to_string(element.id));
    }
};
}

// Перенесённые элементы имеют общий ключ при точном совпадении относительных координат и рёбер.
GradientBuilder::ShapeKey GradientBuilder::shape_key(const Element& element, unsigned dim) {
    ShapeKey key{};
    for (unsigned i = 0; i < element.count; ++i) {
        key[4*i] = element.neighbours[i];
        for (unsigned j = 0; j < dim; ++j) key[4*i+1+j] = element.position[i][j];
    }
    return key;
}

void GradientBuilder::build_metrics(const Element& element, unsigned dim, double gamma, double prandtl,
                                    PairMetric* pairs, double* diffusion, MeanGradient* mean) {
    std::fill_n(diffusion,element.count,0.);
    if (mean) *mean = MeanGradient{};
    Geometry geometry{element,dim,{},mean};
    geometry.build();
    if (mean) for (auto& vertex : mean->basis)
        for (double& weight : vertex) weight /= mean->volume;
    for (unsigned i = 0; i < element.count; ++i) for (unsigned j = i+1; j < element.count; ++j) {
        double row_diffusion[2];
        *pairs++ = make_metric(geometry.products,Cell::pair_offset(8,i,j),dim,gamma,prandtl,row_diffusion);
        diffusion[i] += row_diffusion[0];
        diffusion[j] += row_diffusion[1];
    }
}

// Вычисляет геометрические и транспортные коэффициенты градиента одного элемента.
template<class Pairs>
void GradientBuilder::prepare_cached(const Element& element, unsigned dim, double gamma, double prandtl,
                                     Cell& cell, Pairs& pairs, MeanGradient* mean) {
    const auto key = shape_key(element,dim);
    auto found = shapes_.find(key);
    if (found != shapes_.end() && mean && !found->second.mean.volume) {
        shapes_.erase(found);
        found=shapes_.end();
    }
    if (found == shapes_.end()) {
        Shape shape{{},pairs.size(),{}};
        std::array<PairMetric,28> metrics;
        build_metrics(element,dim,gamma,prandtl,metrics.data(),
                      shape.diffusion.data(),mean ? &shape.mean : nullptr);
        pairs.insert(pairs.end(),metrics.begin(),metrics.begin()+element.pair_count());
        if (shapes_.size() >= cache_limit) shapes_.clear();
        found = shapes_.emplace(key,shape).first;
    }
    if (mean) *mean = found->second.mean;
    cell.first_pair = found->second.first_pair;
    std::copy_n(found->second.diffusion.begin(),cell.count,cell.diffusion);
}

void GradientBuilder::prepare(const Element& element,unsigned dim,double gamma,double prandtl,
                              Cell& cell,std::vector<PairMetric>& pairs,MeanGradient* mean) {
    prepare_cached(element,dim,gamma,prandtl,cell,pairs,mean);
}
void GradientBuilder::prepare(const Element& element,unsigned dim,double gamma,double prandtl,
                              Cell& cell,PairMetricStorage& pairs,MeanGradient* mean) {
    prepare_cached(element,dim,gamma,prandtl,cell,pairs.values_,mean);
}
}
}
