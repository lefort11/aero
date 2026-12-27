// Kokkos launches the same numerical operators on CUDA and HIP.
#define AERO_BUILD_DEVICE_WORK
#include <Kokkos_Core.hpp>
#include "device_api.h"
#include "../implicit/block_jacobi_detail.h"
#include "../implicit/csgs_sweep.h"
#include "../implicit/matrix_execution.h"
#include "../implicit/column_rows.h"
#include "../implicit/bicgstab_vectors.h"
#include "../implicit/newton_vectors.h"
#include "../implicit/time_prediction.h"
#include "../io/steady_report.h"
#include "../multigrid/transfer.h"
#include "device_execution.h"

namespace aero {
namespace device_work {
// Проводит проход pass построителя CSR в контексте выбранной карты.
const char* aero_device_columns(int device,const implicit::ColumnPlan& plan,unsigned pass) {
    return on_device(nullptr,[&](const Execution& exec){plan.run(exec,pass);},device);
}
// Выделяет память диагональных блоков предобусловливателя на GPU.
const char* aero_device_jacobi_allocate(int device, implicit::JacobiBlocks& blocks) {
    return on_device(nullptr, [&](const Execution&) {
        // Пустому MPI-разделу не нужны буферы. Проверка номера карты уже выполнена.
        if (!blocks.nodes)
            return;
        Execution::memory_space memory;
        const auto rows = blocks.nodes * blocks.width;
        blocks.factors = static_cast<double*>(memory.allocate(rows * blocks.width * sizeof(double)));
        blocks.pivots = static_cast<unsigned char*>(memory.allocate(rows * sizeof(unsigned char)));
    }, device);
}
// Освобождает память диагональных блоков GPU.
const char* aero_device_jacobi_release(int device, const implicit::JacobiBlocks& blocks) {
    return on_device(nullptr, [&](const Execution&) {
        Execution::memory_space memory;
        const auto rows = blocks.nodes * blocks.width;
        if (blocks.factors)
            memory.deallocate(blocks.factors, rows * blocks.width * sizeof(double));
        if (blocks.pivots)
            memory.deallocate(blocks.pivots, rows * sizeof(unsigned char));
    }, device);
}
// Разлагает диагональные блоки параллельно на GPU.
const char* aero_device_jacobi_factor(int device, const implicit::JacobiBlocks& input, const double* diagonal,
                                       const MeshIndex* row_starts, MeshIndex* first_bad) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::factor(exec,input,diagonal,row_starts,first_bad); },device);
}
// Решает независимые диагональные системы на GPU.
const char* aero_device_jacobi_apply(int device, const implicit::JacobiBlocks& input, const double* residual,
                                     double* correction) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::solve(exec,input,residual,correction); },device);
}
// Упаковывает коэффициенты матрицы в порядок проходов CSGS.
const char* aero_device_pack_csgs(int device, const implicit::CsgsPacking& packing, const double* matrix) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::pack(exec,packing,matrix); },device);
}
// Вычисляет матричный образ для прохода CSGS на GPU.
const char* aero_device_csgs_image(int device,const implicit::CsgsSweep& input,MeshIndex count,double* image) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::image(exec,input,count,image); },device);
}
// Обновляет независимые строки одного цвета CSGS на GPU.
const char* aero_device_csgs_color(int device, const implicit::CsgsSweep& sweep,
                                   MeshIndex first, MeshIndex count) {
    const auto operation = sweep;
    return on_device(nullptr, [&](const Execution& exec) {
        for_indices(exec, "Aero: CSGS color", count,
                    KOKKOS_LAMBDA(MeshIndex i) { operation(first+i); });
    }, device);
}
// Вычисляет производные потоков площадок на GPU.
const char* aero_device_spatial_faces(int device, const implicit::SpatialBlocks& matrix, const double* u,
                                      const double* initial, MeshIndex* bad) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::differentiate(exec,matrix,u,initial,bad); },device);
}
// Собирает строки пространственного якобиана из производных площадок.
const char* aero_device_spatial_rows(int device, const implicit::SpatialBlocks& matrix,
                                     const double* volumes, double dt, MeshIndex* bad) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::assemble(exec,matrix,volumes,dt,bad); },device);
}
// Обновляет временные диагональные коэффициенты системы на GPU.
const char* aero_device_time_diagonal(int device, const implicit::SpatialBlocks& matrix,
                                      const double* volumes, double dt, MeshIndex* bad) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::time_diagonal(exec,matrix,volumes,dt,bad); },device);
}
// Умножает распределённую пространственную матрицу на вектор на GPU.
const char* aero_device_spatial_apply(int device, const implicit::SpatialBlocks& matrix,
                                      const double* x, double* y) {
    return on_device(nullptr,[&](const Execution& exec) { implicit::matrix_rows::multiply(exec,matrix,x,y); },device);
}
// Выполняет ограничение или продление многосеточного вектора на GPU.
const char* aero_device_multigrid_transfer(int device, MeshIndex count, const multigrid::Transfer& transfer) {
    return run_rows(device, "Aero: steady multigrid transfer", count, transfer);
}
// Обновляет рабочие векторы грубосеточной коррекции на GPU.
const char* aero_device_multigrid_update(int device, MeshIndex count, const multigrid::VectorUpdate& update) {
    return run_rows(device, "Aero: steady multigrid coarse vectors", count, update);
}
// Вычисляет невязку неявного шага и её норму на GPU.
const char* aero_device_newton_residual(int device, MeshIndex rows, const implicit::NewtonUpdate& update, double* norm) {
    return on_device(nullptr,[&](const Execution& exec) {
        *norm = implicit::form_residual_and_norm(exec,rows,update);
    },device);
}
// Применяет выбранное обновление полей Ньютона на GPU.
const char* aero_device_newton_update(int device, MeshIndex nodes, const implicit::NewtonUpdate& update) {
    return run_rows(device, "Aero: BDF Newton", nodes, update);
}
// Строит временное приближение по принятым слоям собственных узлов.
const char* aero_device_time_prediction(int device, MeshIndex rows, const implicit::TimePrediction& prediction) {
    return run_rows(device, "Aero: time prediction", rows, prediction);
}
// Каждая полоса записывает сводку в свою часть свободной правой части газа.
const char* aero_device_steady_report(const SteadyReport& report) {
    return run_rows(-1, "Aero: steady report", report.strips, report);
}
// Обновляет рабочие векторы BiCGSTAB на GPU.
const char* aero_device_krylov_update(int device, MeshIndex count, const implicit::KrylovUpdate& update) {
    return run_rows(device, "Aero: BiCGSTAB update", count, update);
}
// Вычисляет скалярные произведения для стабилизации BiCGSTAB на GPU.
const char* aero_device_krylov_project(int device,MeshIndex count,const double* t,const double* r,double* pair) {
    return on_device(nullptr,[&](const Execution& exec){ implicit::krylov_project(exec,count,t,r,pair); },device);
}
// Совмещает обновление вектора Крылова с вычислением нормы на GPU.
const char* aero_device_krylov_update_norm(int device,MeshIndex count,const implicit::KrylovUpdate& step,double* norm) {
    return on_device(nullptr,[&](const Execution& exec){ *norm=implicit::krylov_update_norm(exec,count,step); },device);
}
// Вычисляет скалярное произведение или максимальную норму вектора на GPU.
const char* aero_device_krylov_reduce(int device, MeshIndex count, const double* x, const double* y, double* scalar) {
    return on_device(nullptr, [&](const Execution& exec) {
        *scalar = implicit::krylov_reduce(exec, count, x, y);
    }, device);
}
}
}
