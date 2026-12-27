#pragma once
#include "transport.h"
#include "convection.h"
#include "../implicit/bdf1_step.h"
#include "../parallel/processes.h"

namespace aero {
namespace turbulence {
class ScalarSolver;
// Возвращает число собственных рабочих полей SA. Из шести векторов BiCGSTAB
// width уже помещаются в газовой правой части. При cache_steps храним шаги
// для обновления диагонали. Полный вектор обмена MPI считается отдельно.
inline unsigned scalar_work_fields(unsigned width,bool cache_steps) {
    return 8-width+unsigned(cache_steps);
}
// Копирует n значений между рабочим полем CPU/GPU и памятью хоста. restore задаёт загрузку.
void transfer(double* host,double* field,size_t n,bool restore,bool gpu);
// Сохраняет или восстанавливает n узлов SA и предыдущий слой при ненулевом шаге BDF2.
void checkpoint(const View& sa,size_t n,std::vector<double>& current,std::vector<double>& previous,
                bool restore,double dt,bool gpu);
// Возвращает пары nu_tilde, nu_t для n узлов принятого слоя начиная с first.
std::vector<double> output(const viscosity::Operator& aes,const double* state,unsigned dim,
                           size_t first,size_t n,bool gpu);
// Связывает шаг с рабочими полями общего AES и коэффициентами физического слоя.
void bind_step(Step& s,const viscosity::Operator& aes,bool implicit,bool second,double dt,double previous);
// Исполняет одну операцию op над собственными узлами шага s на выбранном устройстве.
void apply(const Step& s,Operation op,bool gpu);
// Возвращает общую для процессов норму. При refresh обновляет дефект при неизменном газе.
double maximum(const Processes& world,const Step& s,Norm which,bool refresh,bool gpu);
// Считает поправки высокого порядка для count выбранных рёбер.
void reconstruct(const SaEdgeConvection& edge,MeshIndex count,bool gpu);
// Единый скалярный Ньютон. allocate выделяет поля первой пробы, refresh
// обновляет ореол и возвращает норму. Газовый граф нужен при первой сборке.
implicit::TransportResult solve(const Processes& world,const Step& s,GasFaces faces,
    const implicit::NewtonSettings& settings,double target,bool steady,bool local,bool history,
    std::shared_ptr<ScalarSolver>& linear,const std::function<void()>& allocate,
    const std::function<double()>& refresh,bool gpu);
// Открывает слой, сохраняя начальное поле и вычисляя абсолютный допуск SA.
double begin_layer(const Processes& world,const Step& s,double relative,bool gpu);
// Выражает невязку скаляра в шкале общего теста сходимости BDF.
implicit::TransportResult scaled(implicit::TransportResult result,double target,double relative);
}
}
