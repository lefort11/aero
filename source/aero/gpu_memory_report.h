#pragma once
#include "mpi_balance.h"
#include <iomanip>
#include <sstream>

namespace aero {
// Представляет число байтов в десятичных гигабайтах, не меняя точность
// основного потока вывода и следующих численных отчётов.
inline std::string gpu_gb(MeshIndex bytes) {
    std::ostringstream value;
    value<<std::fixed<<std::setprecision(6)<<static_cast<double>(bytes)/1.e9<<" GB";
    return value.str();
}

// Возвращает расшифровку отдельного вклада PG. Внешняя сумма включает
// четыре части из скобок ровно один раз, независимо от числа блоков.
inline std::string pg_gpu_breakdown(const PgGpuMemory& plan) {
    return "PG "+gpu_gb(plan.total())+" (sparse operator "+gpu_gb(plan.sparse)+
           ", interpolation and gather "+gpu_gb(plan.interpolation)+
           ", modal workspace "+gpu_gb(plan.modal)+", auxiliary "+gpu_gb(plan.auxiliary)+")";
}

// Формирует единую строку плана одной карты. В явной PG массивы базового
// оператора остаются на CPU. Вклады реконструкции и кэша входят в layout_bytes.
inline std::string gpu_plan_report(const GpuMemoryFit& fit) {
    std::string line="GPU memory plan: ";
    if (fit.layout_bytes || !fit.pg.total())
        line+="resident arrays "+gpu_gb(fit.layout_bytes)+" (reconstruction "+gpu_gb(fit.reconstruction_bytes)+
              ", caches "+gpu_gb(fit.cache_bytes)+"), implicit workspace "+gpu_gb(fit.implicit_bytes)+
              ", multigrid "+gpu_gb(fit.coarse_bytes)+", ";
    if (fit.pg.total()) line+=pg_gpu_breakdown(fit.pg)+", ";
    return line+"total "+gpu_gb(fit.required)+", budget "+gpu_gb(fit.budget)+
           ", available before reserve "+gpu_gb(fit.free_bytes);
}
}
