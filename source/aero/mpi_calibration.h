#pragma once
#include "../residual/residual_detail.h"
#include "../parallel/device_api.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aero {
namespace device_work {
// Для эталона из внутренних рёбер запускает штатную строку без диспетчеризации
// остальных реконструкций. В bad попадает номер первого отказа, результат
// вызова — текст ошибки запуска или nullptr.
extern "C" AERO_DEVICE_ENTRY const char* aero_device_flux_probe(const residual_detail::FaceBatch& batch,
                                                               MeshIndex* bad);
}
// Одна эталонная нагрузка для всех рангов. Синтетический газ отделён от
// рабочего поля. Различия начальных условий и размерности блоков не влияют
// на измерение относительной скорости исполнителей.
struct FluxProbe {
    std::vector<residual_detail::Surface> faces; // Грани замкнутой цепочки.
    std::vector<double> state; // Пять консервативных величин на узел эталона.
    residual_detail::FaceBatch batch{}; // Задание штатному ядру потоков.

    // Готовит count одинаково пронумерованных граней с выбранным потоком options.
    FluxProbe(ResidualOptions options,std::size_t count):faces(count),state(5*count) {
        for (std::size_t i=0;i<count;++i) {
            faces[i]={i,(i+1)%count,0,{1,0,0},1,true,0,0};
            state[5*i]=1+.001*static_cast<double>(i%31);
            state[5*i+1]=.125;
            state[5*i+4]=2.5;
        }
        batch.geometry.dim=3;
        batch.geometry.options=options;
        batch.geometry.nodes=batch.geometry.edges=batch.geometry.faces=batch.count=count;
    }
    // Прогревает исполнитель и возвращает число граней в секунду по медиане
    // пяти серий. launch запускает ядро, finish дожидается результата серии.
    template<class Launch,class Finish>
    double speed(const Launch& launch,const Finish& finish) const {
        using Clock=std::chrono::steady_clock;
        constexpr unsigned repeats=8;
        launch();
        finish();
        std::array<double,5> seconds;
        for (auto& elapsed:seconds) {
            const auto start=Clock::now();
            for (unsigned i=0;i<repeats;++i) launch();
            finish();
            elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        }
        std::sort(seconds.begin(),seconds.end());
        const double rate=static_cast<double>(faces.size()*repeats)/seconds[seconds.size()/2];
        if (!(rate>0 && std::isfinite(rate))) throw std::runtime_error("MPI calibration: invalid elapsed time");
        return rate;
    }
};
}
