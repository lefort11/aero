#pragma once
#include "../io/history/table.h"
#include "../io/history/sampling.h"
#include "../io/history/forces.h"
#ifdef AERO_HAS_ROTATION
#include "../rotation/settings.h"
#endif

namespace aero {
struct RunSettings;
class Processes;
namespace history {
#ifdef AERO_HAS_ROTATION
// Непересекающаяся выборка площадок одного блока для одной или нескольких таблиц.
struct WallSource {
    unsigned block=0; // Номер сетки в общем порядке rotation.txt.
    history::Wall wall; // Индексы и состав интеграла на CPU или GPU.
    history::Load value{}; // Локальные сила и момент в осях блока до обмена MPI.
    std::uint64_t step=0; // Номер принятого слоя, для которого получен value.
    bool ready=false; // Отличает начальное поле от ещё не вычисленной нагрузки.

    // Объединяет требования к интегралу для очередной секции request.
    void include(const Wall& request) {
        wall.torque|=request.torque;
        wall.vector_moment|=request.vector_moment;
    }

    // Для слоя number ровно один раз вызывает integrate. Если одной таблице
    // нужен полный момент, а другой только осевой, получаем скаляр проекцией
    // на ось axis. Вектор остаётся доступен остальным потребителям.
    template<class Integrate>
    Load sample(std::uint64_t number,Coordinate axis,bool torque,const Integrate& integrate) {
        if (!ready || step!=number) {
            value=integrate(wall);
            step=number;
            ready=true;
        }
        auto load=value;
        if (wall.vector_moment && torque) load.torque=dot3(load.moment,axis);
        return load;
    }
};
#endif

// Одна секция history.txt. Для суммы по блокам motion задаёт опорные центр и ось.
struct Monitor {
    Table file; // Один поток CSV на ведущем процессе.
    Wall wall; // Индексы собственных площадок в операторе.
    Reference ref{}; // Давление, оси и площадь нормировки.
    std::vector<double> row; // Строка значений точечных датчиков.
#ifdef AERO_HAS_ROTATION
    std::shared_ptr<WallSource> shared; // Общая выборка одноблочного ALE при запросе средних.
    bool combined=false; // Нагрузки нескольких блоков уже собраны в неподвижных осях.
    bool power=false; // Запрошена работа привода за единицу времени.
    const rotation::InputBlock* motion=nullptr; // Владелец оси и закона движения, живёт до конца расчёта.
#endif
    // Настраивает столбцы зоны zone для блока block, проверяя размерность dimension.
    void prepare(const RunSettings& run,const OutputZone& zone,unsigned dimension,unsigned block);
    // Складывает локальные нагрузки load и выводит строку принятого слоя на ранге 0.
    // Для решения без стенок load нулевой, info содержит параметры принятого шага.
    // Для нескольких валов drive содержит сумму локальных мощностей до обмена MPI.
    // Для таблицы стыка joint содержит уже собранные показатели принятой попытки.
    void append(const Processes& world,const std::string& directory,const OutputZone& zone,
                std::uint64_t step,double time,const Step& info,Load load,bool steady,double drive=0.,
                const InterfaceValues* joint=nullptr);
};

// Заполняет wall индексами физических площадок surfaces после edges, выбранных по patches.
// При device=true создаёт одну постоянную копию индексов на активной карте.
void select_wall(Wall& wall,const std::vector<residual_detail::Surface>& surfaces,
                 MeshIndex edges,const std::vector<MeshIndex>& patches,bool device);

// Интегрирует силу и запрошенный момент по стенкам wall на исполнителе device.
// force содержит адреса принятого слоя и геометрии этого исполнителя. weights —
// нормальные скорости либо осевые веса в покое, moments — интегралы вектора плеча.
Load integrate_wall(const Wall& wall,Force force,bool device,const double* weights=nullptr,
                    double omega=0.,const Coordinate* moments=nullptr);
}
}
