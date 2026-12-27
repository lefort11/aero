#ifndef AERO_MPI_BALANCE_H
#define AERO_MPI_BALANCE_H
#include "../mesh/leaf_balance.h"
#include <algorithm>
#include <map>

namespace aero {
struct RunSettings;
// Выбирает устройство ранга и один раз заполняет автоматические веса MPI.
// Вызывается до чтения первого архива, общая для базы и нескольких блоков.
void prepare_partition_ranks(RunSettings& run,const Processes& world);
// Разреженная сумма работы до границы листа. Ключ — номер листа, значение
// включает все более ранние листья и сам ключ. На остальных рангах карта пуста.
using BoundaryWork=std::map<MeshIndex,MeshIndex>;
// Подсчитывает дополнительные вхождения до end без развёртывания плотной таблицы.
inline MeshIndex boundary_prefix(const BoundaryWork& work,MeshIndex end) {
    auto it=work.lower_bound(end);
    return it==work.begin()?0:(--it)->second;
}
// Прибавляет размер массива к оценке памяти с проверкой переполнения.
inline MeshIndex partition_bytes(MeshIndex base, MeshIndex count, MeshIndex bytes) {
    if (count && bytes > (mdec::absent - base) / count)
        throw MeshError("MPI partition: estimated mesh size overflow");
    return base + count * bytes;
}
// Дополнительные буферы разреженной PG в байтах. Базовый план не зависит
// от заголовков необязательного модуля и получает нули для остальных схем.
struct PgGpuMemory {
    MeshIndex sparse=0; // Строки CSR, потоки и их результаты на этом ранге.
    MeshIndex interpolation=0; // Интерполяция, сборка рёбер и ограничения на стенке.
    MeshIndex modal=0; // Газовые поля Ньютона и Крылова со всеми старшими модами.
    MeshIndex auxiliary=0; // Средние, локальные шаги, рабочие поля SA и проба multigrid.
    // Суммирует независимые части с проверкой переполнения.
    MeshIndex total() const {
        return partition_bytes(partition_bytes(sparse,1,interpolation),1,partition_bytes(modal,1,auxiliary));
    }
};
// Бюджет карты, диапазон листьев и результат пробного выделения памяти для него.
struct GpuMemoryFit {
    // Свободная память, доступный бюджет, границы диапазона и потребность в байтах.
    MeshIndex free_bytes = 0, budget = 0, first = 0, end = 0, required = 0;
    // Точная раскладка массивов раздела, включая выравнивание. Оценка памяти СЛАУ входит только в required.
    MeshIndex array_count = 0, layout_bytes = 0;
    // Вклад реконструкции, кэша, неявного шага и грубой коррекции в бюджет.
    MeshIndex reconstruction_bytes = 0, cache_bytes = 0, implicit_bytes = 0, coarse_bytes = 0;
    // План размещения не укладывается в ограничения.
    bool failed = false;
    PgGpuMemory pg; // Буферы за пределами штатной раскладки и матрицы средних.
    // Возвращает полную оценку для выбранной раскладки в байтах.
    MeshIndex total_bytes() const {
        return partition_bytes(partition_bytes(layout_bytes,1,implicit_bytes),1,
                               partition_bytes(coarse_bytes,1,pg.total()));
    }
    // Возвращает потолок для всех буферов выбранной раскладки. Оставляем 5% под
    // среду исполнения. Для буферов, которые солвер ещё будет выделять по ходу
    // шага, добавляем треть их оценки, максимум 1/8 доступной памяти карты.
    // Это запас планировщика, отдельный от самих буферов СЛАУ и multigrid.
    static MeshIndex layout_budget(MeshIndex available, MeshIndex deferred) {
        return available - available/20 - std::min(available/8, deferred/3);
    }
};
// Локальное состояние карты участвует в коллективном подборе следующего разбиения.
struct GpuPlacement {
    // Оценка памяти для текущего процесса.
    GpuMemoryFit local;
    std::vector<GpuRankCapacity> cards; // История размещения по картам на процессе 0.
};
// Подбирает непрерывные диапазоны листьев с учётом скоростей процессов и доступной памяти.
// В многоблочном режиме path выбирает архив очередного блока без копирования настроек.
LeafLayout plan_partition(const RunSettings& run, const Processes& world, GpuPlacement* gpu = nullptr,
                          const std::string* path = nullptr,const BoundaryWork* boundary=nullptr);
}
#endif
