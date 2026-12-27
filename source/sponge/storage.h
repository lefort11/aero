#pragma once
#include "step.h"
#include "settings.h"
#include "../parallel/parallel_for.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_check.h"
#endif
#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace aero {
struct RunSettings;
class Processes;
namespace sponge {
#ifdef AERO_HAS_ROTATION
// Проверяет, может ли меняться профиль settings при повороте сетки
// вокруг оси (center,axis) с угловой скоростью omega.
inline bool moving_profile(const Settings& settings,Coordinate center,Coordinate axis,double omega) {
    if (omega) for (const auto& layer:settings.profiles)
        if (!layer.invariant(center,axis)) return true;
    return false;
}
#endif

// Суммирует по world число выбранных строк local, печатает настройки
// run на первом ранге и возвращает общий признак работы после шага.
bool report(const Processes& world,const RunSettings& run,MeshIndex local);

// Данные одного процесса. На GPU векторы хоста нужны только до первой загрузки.
struct Storage {
#ifdef AERO_HAS_ROTATION
    // Отрезок компактного массива с единым законом движения. Одна
    // запись на блок, независимо от числа стадий и рангов MPI.
    struct Range {
        MeshIndex first;         // Смещение в slots и упакованном эталоне.
        MeshIndex offset;        // Смещение в points или в rates.
        rotation::Spin spin;     // Кинематика в базисе газа.
        Coordinate center,axis;  // Прямая вращения в осях исходной сетки.
        bool dynamic;            // Нужны координаты конца шага вместо постоянного φ.
    };
    std::vector<Range> ranges; // Участки физического шага в порядке выбора блоков.
    std::vector<Coordinate> points; // Только радиус-векторы узлов переменного слоя.
    const std::vector<Profile>* profiles=nullptr; // Время жизни совпадает с RunSettings.
    const Coordinate* active_points=nullptr; // Координаты в памяти исполнителя.
    const Profile* active_profiles=nullptr; // Профили там же, общие для всех блоков.

    // Открывает очередную группу узлов. spin задан в базисе решателя,
    // center и axis в лабораторных осях. У соосных слоёв храним готовые φ.
    void begin(const Settings& settings,rotation::Spin spin,Coordinate center,Coordinate axis) {
        const bool dynamic=moving_profile(settings,center,axis,spin.omega);
        profiles=&settings.profiles;
        ranges.push_back({slots.size(),dynamic?points.size():rates.size(),spin,center,axis,dynamic});
    }
#endif
    // Добавляет принадлежащую процессу строку node в точке x при t=0.
    // Движущиеся узлы могут войти в слой позже, даже если исходный φ равен нулю.
    void append(const Settings& settings,MeshIndex node,Coordinate x) {
        const double rate=settings.rate(x);
#ifdef AERO_HAS_ROTATION
        if (!ranges.empty() && ranges.back().dynamic) {
            points.push_back(x-ranges.back().center);
            slots.push_back(node);
            return;
        }
#endif
        if (rate>0.) {
            slots.push_back(node);
            rates.push_back(rate);
        }
    }

    std::vector<MeshIndex> slots;  // Номера активных узлов для выборки эталона и отдельного прохода.
    std::vector<double> rates;     // Скорости релаксации в том же порядке.
    std::vector<Block> blocks;     // Для совмещённого шага заменяют массив slots после привязки эталона.
    MeshIndex origin=0;           // Номер первого узла непрерывного участка.
    bool contiguous=false;        // В порядке slots нет ни пропусков, ни перестановок.
    Stage stage{};                 // Готовые адреса выбранного исполнителя на время расчёта.
    std::vector<double> reference; // Выборка из .fields или временная упаковка исходного поля для карты.
    MeshIndex count = 0;           // Число активных узлов остаётся известно после освобождения векторов.
#ifdef AERO_WITH_KOKKOS_GPU
    const MeshIndex* device_slots = nullptr; // Список узлов нужен только для отдельного запуска.
    double* device_reference = nullptr;  // Опорные строки в порядке таблицы на карте.
#endif

    // Для каждой сетки загружает в общий пул исполнителя только нужный
    // индекс, скорости и width компонент эталона на строку. Работает
    // и при предварительном подсчёте байтов без выделения памяти.
#ifdef AERO_WITH_KOKKOS_GPU
    template<class Pool> void layout(Pool& pool,unsigned width) {
        if (!blocks.empty()) stage.blocks=pool.upload(blocks);
        else if (!contiguous) device_slots=pool.upload(slots);
        device_reference=pool.template allocate<double>(count*width);
        stage.field={pool.upload(rates),device_reference,true};
#ifdef AERO_HAS_ROTATION
        if (!points.empty()) {
            active_points=pool.upload(points);
            active_profiles=pool.upload(*profiles);
        }
#endif
    }
#endif
    // Читает строки одного блока, добавленные начиная с first, из файла path.
    // Сверяет отпечаток hash, размерность dim и размеры исходной сетки counts.
    // original возвращает глобальный номер по локальному слоту, run задаёт
    // физические параметры и имя поля. Дописывает результат в reference.
    template<class Number> void read(const RunSettings& run,const std::string& path,MeshIndex first,
                                    const std::string& hash,unsigned dim,
                                    const std::array<std::uint64_t,4>& counts,Number original) {
        if (first==slots.size()) return;
        std::vector<MeshIndex> ids;
        ids.reserve(slots.size()-first);
        for (auto k=first;k<slots.size();++k) ids.push_back(original(slots[k]));
        load(run,path,ids,hash,dim,counts);
    }

    // Добавляет строки ids исходной сетки к эталону. Описание файла и
    // расчёта передаётся из read, ошибки совместимости обрабатывает штатный ввод.
    void load(const RunSettings& run,const std::string& path,const std::vector<MeshIndex>& ids,
              const std::string& hash,unsigned dim,const std::array<std::uint64_t,4>& counts);

    // Передаёт эталон в порядке slots. Получатель send сразу обрабатывает
    // длину и смещение в числах double. Для непрерывного участка исходного
    // поля initial и готового файла не создаём промежуточную копию.
    template<class Send> void reference_chunks(const std::vector<double>& initial,unsigned width,
                                               const Send& send) const {
        if (!count) return;
        if (!reference.empty()) {
            send(0,reference.data(),reference.size());
            return;
        }
        if (contiguous) {
            send(0,initial.data()+width*origin,width*count);
            return;
        }
        // Буфер разрозненных узлов занимает не более 1 МиБ независимо
        // от размера сетки. Последняя порция может быть короче остальных.
        const auto capacity=std::min<MeshIndex>(count,(1024*1024/sizeof(double))/width);
        std::vector<double> buffer(width*capacity);
        for (MeshIndex first=0;first<count;) {
            const auto length=std::min(count-first,capacity);
            parallel_for(length,[&](MeshIndex j) {
                std::copy_n(initial.data()+width*slots[first+j],width,buffer.data()+width*j);
            });
            send(first*width,buffer.data(),length*width);
            first+=length;
        }
    }

#ifdef AERO_WITH_KOKKOS_GPU
    // После layout копирует width компонент каждой строки эталона из файла
    // или из initial на карту и освобождает временные таблицы хоста.
    void bind_device(const std::vector<double>& initial,unsigned width) {
        reference_chunks(initial,width,[&](MeshIndex first,const double* data,MeshIndex length) {
            gpu::checked(gpu::copy(device_reference+first,data,length*sizeof(double),gpu::Copy::ToDevice),
                         "sponge reference");
        });
        std::vector<double>().swap(reference);
        std::vector<MeshIndex>().swap(slots);
        std::vector<Block>().swap(blocks);
        std::vector<double>().swap(rates);
#ifdef AERO_HAS_ROTATION
        std::vector<Coordinate>().swap(points);
#endif
    }
#endif

    // Привязывает на хосте исходное поле initial. После проверки профилей
    // список адресов сохраняется только у слоя с пропусками без масок.
    void bind_host(const std::vector<double>& initial) {
        // Для CPU начальное поле живёт до конца интегрирования. После упаковки
        // эталона совмещённому ядру уже не нужен список исходных номеров.
#ifdef AERO_HAS_ROTATION
        if (!points.empty()) {
            active_points=points.data();
            active_profiles=profiles->data();
        }
#endif
        stage.field={rates.data(),reference.empty() ? initial.data() : reference.data(),!reference.empty()};
        if (!blocks.empty()) stage.blocks=blocks.data();
        if (contiguous || stage.blocks) std::vector<MeshIndex>().swap(slots);
    }

    // Задаёт в job отображение строки диапазона с началом first в узел
    // сетки и строку эталона. Адрес скоростей выбирается отдельно для ALE.
    void select_rows(Update& job,MeshIndex first) const {
        const auto table=rows();
        job.slots=table.slots?table.slots+first:nullptr;
        job.origin=origin+first;
        job.field.reference=stage.field.reference+(stage.field.compact?first*job.width:0);
    }

    // Привязывает исходное поле initial или выбранные строки reference
    // ширины width, освобождает временные копии после загрузки на карту.
    void bind(const std::vector<double>& initial,unsigned width);

    // Обновляет поле и действующие кэши газа заданием job на том же
    // исполнителе, которому принадлежат указатели таблицы. Время time
    // отсчитывается от исходной фазы до конца принятого физического шага.
    void apply(Update job,double time) const;

    // Возвращает указатели на индекс и эталон в памяти текущего исполнителя.
    Rows rows() const {
#ifdef AERO_WITH_KOKKOS_GPU
        if (device_reference) return {stage,device_slots,count,origin};
#endif
        return {stage,contiguous?nullptr:slots.data(),count,origin};
    }

    // Для nodes узлов при allow_stage строим индекс прямого обращения
    // для steady или совмещения гашения с последней явной стадией.
    // Вне режима отката на последней явной стадии можно сразу записать
    // погашенное поле. У разреженного слоя оставляем прежний список, если
    // таблица прямого доступа заняла бы больше байтов, чем сами номера.
    void index_rows(MeshIndex nodes,bool allow_stage) {
        count=slots.size();
        // Начало и конец сами по себе не гарантируют порядок после MPI.
        origin=count?slots.front():0;
        contiguous=count && slots.back()>=origin && slots.back()-origin==count-1;
        for (MeshIndex i=1;contiguous && i<count;++i) contiguous=slots[i]==origin+i;
        const auto size=nodes/32+(nodes%32!=0);
        // Если разбиение переставило строки, сохраняем исходный порядок
        // выборки эталона и используем явные номера вместо подсчёта битов.
        if (!allow_stage || !count || count>UINT32_MAX ||
            size*sizeof(Block)>count*sizeof(MeshIndex) ||
            !std::is_sorted(slots.begin(),slots.end())) return;
        blocks.resize(size);
        for (MeshIndex i=0;i<count;++i) {
            const auto node=slots[i];
            auto& block=blocks[node/32];
            if (!block.mask) block.first=static_cast<std::uint32_t>(i);
            block.mask|=std::uint32_t(1)<<(node%32);
        }
    }
};
}
}
