#ifndef AERO_PARTITION_TRANSFERS_H
#define AERO_PARTITION_TRANSFERS_H
#include "partition_execution.h"
#include "partition_report.h"
#include "../parallel/parallel_for.h"
#include "../parallel/processes.h"
#include "../parallel/mpi_records.h"
#include "../parallel/index_scratch.h"
#include "../parallel/wall_timer.h"
#ifdef AERO_WITH_KOKKOS_GPU
#include "../parallel/device_arrays.h"
#include "../parallel/pinned_buffer.h"
#endif

namespace aero {
// План однократного согласования номеров и многократного обмена полями.
// При смене графа создаётся новый план с другими imports и exports. Для нескольких
// полей одной топологии буферы и индексы выделяются по самой широкой записи.
class PartitionTransfers {
public:
    using Indices=std::vector<std::vector<MeshIndex>>; // Локальные позиции по рангам.
    Indices exports; // Узлы владельца в порядке запросов соседей.
    Indices imports; // Копии, принимающие ответы в том же порядке.

    // Создаёт пустой план для size рангов с ёмкостью stride чисел double на запись.
    PartitionTransfers(int size,unsigned stride)
        : exports(size),imports(size),buffers_(size),stride_(stride) {
        if (!stride) throw std::invalid_argument("Empty MPI record");
    }

    // Копирует нумерацию layout для поля с независимым временем жизни и шириной stride.
    PartitionTransfers(const PartitionTransfers& layout,unsigned stride)
        : PartitionTransfers(static_cast<int>(layout.exports.size()),stride) {
        exports=layout.exports;
        imports=layout.imports;
    }

    // Отправляет владельцам ключи импортируемых записей. key переводит локальный
    // номер в глобальный ключ, lookup на владельце выполняет обратное преобразование.
    // Сохраняет порядок запросов, в том числе при нескольких копиях одного узла.
    template<class Key,class Identify,class Lookup>
    void resolve(const Processes& world,Identify key,Lookup lookup) {
        resolve_packets<Key>(world,key,[&](const Processes::Messages& replies) {
            for (int p=0;p<world.size;++p) {
                exports[p].clear();
                mpi_records::each<Key,std::runtime_error>(replies[p],"Invalid MPI node request",
                    [&](const Key& id){exports[p].push_back(lookup(id));});
            }
        });
    }

    // Собирает те же запросы, но передаёт их владельцу единым пакетом для
    // индексации всех входящих адресов одним запуском на активном исполнителе.
    template<class Key,class Identify,class Resolve>
    void resolve_packets(const Processes& world,Identify key,Resolve resolve_all) {
        const auto replies=world.pack_exchange([&](Processes::Messages& requests) {
            for (int p=0;p<world.size;++p) {
                requests[p].reserve(imports[p].size()*sizeof(Key));
                for (auto i:imports[p]) mpi_records::pack<Key>(requests[p],key(i));
            }
        });
        world.local([&] {resolve_all(replies);});
    }

    // Выделяет общую область отправки и приёма для заполненных списков.
    // Ранг без соседей участвует в коллективных проверках даже с пустым планом.
    void allocate(bool cuda) {
        std::size_t total=0;
        // Проверяет размер среза и учитывает его в общей ёмкости.
        const auto reserve=[&](DoubleExchange::Buffer& b,std::size_t items) {
            if (items>(host_.max_size()-total)/stride_) throw std::length_error("MPI buffer too large");
            b.count=items*stride_;
            total+=b.count;
        };
        for (std::size_t p=0;p<exports.size();++p) {
            if (exports[p].empty() && imports[p].empty()) continue;
            peers_.push_back(static_cast<int>(p));
            reserve(buffers_.send[p],exports[p].size());
            reserve(buffers_.receive[p],imports[p].size());
            sends_=sends_ || !exports[p].empty();
            receives_=receives_ || !imports[p].empty();
        }
        if (!total) return;
        buffers_.reserve_fragments(total*sizeof(double));
        double* next=allocate_storage(total,cuda);
        for (int p:peers_) {
            buffers_.send[p].data=next;
            next+=buffers_.send[p].count;
            buffers_.receive[p].data=next;
            next+=buffers_.receive[p].count;
        }
    }

    // Возвращает число байтов передачи и приёма при полной ширине записи.
    ExchangeBytes bytes() const {
        ExchangeBytes result{};
        for (int p:peers_) {
            result.sent+=exports[p].size()*stride_*sizeof(double);
            result.received+=imports[p].size()*stride_*sizeof(double);
        }
        return result;
    }

#ifdef AERO_WITH_KOKKOS_GPU
    // Считает размер при пробе либо загружает индексы в хранилище storage.
    // Для обменов только скалярами на карте не нужен буфер ширины газового поля.
    template<class Storage> void layout_gpu(Storage& storage,unsigned width=0) {
        if (peers_.empty()) return;
        device_width_=width?width:stride_;
        if (device_width_>stride_) throw std::length_error("MPI device record exceeds host buffer");
        std::size_t count=0;
        for (int p:peers_) count+=exports[p].size()+imports[p].size();
        indices_=storage.template allocate<MeshIndex>(count);
        auto* next=indices_;
        std::size_t longest=0;
        // Копируем непосредственно из списков плана без второй копии на хосте.
        const auto append=[&](const std::vector<MeshIndex>& list) {
            if (list.empty()) return;
            if (next) {
                gpu::checked(gpu::copy(next,list.data(),list.size()*sizeof(MeshIndex),gpu::Copy::ToDevice));
                next+=list.size();
            }
            longest=std::max(longest,list.size());
        };
        for (int p:peers_) {append(exports[p]);append(imports[p]);}
        capacity_=longest*device_width_;
        staging_=storage.template allocate<double>(capacity_);
    }

    // Динамический граф живёт отдельно от статической раскладки подобласти.
    // Нулевая width означает, что на GPU нужна полная ширина записи.
    void prepare_gpu(unsigned width=0) {
        if (peers_.empty()) return;
        device_.reset(new gpu::DeviceArrays);
        gpu::checked(gpu::current(&device_->device));
        layout_gpu(*device_,width);
    }
#endif

    // Обменивает выбранные узлы либо потоки field. На GPU между картой и MPI
    // пересылаются только записи ореола. seconds при наличии получает время обмена.
    void transfer(const Processes& world,partition_detail::RecordField field,
                  bool device=false,double* seconds=nullptr) {
        exchange(world,field,device,seconds,nullptr,nullptr,0,[]{},false,{});
    }

    // Стадии перед упаковкой и после распаковки. Согласование отказа на
    // всех исполнителях происходит один раз после закрытия запросов.
    struct ExchangeStage {
        ExchangeWork prepare; // Заполняет экспорт до упаковки.
        ExchangeWork validate; // Проверяет ошибки ядер после завершения MPI.
        double elapsed=0.; // Время этих операций в секундах при включённом отчёте.
        // Запоминает ссылки на действия вызывающей стороны до конца обмена.
        template<class Begin,class End> ExchangeStage(const Begin& begin,const End& end)
            : prepare(begin),validate(end) {}
        // Выполняет выбранную операцию и передаёт ошибку внешней проверке рангов.
        void run(ExchangeWork& operation,bool timed) {
            WallTimer measure(timed?&elapsed:nullptr);
            operation.run();
            operation.check();
        }
    };

    // Передаёт поле и ровно один раз вызывает независимую работу. Она
    // не должна использовать ореол, изменять экспорт или обращаться к MPI.
    // При совпадении входных и выходных позиций вызывающий помечает alias.
    // stage задаёт дополнительные действия до и после обмена.
    template<class Work>
    void overlap(const Processes& world,partition_detail::RecordField field,bool device,
                 const Work& work,double* seconds=nullptr,bool alias=false,IndexScratch extra={},
                 ExchangeStage* stage=nullptr) {
        // В счётчик MPI входит только неперекрытая часть. Время самой
        // работы учитывает вызывающий код, часы без запроса не читаются.
        double elapsed=0.;
        const auto compute=[&] {
            WallTimer measure(seconds?&elapsed:nullptr);
            work();
        };
        const auto run=[&]{exchange(world,field,device,seconds,nullptr,nullptr,0,compute,alias,extra,stage);};
        // На GPU проверка рангов уже совмещена с распаковкой.
        if (device) run();
        else world.local(run);
        if (seconds) *seconds-=elapsed+(stage?stage->elapsed:0.);
    }

private:
    // Завершает обязательства перед соседями при локальной ошибке.
    // Данные оставшихся сообщений от first будут отброшены всеми рангами.
    void drain(const Processes& world,std::size_t first) {
        for (int p:peers_) if (buffers_.send[p].count)
            std::fill_n(buffers_.send[p].data,buffers_.send[p].count,0.);
        ExchangeWork none;
        buffers_.during(peers_,buffers_.window(peers_,world.rank,first),none);
    }

    // Обновляет длины сообщений до постановки приёмов. Начала выделенных
    // срезов не меняются при чередовании газа, SA и обратных вкладов.
    void resize_records(unsigned width) {
        if (width>stride_ || !width) throw std::length_error("Invalid MPI field width");
        for (int p:peers_) {
            buffers_.send[p].count=exports[p].size()*width;
            buffers_.receive[p].count=imports[p].size()*width;
        }
    }

    // Копирует только заданные планом позиции. Индексы остаются в порядке
    // запроса, в том числе когда одна запись нужна нескольким получателям.
    void host_records(partition_detail::RecordField field,bool pack) {
        if (peers_.empty()) return;
        MpiProfile::Scope timer(pack?MpiProfile::Pack:MpiProfile::Unpack);
        host_parallel::ensure_runtime();
        for (int p:peers_) {
            const auto& records=(pack?buffers_.send:buffers_.receive)[p];
            const auto& ids=(pack?exports:imports)[p];
            partition_detail::transfer_records(host_parallel::Execution(),field,ids.data(),ids.size(),
                                              pack?nullptr:records.data,pack?records.data:nullptr);
        }
    }

#ifdef AERO_WITH_KOKKOS_GPU
    // Одинаковая адресация записей в прямом и закреплённом обмене.
    // Смещение среза хоста в записях равно смещению в таблице индексов GPU.
    void device_records(const DoubleExchange::Window& batch,partition_detail::RecordField field,bool pack) {
        // Только подробный режим отделяет предшествующие вычисления от
        // упаковки. Вложенное копирование вынесено из её времени автоматически.
        if (MpiProfile::current()) gpu::checked(gpu::wait(nullptr));
        MpiProfile::Scope timer(pack?MpiProfile::Pack:MpiProfile::Unpack);
        auto* next=batch.storage;
        for (auto i=batch.first;i<batch.last;++i) {
            const auto p=peers_[i/2];
            const auto send=batch.sending(i,p);
            auto buffer=(send?buffers_.send:buffers_.receive)[p];
            if (!buffer.count) continue;
            const auto* ids=indices_+(buffer.data-pinned_.host())/stride_;
            if (next) {
                buffer.data=next;
                next+=buffer.count;
            }
            if (pack==send) exchange_device(ids,buffer,field,pack,batch.storage!=nullptr);
        }
        if (MpiProfile::current()) gpu::checked(gpu::wait(nullptr));
    }

    // Выполняет все порции в одном порядке пар. При отказе подготовки
    // исполняем ожидаемые соседями пересылки из резервных срезов CPU.
    // Общее согласование ошибки поэтому можно отложить до конца обмена.
    template<class Work> void device_exchange(const Processes& world,partition_detail::RecordField field,
            const double* compact,const MeshIndex* owned,MeshIndex count,const Work& work,
            bool alias,bool timed,IndexScratch extra,ExchangeStage* stage) {
        DoubleExchange::Window batch;
        auto* storage=staging_;
        auto capacity=capacity_;
        const auto prepare=[&] {
            if (stage) stage->run(stage->prepare,timed);
            if (count) partition_detail::transfer(field,owned,count,compact,nullptr);
            if (peers_.empty()) return;
            if (!indices_ || field.stride()>device_width_) throw std::logic_error("Invalid GPU transfer plan");
            // При самопересылке и пересечении буферов сначала нужно сохранить
            // весь экспорт. Переходим на хост только если единой порции мало.
            // При наличии свободного хвоста массива потоков он расширяет
            // порцию без отдельного выделения памяти под сообщения соседей.
            const auto free=extra.size*sizeof(MeshIndex)/sizeof(double);
            if (extra.data && free>capacity) {
                storage=reinterpret_cast<double*>(extra.data);
                capacity=free;
            }
            auto* direct=world.direct_gpu()?storage:nullptr;
            batch=buffers_.window(peers_,world.rank,0,direct,capacity);
            if (direct && batch.last<2*peers_.size() &&
                (alias || std::binary_search(peers_.begin(),peers_.end(),world.rank)))
                batch=buffers_.window(peers_,world.rank,0);
            device_records(batch,field,true);
            if (sends_ || batch.storage) gpu::checked(gpu::wait(nullptr));
        };
        if (world.size==1) {prepare();work();return;}
        world.local([&]{
            ExchangeWork active(work);
            std::size_t next=0;
            try {
                prepare();
                for (;;) {
                    buffers_.during(peers_,batch,active);
                    next=batch.last;
                    device_records(batch,field,false);
                    if (next==2*peers_.size()) break;
                    batch=buffers_.window(peers_,world.rank,next,storage,capacity);
                    device_records(batch,field,true);
                    gpu::checked(gpu::wait(nullptr));
                }
            } catch (...) {
                // Даже при отказе посередине упаковки очередь могла начать
                // запись в закреплённый буфер. До drain дожидаемся её, не
                // подменяя исходное исключение повторной ошибкой устройства.
                gpu::wait(nullptr);
                pending_=false;
                if (next!=2*peers_.size()) drain(world,next);
                throw;
            }
            pending_=!batch.storage && receives_ && !timed && sends_;
            if (receives_ && !pending_ && (!batch.storage || timed)) gpu::checked(gpu::wait(nullptr));
            active.check();
            if (stage) stage->run(stage->validate,timed);
        });
    }
#endif

    // При расширении вектора Крылова compact содержит count собственных строк.
    // Их перенос по owned и упаковка на GPU входят в одну проверку рангов.
    template<class Work> void exchange(const Processes& world,partition_detail::RecordField field,bool device,
                  double* seconds,const double* compact,const MeshIndex* owned,MeshIndex count,
                  const Work& work,bool alias,IndexScratch extra,ExchangeStage* stage=nullptr) {
        WallTimer timer(seconds);
        resize_records(field.stride());
#ifdef AERO_WITH_KOKKOS_GPU
        if (device) {
            device_exchange(world,field,compact,owned,count,work,alias,seconds!=nullptr,extra,stage);
            return;
        }
#else
        (void)device;(void)alias;(void)extra;
#endif
        if (count) {
            parallel_for(count,[&](MeshIndex k) {
                field.copy_record(owned?owned[k]:k,k,compact,nullptr);
            },8192);
        }
        if (world.size==1) {work();return;}
        wait_for_host();
        // Не ждём, пока все ранги подготовят экспорт. Если локальный
        // расчёт прерван, соседи всё равно получат ответы до общей проверки.
        try {
            if (stage) stage->run(stage->prepare,seconds!=nullptr);
            host_records(field,true);
        } catch (...) {
            drain(world,0);
            throw;
        }
        ExchangeWork active(work);
        buffers_.during(peers_,buffers_.window(peers_,world.rank,0),active);
        host_records(field,false);
        active.check();
        if (stage) stage->run(stage->validate,seconds!=nullptr);
    }

public:
    // Раскладывает компактный вектор решателя по собственным строкам, затем
    // обновляет ореол в том же поле. Индексы и оба вектора на одном исполнителе.
    const double* extend(const Processes& world,double* field,const double* compact,
                         const MeshIndex* owned,MeshIndex count,bool device) {
        const partition_detail::RecordField values{stride_,field,nullptr};
        exchange(world,values,device,nullptr,compact,owned,count,[]{},false,{});
        return field;
    }

    // Обновляет копии поля CPU с width компонентами на узел.
    void update(const Processes& world,std::vector<double>& field,unsigned width=1) {
        if (world.size>1) transfer(world,{width,field.data(),nullptr});
    }

    // Обновляет служебные записи CPU, включая индексы и однобайтовые флаги.
    template<class T> void update(const Processes& world,std::vector<T>& field) {
        if (world.size>1) records(field,false,[](T& target,const T& value){target=value;});
    }

    // Собирает частичные суммы в порядке рангов. Метод add записи определяет
    // операцию накопления в размерности dim. У нескольких рангов может быть один адресат.
    template<class T> void collect(const Processes& world,std::vector<T>& field,unsigned dim) {
        if (world.size>1) records(field,true,[&](T& target,const T& value){target.add(value,1.,dim);});
    }

private:
    // Обратный и прямой обмен записями хоста идут по одному согласованному
    // плану. Структуры сохраняют целочисленные поля и не приводятся к double.
    template<class T,class Apply> void records(std::vector<T>& field,bool reverse,Apply apply) {
        static_assert(std::is_trivially_copyable<T>::value,"MPI record must be POD");
        if (sizeof(T)>stride_*sizeof(double)) throw std::length_error("MPI record exceeds buffer");
        wait_for_host();
        {
            MpiProfile::Scope pack(MpiProfile::Pack);
            for (int p:peers_) {
                buffers_.send[p].count=exports[p].size()*sizeof(T);
                buffers_.receive[p].count=imports[p].size()*sizeof(T);
                auto* next=reinterpret_cast<unsigned char*>((reverse?buffers_.receive:buffers_.send)[p].data);
                for (auto i:(reverse?imports:exports)[p]) {
                    std::memcpy(next,&field[i],sizeof(T));
                    next+=sizeof(T);
                }
            }
        }
        buffers_.transfer_bytes(peers_,reverse);
        MpiProfile::Scope unpack(MpiProfile::Unpack);
        for (int p:peers_) {
            const auto* next=reinterpret_cast<const unsigned char*>((reverse?buffers_.send:buffers_.receive)[p].data);
            for (auto i:(reverse?exports:imports)[p]) {
                T value;
                std::memcpy(&value,next,sizeof(T));
                apply(field[i],value);
                next+=sizeof(T);
            }
        }
    }

    // MPI получает память хоста. При cuda запрашиваем её отображение на карту.
    double* allocate_storage(std::size_t total,bool cuda) {
#ifdef AERO_WITH_KOKKOS_GPU
        if (cuda) {
            gpu::checked(pinned_.allocate(total),"MPI pinned buffer: ");
            return pinned_.host();
        }
#else
        (void)cuda;
#endif
        host_.resize(total);
        return host_.data();
    }

    // Перед записью на CPU завершаем предыдущее асинхронное чтение закреплённого буфера картой.
    void wait_for_host() {
#ifdef AERO_WITH_KOKKOS_GPU
        if (pending_) {
            gpu::checked(gpu::wait(nullptr));
            pending_=false;
        }
#endif
    }

#ifdef AERO_WITH_KOKKOS_GPU
    // Переносит записи выбранного соседа по ids. Короткие сообщения читает
    // напрямую из закреплённой памяти. Все операции идут в основном потоке GPU.
    void exchange_device(const MeshIndex* ids,DoubleExchange::Buffer buffer,
                         partition_detail::RecordField field,bool pack,bool direct) {
        const auto count=buffer.count/field.stride();
        const auto bytes=buffer.count*sizeof(double);
        if (direct) {
            partition_detail::transfer(field,ids,count,pack?nullptr:buffer.data,pack?buffer.data:nullptr);
        } else if (pinned_.device() && bytes<=128) {
            auto* mapped=pinned_.device()+(buffer.data-pinned_.host());
            partition_detail::transfer(field,ids,count,pack?nullptr:mapped,pack?mapped:nullptr);
        } else if (pack) {
            partition_detail::transfer(field,ids,count,nullptr,staging_);
            gpu::checked(gpu::copy_async(buffer.data,staging_,bytes,gpu::Copy::ToHost,nullptr));
        } else {
            gpu::checked(gpu::copy_async(staging_,buffer.data,bytes,gpu::Copy::ToDevice,nullptr));
            partition_detail::transfer(field,ids,count,staging_,nullptr);
        }
    }
    PinnedBuffer<double> pinned_; // Закреплённая память хоста для MPI.
    std::unique_ptr<gpu::DeviceArrays> device_; // Память активного плана на выбранной карте.
    MeshIndex* indices_=nullptr; // Номера экспорта и импорта подряд по соседям.
    double* staging_=nullptr; // Повторно используемый буфер одного соседа.
    std::size_t capacity_=0; // Ёмкость рабочего участка в double для обоих вариантов обмена.
    unsigned device_width_=0; // Наибольшее число компонент записи, обмениваемой на GPU.
    bool pending_=false; // Карта может ещё читать предыдущий пакет приёма.
#endif
    std::vector<double> host_; // Обычная память при работе на CPU.
    DoubleExchange buffers_; // Срезы буферов передачи и приёма.
    std::vector<int> peers_; // Непустые соседи в порядке рангов.
    bool sends_=false; // Есть исходящие записи.
    bool receives_=false; // Есть входящие записи.
    unsigned stride_; // Ёмкость одной записи в числах double.
};
}
#endif
