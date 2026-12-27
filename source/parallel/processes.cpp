#include "processes.h"
#include <cstdlib>
#if defined(AERO_MPI_QUERY_CUDA) && defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif
#include <limits>
#include <type_traits>

namespace aero {
// Не проверяем поддержку пробной отправкой адреса GPU. Реализация MPI без
// CUDA могла бы разыменовать его на CPU ещё до выдачи кода ошибки.
bool Processes::configure_gpu_exchange() const {
    direct_gpu_=false;
    if (size==1) return false;
    const auto* env=std::getenv("AERO_MPI_GPU");
    const std::string mode=env && *env?env:"auto";
    bool capable=false;
#ifdef AERO_MPI_QUERY_CUDA
    capable=MPIX_Query_cuda_support()!=0;
#endif
    local([&]{
        if (mode!="auto" && mode!="host" && mode!="direct")
            throw std::invalid_argument("AERO_MPI_GPU must be auto, host or direct");
    });
    const auto available=sum(capable && mode!="host"?1:0);
    const bool direct=available==static_cast<std::uint64_t>(size);
    if (!direct && sum(mode=="direct"?1:0))
        throw std::runtime_error("AERO_MPI_GPU=direct requires confirmed CUDA-aware MPI on every rank");
    direct_gpu_=direct;
    return direct_gpu_;
}

// Согласует одно наименьшее значение на всех процессах, например допустимый шаг CFL.
double Processes::minimum(double value) const {
    if (size == 1)
        return value;
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    }
#endif
    return value;
}
// Глобальная норма либо скалярное произведение распределённых векторов BiCGSTAB.
double Processes::reduce_double(double value, bool maximum) const {
    reduce_doubles(&value,1,maximum);
    return value;
}

// Объединяет сразу count показателей на месте. На одном процессе локальные
// значения уже окончательны для обоих вариантов операции maximum.
void Processes::reduce_doubles(double* values,int count,bool maximum) const {
#ifdef AERO_WITH_MPI
    if (size<=1) return;
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE,values,count,MPI_DOUBLE,maximum?MPI_MAX:MPI_SUM,MPI_COMM_WORLD);
    }
#else
    (void)values; (void)count; (void)maximum;
#endif
}
// Выбирает первый доступный глобальный идентификатор среди процессов.
std::uint64_t Processes::first_id(std::uint64_t value) const {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    }
#endif
    return value;
}
// Возвращает максимальное целое число элементов или пакетов без перевода в double.
std::uint64_t Processes::maximum_count(std::uint64_t count) const {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    }
#endif
    return count;
}
// Суммирует переданное значение по всем процессам.
std::uint64_t Processes::sum(std::uint64_t value) const {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    }
#endif
    return value;
}
// Передаёт данные корневого процесса всем участникам коммуникатора.
void Processes::broadcast(std::string& value, int root) const {
#ifdef AERO_WITH_MPI
    std::uint64_t length = value.size();
    broadcast(&length, 1, root);
    local([&] {
        if (length > INT_MAX)
            throw std::length_error("MPI string too long");
        value.resize(static_cast<std::size_t>(length));
    });
    if (!length) return;
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Bcast(&value[0], static_cast<int>(length), MPI_CHAR, root, MPI_COMM_WORLD);
    }
#else
    (void)value;
    (void)root;
#endif
}
namespace {
#ifdef AERO_WITH_MPI
// Выбирает представление элементов перед отправкой непрерывного массива double.
MPI_Datatype broadcast_type(const double*) { return MPI_DOUBLE; }
// Выбирает 64-битное беззнаковое представление индексов на всех рангах.
MPI_Datatype broadcast_type(const std::uint64_t*) { return MPI_UINT64_T; }
// Выбирает представление целых флагов MPI.
MPI_Datatype broadcast_type(const int*) { return MPI_INT; }
#endif
// Передаёт блок с прежним типом MPI. В последовательной сборке данные уже на месте.
template<class T>
void broadcast_values(T* values, int count, int root) {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Bcast(values, count, broadcast_type(values), root, MPI_COMM_WORLD);
    }
#else
    (void)values;
    (void)count;
    (void)root;
#endif
}
}

// Передаёт данные корневого процесса всем участникам коммуникатора.
void Processes::broadcast(double* values, int count, int root) const {
    broadcast_values(values, count, root);
}
// Передаёт данные корневого процесса всем участникам коммуникатора.
void Processes::broadcast(std::uint64_t* values, int count, int root) const {
    broadcast_values(values, count, root);
}
// Передаёт данные корневого процесса всем участникам коммуникатора.
void Processes::broadcast(int* values, int count, int root) const {
    broadcast_values(values, count, root);
}
// Собирает данные процессов на корневом ранге.
void Processes::gather(const std::uint64_t* values, int count, std::uint64_t* collected, int root) const {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Gather(values, count, MPI_UINT64_T, collected, count, MPI_UINT64_T, root, MPI_COMM_WORLD);
    }
#else
    (void)root;
    std::copy_n(values, count, collected);
#endif
}
// Собирает данные всех процессов на каждом ранге.
void Processes::allgather(const double* values, int count, double* collected) const {
#ifdef AERO_WITH_MPI
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allgather(values, count, MPI_DOUBLE, collected, count, MPI_DOUBLE, MPI_COMM_WORLD);
    }
#else
    std::copy_n(values, count, collected);
#endif
}
// Собирает короткие диагностические сообщения в порядке номеров процессов на процессе 0.
Processes::Messages Processes::gather_text(std::string message) const {
#ifdef AERO_WITH_MPI
    int width = 0;
    local([&] {
        if (message.size() >= INT_MAX)
            throw std::length_error("MPI report too large");
        width = static_cast<int>(message.size() + 1);
    });
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Allreduce(MPI_IN_PLACE, &width, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    }
    std::vector<char> data;
    Messages reports;
    local([&] {
        message.resize(width, '\0');
        if (!rank) {
            if (static_cast<std::size_t>(size) > data.max_size() / width)
                throw std::length_error("MPI reports too large");
            data.resize(static_cast<std::size_t>(size) * width);
        }
    });
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Gather(&message[0], width, MPI_CHAR, data.data(), width, MPI_CHAR, 0, MPI_COMM_WORLD);
    }
    local([&] {
        if (!rank)
            for (int p = 0; p < size; ++p)
                reports.emplace_back(data.data() + static_cast<std::size_t>(p) * width);
    });
    return reports;
#else
    return {message};
#endif
}
// Каждое целое сообщение занимает один запрос плюс не более bytes/INT_MAX
// дополнительных. В рабочем цикле после MPI_Isend выделений быть не должно.
void DoubleExchange::reserve_fragments(std::size_t bytes) {
#ifdef AERO_WITH_MPI
    const auto limit=2*send.size()+bytes/INT_MAX;
    if (limit>INT_MAX) throw std::length_error("Too many MPI requests");
    requests_.reserve(limit);
#else
    (void)bytes;
#endif
}
// Выделяет подряд идущие сообщения, помещающиеся в рабочую память карты.
DoubleExchange::Window DoubleExchange::window(const std::vector<int>& peers,int rank,
        std::size_t first,double* storage,std::size_t capacity) const {
    Window batch;
    batch.storage=storage;
    batch.rank=rank;
    batch.first=first;
    batch.last=2*peers.size();
    if (!storage) return batch;
    for (auto i=first;i<batch.last;++i) {
        const auto p=peers[i/2];
        const auto n=(batch.sending(i,p)?send:receive)[p].count;
        if (n>capacity) {
            if (i==first) throw std::length_error("MPI device window too small");
            batch.last=i;
            break;
        }
        capacity-=n;
    }
    return batch;
}

#ifdef AERO_WITH_MPI
namespace {
// Общая постановка запроса для полей постоянной ширины и пакетов переменной
// длины. Буферы должны жить до wait_requests. Число запросов ограничено
// двумя на ранг, память под них выделена до начала пересылки.
void submit_request(std::vector<MPI_Request>& requests,bool send,void* data,int n,
                    MPI_Datatype type,int peer,int tag) {
    MpiProfile::Scope timer(MpiProfile::Post);
    if (auto* profile=MpiProfile::current())
        profile->message(send,peer,static_cast<std::uint64_t>(n)*(type==MPI_DOUBLE?sizeof(double):1));
    MPI_Request request;
    if (send) MPI_Isend(data,n,type,peer,tag,MPI_COMM_WORLD,&request);
    else MPI_Irecv(data,n,type,peer,tag,MPI_COMM_WORLD,&request);
    requests.push_back(request);
}

// Освобождает все адреса порции для повторного использования.
void wait_requests(std::vector<MPI_Request>& requests) {
    if (requests.empty()) return;
    MpiProfile::Scope timer(MpiProfile::Wait);
    MPI_Waitall(static_cast<int>(requests.size()),requests.data(),MPI_STATUSES_IGNORE);
}
}
#endif

// Запросы первой части уже поставлены до начала независимого расчёта.
void DoubleExchange::during(const std::vector<int>& peers,const Window& batch,ExchangeWork& work) {
    communicate<double>(peers,batch,false,work);
}

// Обмен без дополнительной работы использует тот же порядок постановки и ожидания.
void DoubleExchange::transfer(const std::vector<int>& peers) {
    ExchangeWork none;
    during(peers,window(peers,0,0),none);
}

// Передаёт служебные записи и частичные суммы в исходном двоичном представлении.
void DoubleExchange::transfer_bytes(const std::vector<int>& peers,bool reverse) {
    ExchangeWork none;
    communicate<unsigned char>(peers,window(peers,0,0),reverse,none);
}

// Буферы разных направлений не пересекаются. Адреса хоста не меняются,
// поэтому следующий обмен тем же планом может снова потребовать CPU.
template<class T> void DoubleExchange::communicate(const std::vector<int>& peers,const Window& batch,
                                                   bool reverse,ExchangeWork& work) {
    const auto& from=reverse?receive:send;
    const auto& to=reverse?send:receive;
#ifdef AERO_WITH_MPI
    const auto type=std::is_same<T,double>::value?MPI_DOUBLE:MPI_BYTE;
    requests_.clear();
    auto* active=batch.storage;
    for (auto i=batch.first;i<batch.last;++i) {
        const int p=peers[i/2];
        const bool outgoing=batch.sending(i,p);
        const auto& b=(outgoing?from:to)[p];
        auto* data=reinterpret_cast<T*>(active?active:b.data);
        if (active) active+=b.count;
        // Сосед может вместить в порцию меньше сообщений. Нельзя ждать
        // ответа на следующее направление до постановки всех частей этого.
        for (std::size_t offset=0;offset<b.count;) {
            const int n=static_cast<int>(std::min<std::size_t>(INT_MAX,b.count-offset));
            submit_request(requests_,outgoing,data+offset,n,type,p,1);
            offset+=n;
        }
    }
    work.run();
    wait_requests(requests_);
#else
    (void)batch;
    work.run();
    for (int p:peers) {
        if (to[p].count!=from[p].count) throw std::logic_error("Mismatched local exchange buffers");
        std::copy_n(reinterpret_cast<T*>(from[p].data),from[p].count,reinterpret_cast<T*>(to[p].data));
    }
#endif
}

// Пересылает по одному сообщению каждому процессу. В ответе индекс означает номер отправителя.
Processes::Messages Processes::exchange_impl(const Messages& outgoing,ExchangeWork* work,ExchangeWork* prepare) const {
    const auto fill=[&]{if (prepare) {prepare->run();prepare->check();}};
    if (size == 1) {
        fill();
        if (work) {work->run();work->check();}
        return outgoing;
    }
#ifndef AERO_WITH_MPI
    return outgoing;
#else
    using Count = unsigned long long;
    const auto peers = static_cast<std::size_t>(size);
    std::vector<Count> sent, received;
    Messages incoming;
    std::vector<MPI_Request> requests;
    local([&] {
        fill();
        if (outgoing.size() != peers || peers > INT_MAX / 2)
            throw std::runtime_error("Invalid MPI peer count");
        sent.resize(peers);
        received.resize(peers);
        incoming.resize(peers);
        requests.reserve(2 * peers);
        for (std::size_t p = 0; p < peers; ++p)
            sent[p] = outgoing[p].size();
    });
    // Для сообщений переменной длины сначала сообщаем каждому процессу, сколько байтов он получит.
    {
        MpiProfile::Scope timing(MpiProfile::Collective);
        MPI_Alltoall(sent.data(), 1, MPI_UNSIGNED_LONG_LONG, received.data(), 1, MPI_UNSIGNED_LONG_LONG,
                     MPI_COMM_WORLD);
    }
    local([&] {
        for (std::size_t p = 0; p < peers; ++p) {
            if (received[p] > incoming[p].max_size())
                throw std::length_error("Incoming MPI message is too large");
            incoming[p].resize(static_cast<std::size_t>(received[p]));
        }
    });
    // После Alltoall число частей для каждой пары уже согласовано.
    // Ранг без данных не обязан ждать раунды обмена посторонних пар.
    const auto total=std::max(*std::max_element(sent.begin(),sent.end()),
                              *std::max_element(received.begin(),received.end()));
    for (Count offset = 0; offset < total;) {
        requests.clear();
        for (int p = 0; p < size; ++p) {
            const auto i = static_cast<std::size_t>(p);
            if (offset < received[i]) {
                const int n = static_cast<int>(std::min<Count>(received[i] - offset, INT_MAX));
                submit_request(requests,false,&incoming[i][static_cast<std::size_t>(offset)],n,MPI_BYTE,p,0);
            }
            if (offset < sent[i]) {
                const int n = static_cast<int>(std::min<Count>(sent[i] - offset, INT_MAX));
                // MPI_Isend только читает пакет. Входной адрес имеет общий
                // тип с MPI_Irecv для совместимости со старыми заголовками MPI.
                auto* src=const_cast<char*>(outgoing[i].data()+static_cast<std::size_t>(offset));
                submit_request(requests,true,src,n,MPI_BYTE,p,0);
            }
        }
        if (work) work->run();
        wait_requests(requests);
        offset += std::min<Count>(total - offset, INT_MAX);
    }
    if (work) {
        if (!total) work->run();
        local([&]{work->check();});
    }
    return incoming;
#endif
}
}
