#ifndef AERO_PROCESSES_H
#define AERO_PROCESSES_H
#include "mpi_profile.h"
#include <algorithm>
#include <climits>
#include <exception>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef AERO_WITH_MPI
#include <mpi.h>
#endif

namespace aero {
// Неблокирующий обмен вызывает локальную операцию без копирования замыкания.
// Объект не покидает стек вызывающего кода. При ошибке сначала дожидаемся
// всех встречных запросов, затем передаём исключение проверке рангов.
class ExchangeWork {
    const void* task_=nullptr; // Замыкание вызывающей функции на время обмена.
    void (*invoke_)(const void*)=nullptr; // Обёртка единственного вызова без выделения памяти.
    std::exception_ptr error_; // Отложенный отказ локальной операции.
public:
    // Пустая работа подходит обычному обмену с немедленным ожиданием.
    ExchangeWork()=default;
    // Параметр task живёт до конца обмена и не должен обращаться к MPI.
    template<class Task> explicit ExchangeWork(const Task& task):task_(&task) {
        invoke_=[](const void* p){(*static_cast<const Task*>(p))();};
    }
    // Выполняет работу только в первой порции, включая ранг без соседей.
    void run() noexcept {
        if (!invoke_) return;
        try {invoke_(task_);} catch (...) {error_=std::current_exception();}
        invoke_=nullptr;
    }
    // После завершения обмена сообщает о первоначальной ошибке.
    void check() const {if (error_) std::rethrow_exception(error_);}
};

// Внутри процесса к MPI обращается один поток. OpenMP используется в локальных вычислениях.
class Processes {
public:
    // Подготавливает среду MPI и определяет ранг и число процессов.
    Processes(int& argc, char**& argv) {
#ifdef AERO_WITH_MPI
        int provided = 0;
        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
            throw std::runtime_error("Cannot initialize MPI");
        if (provided < MPI_THREAD_FUNNELED) {
            MPI_Finalize();
            throw std::runtime_error("MPI_THREAD_FUNNELED is required");
        }
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
#else
        (void)argc;
        (void)argv;
#endif
    }
    // Завершает созданную объектом среду MPI.
    ~Processes() {
#ifdef AERO_WITH_MPI
        MPI_Finalize();
#endif
    }
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    Processes(const Processes&) = delete;
    // Запрещает копирование, чтобы ресурсы объекта сохраняли единственного владельца.
    Processes& operator=(const Processes&) = delete;

    // До следующего обмена все процессы заканчивают локальную операцию и согласуют ошибку, если она возникла.
    // Процесс с пустым разделом участвует в каждой фазе.
    template <class Work> void local(const Work& work) const {
        if (size == 1) {
            work();
            return;
        }
        std::string error;
        bool failed = false;
        try {
            work();
        } catch (const std::exception& e) {
            failed = true;
            error = e.what();
        }
#ifdef AERO_WITH_MPI
        // Выбираем наименьший номер процесса с ошибкой. Он передаст одну и ту же причину всем рангам.
        int mine = failed ? rank : size, first = size;
        {
            MpiProfile::Scope timing(MpiProfile::Check);
            MPI_Allreduce(&mine, &first, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        }
        if (first == size)
            return;
        int length = static_cast<int>(std::min<std::size_t>(error.size(), INT_MAX));
        MPI_Bcast(&length, 1, MPI_INT, first, MPI_COMM_WORLD);
        error.resize(static_cast<std::size_t>(length));
        if (length)
            MPI_Bcast(&error[0], length, MPI_CHAR, first, MPI_COMM_WORLD);
        throw std::runtime_error("rank " + std::to_string(first) + ": " + error);
#else
        if (failed)
            throw std::runtime_error(error);
#endif
    }
    // Сообщения, индексируемые по процессу обмена.
    using Messages = std::vector<std::string>;
    // Пересылает по одному сообщению каждому процессу. В ответе индекс означает номер отправителя.
    // При заданном work все ранги выполняют независимую операцию, даже
    // когда ни один сосед не прислал данных. Исключения согласуются до выхода.
    Messages exchange(const Messages& outgoing,ExchangeWork* work=nullptr) const {
        return exchange_impl(outgoing,work,nullptr);
    }
    // Собирает исходящие сообщения в build до обмена размерами. Подготовка
    // сообщений и запросов проходит под одной проверкой всех рангов. Пока
    // идут пересылки, work может работать только с независимыми данными.
    template<class Build> Messages pack_exchange(const Build& build,ExchangeWork* work=nullptr) const {
        Messages outgoing;
        const auto pack=[&] {
            outgoing.resize(size);
            build(outgoing);
        };
        // На одном процессе локальные результаты уже готовы, передаём
        // владение содержимым без второй копии таблицы сообщений.
        if (size==1 && !work) {
            pack();
            return outgoing;
        }
        ExchangeWork prepare(pack);
        return exchange_impl(outgoing,work,&prepare);
    }
    // После выбора карты согласует транспорт полей между всеми рангами.
    // Возвращает true только при подтверждённой поддержке указателей CUDA.
    bool configure_gpu_exchange() const;
    // До коллективного выбора безопасен только обмен через хост.
    bool direct_gpu() const { return direct_gpu_; }
    // Собирает короткие диагностические сообщения в порядке номеров процессов на процессе 0.
    Messages gather_text(std::string message) const;
    // Согласует одно наименьшее значение на всех процессах, например допустимый шаг CFL.
    double minimum(double value) const;
    // Глобальная норма либо скалярное произведение распределённых векторов BiCGSTAB.
    double reduce_double(double value, bool maximum) const;
    // Заменяет count элементов values глобальными максимумами при maximum=true,
    // иначе суммами. Выполняет один коллективный обмен для всего набора.
    void reduce_doubles(double* values,int count,bool maximum) const;
    // Выбирает первый доступный глобальный идентификатор среди процессов.
    std::uint64_t first_id(std::uint64_t value) const;
    // Определяет число раундов, достаточное для самого большого локального раздела.
    std::uint64_t maximum_count(std::uint64_t count) const;
    // Суммирует переданное значение по всем процессам.
    std::uint64_t sum(std::uint64_t value) const;
    // Передаёт данные корневого процесса всем участникам коммуникатора.
    void broadcast(std::string& value, int root) const;
    // Передаёт данные корневого процесса всем участникам коммуникатора.
    void broadcast(double* values, int count, int root) const;
    // Передаёт данные корневого процесса всем участникам коммуникатора.
    void broadcast(std::uint64_t* values, int count, int root) const;
    // Передаёт данные корневого процесса всем участникам коммуникатора.
    void broadcast(int* values, int count, int root) const;
    // Собирает данные процессов на корневом ранге.
    void gather(const std::uint64_t* values, int count, std::uint64_t* collected, int root) const;
    // Собирает данные всех процессов на каждом ранге.
    void allgather(const double* values, int count, double* collected) const;
    // Номер данного процесса и число процессов в MPI_COMM_WORLD; при обычном запуске это 0 и 1.
    int rank = 0, size = 1;
private:
    // Общая пересылка готовых или заполняемых через prepare пакетов.
    // Возвращает полученные сообщения в порядке номеров отправителей.
    Messages exchange_impl(const Messages& outgoing,ExchangeWork* work,ExchangeWork* prepare) const;
    mutable bool direct_gpu_ = false; // Возможность передавать MPI адреса памяти карты.
};

// При подготовке обмена состояниями и потоками фиксируем размеры и порядок соседей.
// На шагах по времени пересылаются только значения.
class DoubleExchange {
public:
    // Адрес и число элементов одного буфера обмена.
    struct Buffer {
        // Начало области передаваемых чисел.
        double* data = nullptr;
        // Число double для transfer или байтов для transfer_bytes.
        std::size_t count = 0;
    };
    // Буферы отправки и приёма по соседним процессам.
    std::vector<Buffer> send, receive;
    // Выделяет таблицы отправки и приёма по числу процессов.
    explicit DoubleExchange(int ranks) : send(ranks), receive(ranks) {
#ifdef AERO_WITH_MPI
        requests_.reserve(2 * static_cast<std::size_t>(ranks));
#endif
    }
    // Представление порции обмена. При storage==nullptr используются срезы
    // хоста. Иначе в storage последовательно лежат сообщения обеих сторон.
    struct Window {
        std::size_t first=0,last=0; // Полуинтервал номеров направленных сообщений.
        double* storage=nullptr; // Рабочая память устройства на время одной порции.
        int rank=0; // Локальный ранг для общего порядка пар.
        // В паре сначала передаёт меньший ранг. У обеих сторон одинаковый
        // порядок даже при разной вместимости рабочих буферов.
        bool sending(std::size_t i,int peer) const { return (i%2==0)==(rank<peer); }
    };

    // Резервирует запросы для сообщений длиннее INT_MAX элементов до
    // первой отправки. bytes ограничивает суммарный объём обоих направлений.
    void reserve_fragments(std::size_t bytes);
    // Выбирает следующую порцию целых сообщений без дополнительной памяти.
    // При storage==nullptr берутся все срезы хоста.
    Window window(const std::vector<int>& peers,int rank,std::size_t first,
                  double* storage=nullptr,std::size_t capacity=0) const;
    // Между постановкой и ожиданием одной порции вызывает локальную работу.
    // После последней порции вызывающий проверяет отложенную ошибку.
    void during(const std::vector<int>& peers,const Window& batch,ExchangeWork& work);
    // Обменивает заранее связанные числовые буферы с указанными соседями.
    void transfer(const std::vector<int>& peers);
    // Тот же план для неоднородных записей. При reverse возвращаем вклады владельцам.
    void transfer_bytes(const std::vector<int>& peers,bool reverse);

private:
    // Ставит все части порции в очередь, выполняет независимую работу
    // и ждёт завершения. reverse меняет местами отправку и приём записей T.
    template<class T> void communicate(const std::vector<int>& peers,const Window& batch,
                                      bool reverse,ExchangeWork& work);
#ifdef AERO_WITH_MPI
    // Незавершённые неблокирующие операции обмена MPI.
    std::vector<MPI_Request> requests_;
#endif
};
}
#endif
