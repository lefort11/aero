#pragma once
#include "wall_timer.h"
#include <array>
#include <cstdint>

namespace aero {
// Детальный профиль одного ранга. Учитываем время ведущего потока без
// двойного счёта вложенных участков. В обычном режиме часы не опрашиваются.
class MpiProfile {
public:
    // Локальная работа, обслуживание шага, упаковка ореола, обмен с картой,
    // постановка запросов, ожидание, коллективные операции и проверки ошибок.
    enum Phase { Local, Service, Pack, Unpack, ToHost, ToDevice, Post, Wait, Collective, Check, Count };
    // Суммарная длительность в секундах, число операций и объём данных в байтах.
    struct Counter {
        double seconds=0.; // Собственное время фазы без дочерних операций.
        std::uint64_t calls=0; // Количество входов в фазу.
        std::uint64_t bytes=0; // Число байтов полезной нагрузки за все входы.
    };
    // Возвращает указатель на профиль ведущего потока или nullptr вне измерения.
    static MpiProfile*& current() {
        static thread_local MpiProfile* active=nullptr;
        return active;
    }
    // Начинает учёт вне вычислительной части шага, запоминает ранг для самопересылок.
    explicit MpiProfile(int rank):rank_(rank),parent_(current()),start_(Clock::now()) {
        current()=this;
        counters_[Service].calls=1;
    }
    // При исключении также снимает профиль до освобождения его буферов.
    ~MpiProfile() { finish(); }
    // Адрес активного объекта должен оставаться неизменным.
    MpiProfile(const MpiProfile&)=delete;
    // Состояние двух одновременно работающих профилей не смешивается.
    MpiProfile& operator=(const MpiProfile&)=delete;

    // Завершает текущий интервал до редукций и вывода самого отчёта.
    void finish() {
        if (current()==this) {
            switch_to(Service);
            current()=parent_;
        }
    }
    // Возвращает накопленные данные одной фазы.
    const Counter& operator[](Phase p) const { return counters_[p]; }
    // Записывает размер запроса к другому рангу, не считая локальные копии.
    void message(bool sending,int peer,std::uint64_t bytes) {
        if (peer==rank_) return;
        auto& counter=sending?sent:received;
        ++counter.calls;
        counter.bytes+=bytes;
    }
    Counter sent,received; // Исходящие и входящие части сообщений MPI без заголовков.

    // Вложенный интервал на стеке вызовов. Пример вложения при работе GPU
    // — упаковка, перенос буфера на хост, затем продолжение упаковки.
    class Scope {
        MpiProfile* profile_; // Активный измеритель, если подробность включена.
        Phase previous_=Service; // Фаза, в которую вернёмся после интервала.
    public:
        // Начинает фазу phase с полезной нагрузкой bytes, если enabled разрешает замер.
        explicit Scope(Phase phase,std::uint64_t bytes=0,bool enabled=true)
            :profile_(enabled?current():nullptr) {
            if (profile_) {
                previous_=profile_->switch_to(phase);
                auto& c=profile_->counters_[phase];
                ++c.calls;
                c.bytes+=bytes;
            }
        }
        // Возобновляет внешний таймер на всех путях выхода.
        ~Scope() { if (profile_) profile_->switch_to(previous_); }
        // У одного интервала ровно один владелец.
        Scope(const Scope&)=delete;
        // Присваивание нарушило бы вложенность фаз.
        Scope& operator=(const Scope&)=delete;
    };
private:
    using Clock=WallTimer::Clock; // Общие монотонные часы решателя.
    int rank_; // Номер процесса в MPI_COMM_WORLD.
    MpiProfile* parent_; // Предыдущий профиль текущего потока.
    Clock::time_point start_; // Начало последнего непрерывного отрезка.
    Phase phase_=Service; // Фаза, которой принадлежит этот отрезок.
    std::array<Counter,Count> counters_{}; // Накопители всех фаз ранга.
    // Закрывает отрезок с одной отметкой времени и возвращает прежнюю фазу.
    Phase switch_to(Phase next) {
        const auto now=Clock::now();
        counters_[phase_].seconds+=std::chrono::duration<double>(now-start_).count();
        start_=now;
        const auto previous=phase_;
        phase_=next;
        return previous;
    }
};
}
