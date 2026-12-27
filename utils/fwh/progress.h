#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <sstream>
#include <string>

namespace aero {
namespace fwh {
// Ширина терминала в столбцах, 0 при перенаправлении вывода.
size_t terminal_columns();

// До интегрирования проценты относятся к текущему проходу по одной истории.
class HistoryProgress {
    using Clock=std::chrono::steady_clock;
    // Разрешение вывода для данного ранга и возможность обновлять строку на месте.
    const bool enabled_,live_;
    // Этап обработки и имя файла истории.
    const std::string label_;
    // Ближайший разрешённый момент обновления строки.
    Clock::time_point next_{};
    // Есть ли незавершённая строка прогресса.
    bool active_=false;
    // Показывает долю в сотых процента и при last завершает строку.
    void display(unsigned hundredths,bool last) {
        std::ostringstream line;
        line<<"    "<<label_<<" "<<hundredths/100<<'.'<<(hundredths/10)%10<<hundredths%10<<"%";
        if (live_ && active_) std::cout<<'\r';
        std::cout<<line.str();
        if (!live_ || last) std::cout<<'\n';
        std::cout<<std::flush;
        active_=live_ && !last;
        next_=Clock::now()+std::chrono::milliseconds(live_ ? 400 : 10000);
    }
public:
    // Запоминает этап и путь, выбирая режим вывода по типу терминала.
    HistoryProgress(bool enabled,const std::string& stage,const std::string& path)
        : enabled_(enabled),live_(enabled && terminal_columns()>0),
          label_(stage+" "+path.substr(path.find_last_of("/\\")+1)) {
        if (enabled_) display(0,false);
    }
    // Завершает незакрытую строку индикатора, в том числе при исключении.
    ~HistoryProgress() { if (active_) std::cout<<std::endl; }
    // Отображает отношение обработанного объёма done к полному total с ограничением частоты.
    void update(std::uint64_t done,std::uint64_t total) {
        if (enabled_ && done<total && Clock::now()>=next_)
            display(static_cast<unsigned>(10000.*static_cast<double>(done)/static_cast<double>(total)),false);
    }
    // Завершает текущий проход отметкой о полном чтении истории.
    void finish() { if (enabled_) display(10000,true); }
};

// Сообщения выводит ранг 0. Потоки чтения сериализуют вызовы reading().
class Progress {
    using Clock=std::chrono::steady_clock;
    // Признак процесса, выводящего отчёт.
    const bool enabled_;
    // Суммарное число площадок, участвующих в расчёте.
    const size_t total_;
    // Число уже обработанных площадок и размер текущего куска.
    size_t completed_=0,points_=0;
    std::atomic<size_t> integrated_{0}; // При опережающем чтении смещение файла обгоняет вычисление.
    // Метка куска, план работы, длительности этапов и сведения о сохранённой таблице.
    std::string label_,plan_,timing_,saved_;
    // Длина предыдущей строки для удаления оставшихся символов.
    size_t printed_=0;
    // Возможность перезаписывать строку интерактивного терминала.
    const bool live_;
    // Момент следующей публикации промежуточного отчёта.
    Clock::time_point next_{};

    // В длинных расчётах не пишем строку на каждый кадр или блок.
    bool due(bool force) {
        if (!enabled_) return false;
        const auto now=Clock::now();
        if ((!force || !live_) && now<next_) return false;
        next_=now+std::chrono::milliseconds(live_ ? 400 : 10000);
        return true;
    }

    // Возвращает процент выполненной работы с учётом пустого диапазона.
    static double percent(size_t done,size_t total) {
        // На большой сетке один блок может составлять лишь сотые доли процента.
        if (!total || done==total) return 100.;
        return static_cast<int>(10000.*static_cast<double>(done)/static_cast<double>(total))/100.;
    }

    // Печатает состояние текущего этапа с учётом смещения внутри куска.
    void show(size_t offset,const std::string& stage,bool final=false) {
        if (!enabled_) return;
        std::ostringstream line;
        line<<label_<<" "<<percent(offset,points_)<<"% | overall "<<percent(completed_+offset,total_)<<"% | ";
        const size_t prefix=line.str().size();
        line<<stage;
        if (!plan_.empty()) line<<" | "<<plan_;
        std::string text=line.str();
        if (live_) {
            const size_t width=terminal_columns();
            // Последний столбец оставляем свободным, чтобы терминал не перенёс строку.
            if (width>1 && text.size()>=width) {
                const size_t cut=text.find_last_of("|,",width-1);
                if (cut!=std::string::npos && cut>prefix) {
                    text.resize(cut);
                    while (!text.empty() && text.back()==' ') text.pop_back();
                } else if (width>4) text=text.substr(0,width-4)+"...";
                else text.resize(width-1);
            }
            if (printed_) std::cout<<'\r';
            const size_t old=width>1 ? std::min(printed_,width-1) : printed_;
            if (old>text.size()) text.append(old-text.size(),' ');
            printed_=text.size();
        }
        std::cout<<text;
        if (final || !live_) {
            std::cout<<'\n';
            printed_=0;
        }
        std::cout<<std::flush;
    }
public:
    // Настраивает отчёт для заданного числа площадок и режима вывода.
    Progress(bool enabled,size_t total):enabled_(enabled),total_(total),live_(enabled && terminal_columns()>0) {}
    // Переводит курсор на новую строку после незавершённого интерактивного отчёта.
    ~Progress() { if (printed_) std::cout<<std::endl; }

    // Начинает отчёт по куску с заданной меткой, номером и количеством площадок.
    void begin(size_t index,size_t pieces,const std::string& label,size_t points) {
        label_="["+std::to_string(index)+"/"+std::to_string(pieces)+"] "+label;
        points_=points;
        integrated_=0;
        plan_.clear();
        timing_.clear();
        saved_.clear();
        if (live_) show(0,"preparing");
        else next_=Clock::now();
    }

    // Сохраняет описание выбранной разбивки на блоки.
    void plan(const std::string& text) { plan_=text; }
    // Добавляет к плану объём кэша, переданный в байтах.
    void cache(size_t bytes) { plan_="cache "+std::to_string(bytes/(1024*1024))+" MiB, "+plan_; }
    // Публикует для читающего потока конец уже обработанного диапазона.
    void integrated(size_t end) { integrated_.store(end,std::memory_order_relaxed); }

    // Показывает долю просмотренных байтов файла при построении индекса.
    void scanning(const std::string& path,size_t bytes,size_t total) {
        if (!due(false)) return;
        std::ostringstream stage;
        stage<<"sequential read "<<percent(bytes,total)<<"% "<<path.substr(path.find_last_of("/\\")+1);
        show(0,stage.str());
    }

    // Выводит текущие сегмент и кадр, учитывая опережающее чтение.
    void reading(size_t offset,size_t segment,size_t segments,const std::string& path,size_t frame,size_t frames) {
        if (!due(!frame)) return;
        const auto done=integrated_.load(std::memory_order_relaxed);
        std::ostringstream stage;
        stage<<(done<offset ? "prefetch " : "read ")<<segment<<"/"<<segments<<" "<<percent(frame,frames)
             <<"% "<<path.substr(path.find_last_of("/\\")+1)<<" "<<frame<<"/"<<frames;
        show(done,stage.str());
    }

    // Показывает диапазон площадок, участвующих в интегрировании.
    void integrating(size_t offset,size_t count) {
        if (!live_ && !due(false)) return;
        show(integrated_.load(std::memory_order_relaxed),
             "integrating "+std::to_string(offset+1)+"-"+std::to_string(offset+count));
    }

    // Запоминает времена чтения и ожидания в секундах с учётом режима конвейера.
    void timing(double read,double wait,bool pipeline) {
        std::ostringstream text;
        text.precision(3);
        text<<"read "<<read<<"s";
        if (pipeline) text<<", wait "<<wait<<"s";
        timing_=text.str();
    }

    // Сообщает имя записываемой выходной таблицы.
    void writing(const std::string& name) {
        if (live_) show(points_,"writing "+name);
        if (!saved_.empty()) saved_+=", ";
        saved_+=name;
    }

    // Завершает текущий этап и обновляет общий счётчик площадок.
    void finish() {
        show(points_,"saved "+saved_+" | "+timing_,true);
        completed_+=points_;
    }
};
}
}
