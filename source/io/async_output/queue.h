#pragma once
#include "../../parallel/output_worker.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace aero {
// Одна очередь для всех сжатых зон ранга. Только главный поток готовит задания.
class OutputQueue {
public:
    // Задаёт пределы, поток записи появится при первом подходящем кадре.
    OutputQueue(std::size_t frames, std::size_t bytes) : frame_limit_(frames), byte_limit_(bytes) {
#ifdef _OPENMP
        threads_ = std::min(4, omp_get_max_threads());
#endif
    }

    // Дожидается принятых заданий и при раскрутке стека из-за ошибки солвера.
    ~OutputQueue() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    // До выделения массива ждёт места с учётом уже обрабатываемого кадра.
    // Большой кадр проведём синхронно, когда все предыдущие уже опубликованы.
    bool prepare(std::size_t bytes) {
        if (bytes > byte_limit_) {
            flush();
            return false;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return error_ || (frames_ < frame_limit_ && bytes <= byte_limit_-bytes_); });
        if (error_) std::rethrow_exception(error_);
        return true;
    }

    // Публикует единственное задание, подготовленное после последнего prepare.
    void submit(std::size_t bytes, std::function<void()> write) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_) std::rethrow_exception(error_);
        if (!worker_.joinable()) worker_ = std::thread(&OutputQueue::consume, this);
        jobs_.push_back({bytes, std::move(write)});
        bytes_ += bytes;
        ++frames_;
        changed_.notify_all();
    }

    // Барьер перед recovery. Ошибку записи получает главный поток на всех путях ожидания.
    void flush() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return !frames_ || error_; });
        if (error_) std::rethrow_exception(error_);
    }

private:
    // Одна операция, владеющая неизменяемыми данными кадра или блока общего файла MPI.
    struct Job {
        std::size_t bytes;           // Размер удерживаемых значений.
        std::function<void()> write; // Код сжатия и публикации.
    };
    const std::size_t frame_limit_;  // Число одновременно готовых и записываемых заданий.
    const std::size_t byte_limit_;   // Суммарный лимит несжатых значений на ранг.
    int threads_ = 1;                // Число потоков для независимых блоков кодека.
    std::mutex mutex_;               // Защищает очередь, счётчики и первую ошибку.
    std::condition_variable changed_; // Будит производителя и обработчик при смене состояния.
    std::deque<Job> jobs_;           // Порядок задания совпадает с порядком записи на диск.
    std::size_t frames_ = 0;         // Включает задание, извлечённое обработчиком.
    std::size_t bytes_ = 0;          // Освобождаем квоту после уничтожения буфера задания.
    std::exception_ptr error_;       // Первая ошибка запрещает публикацию последующих кадров.
    bool stopping_ = false;          // После опустошения очереди поток завершится.
    std::thread worker_;             // Единственный потребитель данного ранга.

    // Извлекает задания по одному. Вне блокировки только сжимает и пишет на CPU.
    void consume() {
        in_output_worker() = true;
#ifdef _OPENMP
        omp_set_num_threads(threads_);
#endif
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            auto job = std::move(jobs_.front());
            jobs_.pop_front();
            lock.unlock();
            try {
                job.write();
            } catch (...) {
                lock.lock();
                error_ = std::current_exception();
                jobs_.clear();
                changed_.notify_all();
                return;
            }
            job.write = nullptr;
            lock.lock();
            bytes_ -= job.bytes;
            --frames_;
            changed_.notify_all();
        }
    }
};

// Одна точка выбора между немедленной и фоновой записью для всех видов зон.
class OutputSlot {
public:
    // По умолчанию вызывающий поток записывает данные сам.
    OutputSlot() = default;
    // Вычисляет размер до выделения данных. extra учитывает служебные слова истории.
    OutputSlot(OutputQueue* queue, std::size_t rows, std::size_t columns, std::size_t extra = 0,
               std::size_t word_bytes = sizeof(double)) {
        if (!queue) return;
        const auto limit = std::numeric_limits<std::size_t>::max() / word_bytes;
        if (extra > limit || (columns && rows > (limit-extra)/columns))
            throw std::length_error("Output frame too large");
        bytes_ = (rows*columns + extra)*word_bytes;
        if (queue->prepare(bytes_)) queue_ = queue;
    }
    // Показывает, должен ли буфер пережить возврат из функции вывода.
    bool background() const { return queue_ != nullptr; }
    // Фоновая операция должна владеть всеми изменяемыми данными, переданными писателю.
    template<class Write> void write(Write operation) const {
        if (queue_) queue_->submit(bytes_, std::move(operation));
        else operation();
    }
private:
    OutputQueue* queue_ = nullptr; // Только для кадра, который помещается в очередь.
    std::size_t bytes_ = 0;        // Размер значений одного задания.
};
}
