#pragma once
#include "grad.h"
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace aero {
namespace viscosity {
namespace metric_pages {
// Реализация для системных страниц находится в grad.cpp, вне заголовков вычислительных ядер.
bool use_mapping(std::size_t bytes);
void* map(std::size_t bytes);
void unmap(void* ptr, std::size_t bytes) noexcept;
std::size_t discard(void* ptr, std::size_t first_byte, std::size_t end_byte);

template<class T> struct Allocator {
    using value_type = T;
    using propagate_on_container_swap = std::true_type;
    bool paged = false;
    Allocator() = default;
    explicit Allocator(bool use_pages) : paged(use_pages) {}
    template<class U> Allocator(const Allocator<U>& other) : paged(other.paged) {}
    template<class U> bool operator==(const Allocator<U>& other) const { return paged==other.paged; }
    template<class U> bool operator!=(const Allocator<U>& other) const { return !(*this==other); }

    T* allocate(std::size_t count) {
        if (count>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::bad_alloc();
        const auto bytes=count*sizeof(T);
        if (paged && use_mapping(bytes)) return static_cast<T*>(map(bytes));
        return std::allocator<T>().allocate(count);
    }
    void deallocate(T* ptr,std::size_t count) noexcept {
        const auto bytes=count*sizeof(T);
        if (paged && use_mapping(bytes)) unmap(ptr,bytes);
        else std::allocator<T>().deallocate(ptr,count);
    }
};
}

// CPU и GPU видят прежнюю сплошную нумерацию пар. Во время преобразования
// большой таблицы на хосте полностью обработанные страницы можно вернуть ОС.
class PairMetricStorage {
    using Allocator = metric_pages::Allocator<PairMetric>;
    using Vector = std::vector<PairMetric,Allocator>;
    Vector values_;
    std::size_t released_bytes_ = 0;
    friend class GradientBuilder;
    static_assert(std::is_trivially_destructible<PairMetric>::value,"discarded metrics must need no destructor");
    bool mapped() const {
        return values_.get_allocator().paged && metric_pages::use_mapping(values_.capacity()*sizeof(PairMetric));
    }
public:
    void enable_page_release() {
        if (values_.empty() && !values_.get_allocator().paged) Vector(Allocator(true)).swap(values_);
    }
    std::size_t size() const { return values_.size(); }
    PairMetric* data() { return values_.data(); }
    const PairMetric* data() const { return values_.data(); }
    const PairMetric& operator[](std::size_t i) const { return values_[i]; }
    void resize(std::size_t n) { values_.resize(n); }
    // После чтения коэффициентов освобождаем полные страницы префикса.
    // Страница на границе групп остаётся доступной до следующего вызова.
    void release_before(std::size_t end) {
        if (end>size()) throw std::out_of_range("AES metric page range");
        const auto end_byte=end*sizeof(PairMetric);
        if (mapped() && end_byte>released_bytes_)
            released_bytes_=metric_pages::discard(data(),released_bytes_,end_byte);
    }
    void clear_and_release() {
        Vector(values_.get_allocator()).swap(values_);
        released_bytes_=0;
    }
};
}
}
