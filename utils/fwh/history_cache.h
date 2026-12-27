#pragma once
#include "../../source/io/field_history.h"
#include <algorithm>
#include <memory>

namespace aero {
namespace fwh {
// Один распакованный диапазон на пару (кадр, столбец). Номера площадок
// поступают подряд, поэтому новый диапазон можно записать поверх предыдущего.
class HistoryCache {
    // Ширина кэша в точках и число хранимых столбцов.
    size_t width_=0,columns_=0,frames_=0; // Число строк кэша ограничено длиной пакета.
    std::unique_ptr<float[]> single_;
    std::unique_ptr<double[]> full_;

public:
    // Возвращает число точек в кэшируемом диапазоне.
    size_t width() const { return width_; }

    // В кэше храним значения с точностью файла. Все преобразования источников
    // происходят после расширения до double, как при прямом чтении.
    void allocate(size_t width,size_t frames,size_t columns,bool single) {
        columns_=columns;
        frames_=frames;
        width_=width;
        const size_t n=width*frames*columns;
        if (single) single_.reset(new float[n]);
        else full_.reset(new double[n]);
    }

    // Первый вызов для каждого кадра начинается в begin. При пересечении границы
    // копируем оставшийся хвост и только затем распаковываем следующий диапазон.
    void read(FieldHistoryReader& file,size_t frame,size_t field,size_t column,
              size_t begin,size_t end,size_t start,size_t count,double* output,double* scratch) const {
        if (!width_) {
            file.read_range(frame,field,start,count,output);
            return;
        }
        const size_t base=((frame%frames_)*columns_+column)*width_;
        while (count) {
            const size_t aligned=start-start%width_;
            const size_t first=std::max(begin,aligned);
            const size_t length=std::min(end-aligned,width_)-(first-aligned);
            if (start==first) {
                double* decoded=single_ ? scratch : full_.get()+base;
                file.read_range(frame,field,first,length,decoded);
                if (single_) for (size_t j=0;j<length;++j) single_[base+j]=static_cast<float>(decoded[j]);
            }
            const size_t offset=start-first;
            const size_t n=std::min(count,length-offset);
            if (single_) std::copy_n(single_.get()+base+offset,n,output);
            else std::copy_n(full_.get()+base+offset,n,output);
            start+=n;
            output+=n;
            count-=n;
        }
    }
};
}
}
