#pragma once
#include "upload_compact.h"
#include "device_memory.h"
#include <stdexcept>

namespace aero {
// Обновляет count записей таблицы GPU с позиции first, сохраняя адрес и
// формат, выбранный upload_records. Источник src начинается с первой
// изменённой записи. При переполнении короткого номера передача не начинается.
template<class Wide,class Packed>
gpu::Status update_records(CompactTable<Wide,Packed> target,std::size_t first,
                           std::size_t count,const Wide* src) {
    if (!count) return gpu::Status::Success;
    if (target.narrow) {
        std::vector<Packed> packed;
        if (!pack_records(packed,count,src))
            throw std::logic_error("Updated surface exceeds compact index range");
        return gpu::copy(const_cast<Packed*>(target.narrow)+first,packed.data(),
                         count*sizeof(Packed),gpu::Copy::ToDevice);
    }
    return gpu::copy(const_cast<Wide*>(target.wide)+first,src,count*sizeof(Wide),gpu::Copy::ToDevice);
}
}
