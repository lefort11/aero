// Обе операции используют ту же очередь, что потоки и стадии ALE.
#define AERO_BUILD_DEVICE_WORK
#include <Kokkos_Core.hpp>
#include "device_execution.h"
#include "../aero/sector_rows.h"

namespace aero {
namespace device_work {
// Применяет ограничение в count узлах, возвращает текст ошибки запуска или nullptr.
const char* aero_device_symmetry(const SymmetryUpdate& work,MeshIndex count) {
    return run_rows(-1,"Aero: symmetry",count,work);
}

// Обновляет count образов в текущем поле, возвращает текст ошибки запуска или nullptr.
const char* aero_device_sector_images(const SectorImages& work,MeshIndex count) {
    return run_rows(-1,"Aero: sector images",count,work);
}

// Собирает собственные строки до обмена и дополняет их после получения парных.
// count задаёт число узлов среза. Возвращает сообщение об ошибке запуска или nullptr.
const char* aero_device_sector_balance(const SectorBalance& work,MeshIndex count,bool complete) {
    return run_rows(-1,"Aero: sector balance",count,KOKKOS_LAMBDA(MeshIndex i) {
        work.process(i,complete);
    });
}
}
}
