#pragma once
#include <cstring>
#include <string>
#include <type_traits>

namespace aero {
namespace mpi_records {
// Добавляет объект value к packet в представлении однородной сборки MPI.
// Записи не должны содержать указателей, дескрипторов или локальных адресов.
template<class T> inline void pack(std::string& packet,const T& value) {
    static_assert(std::is_trivially_copyable<T>::value,"MPI record must be POD");
    packet.append(reinterpret_cast<const char*>(&value),sizeof(T));
}

// Считывает одну запись T по позиции pos в байтах и передвигает её.
// Для неполной записи используется диагностика вызывающего протокола.
template<class T,class Error>
inline T take(const std::string& packet,size_t& pos,const char* message) {
    static_assert(std::is_trivially_copyable<T>::value,"MPI record must be POD");
    if (pos>packet.size() || packet.size()-pos<sizeof(T)) throw Error(message);
    T item;
    std::memcpy(&item,packet.data()+pos,sizeof(T));
    pos+=sizeof(T);
    return item;
}

// Проверяет длину всего однородного пакета до первого вызова visit.
// Читает записи T в порядке отправителя, без требований к выравниванию.
template<class T,class Error,class Visit>
inline void each(const std::string& packet,const char* message,const Visit& visit) {
    if (packet.size()%sizeof(T)) throw Error(message);
    size_t pos=0;
    while (pos<packet.size()) visit(take<T,Error>(packet,pos,message));
}
}
}
