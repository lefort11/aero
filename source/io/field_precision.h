#pragma once
#include "number_codec.h"
#include <algorithm>
#include <array>

namespace aero {
// Ширина только записываемого значения поля. В памяти расчёта обе точности представлены double.
enum class FieldPrecision : std::uint8_t { Float32 = 4, Float64 = 8 };

// Возвращает число байтов одного значения в двоичном файле.
constexpr std::size_t field_bytes(FieldPrecision p) { return static_cast<std::size_t>(p); }

namespace field_codec {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559, "Requires IEEE-754 binary32");

// Округляет значение перед сериализацией и возвращает битовое представление binary32.
inline std::uint32_t float_bits(double value) {
    const float narrow=static_cast<float>(value);
    std::uint32_t bits;
    std::memcpy(&bits,&narrow,4);
    return bits;
}

// Записывает одно значение little-endian по невыровненному адресу.
inline void store(char* out,double value,FieldPrecision p) {
    if (p==FieldPrecision::Float64) { number_codec::store_real(out,value); return; }
    const auto bits=float_bits(value);
    if (number_codec::native_little_endian) std::memcpy(out,&bits,4);
    else for (unsigned j=0;j<4;++j) out[j]=static_cast<char>(bits>>(8*j));
}

// Восстанавливает double точно из binary32 либо непосредственно из binary64.
inline double load(const char* in,FieldPrecision p) {
    if (p==FieldPrecision::Float64) return number_codec::read_real(in);
    std::uint32_t bits=0;
    if (number_codec::native_little_endian) std::memcpy(&bits,in,4);
    else for (unsigned j=0;j<4;++j) bits|=std::uint32_t(static_cast<unsigned char>(in[j]))<<(8*j);
    float value;
    std::memcpy(&value,&bits,4);
    return value;
}

// Кодирует часть столбца без копии полного поля. Совпадающее представление копируется целиком.
inline void pack(char* out,const double* values,std::size_t n,FieldPrecision p) {
    if (p==FieldPrecision::Float64 && number_codec::native_little_endian) std::memcpy(out,values,8*n);
    else for (std::size_t i=0;i<n;++i) store(out+i*field_bytes(p),values[i],p);
}

// Декодирует блок файла в вычислительный массив double.
inline void unpack(const char* in,double* values,std::size_t n,FieldPrecision p) {
    if (p==FieldPrecision::Float64 && number_codec::native_little_endian) std::memcpy(values,in,8*n);
    else for (std::size_t i=0;i<n;++i) values[i]=load(in+i*field_bytes(p),p);
}

// Пишет столбец ограниченными порциями; обычный little-endian double передаётся потоку напрямую.
inline void write(std::ostream& out,const double* values,std::size_t count,FieldPrecision p) {
    std::array<char,32768> converted;
    while (count) {
        const bool direct=p==FieldPrecision::Float64 && number_codec::native_little_endian;
        const auto n=std::min<std::size_t>(count,direct ? 65536 : converted.size()/field_bytes(p));
        if (!direct) pack(converted.data(),values,n,p);
        out.write(direct ? reinterpret_cast<const char*>(values) : converted.data(),
                  static_cast<std::streamsize>(n*field_bytes(p)));
        values+=n;
        count-=n;
    }
}

// Читает через переданный получатель байтов, сохраняя его проверки границ и бюджета распаковки.
template<class Read> void read(const Read& bytes,double* values,std::size_t count,FieldPrecision p) {
    if (p==FieldPrecision::Float64 && number_codec::native_little_endian) {
        if (count) bytes(reinterpret_cast<char*>(values),count*8);
        return;
    }
    std::array<char,32768> converted;
    while (count) {
        const auto n=std::min(count,converted.size()/field_bytes(p));
        bytes(converted.data(),n*field_bytes(p));
        unpack(converted.data(),values,n,p);
        values+=n;
        count-=n;
    }
}
}
}
