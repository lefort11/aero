#pragma once
#include "frame.h"
#include <memory>
#include "../lzma_stream.h"
#include <algorithm>
#include <array>
#include <fstream>

namespace aero {
// Читает узловые столбцы уже заполненного MPI-файла. Заголовок и смещения
// принадлежат вызывающему коду и соответствуют тому же вызову write_binary_layout.
class BinaryColumns {
    std::string path_; // Источник независимых потоков компонент скорости.
    DisplayFrame frame_; // Переход к неподвижным осям в момент снимка.
    std::ifstream input_;                      // Общий источник для обоих представлений.
    const Field* first_;                       // Начало таблицы полей для поиска смещения по ссылке.
    const std::vector<std::uint64_t>& offsets_; // Байтовые позиции первых значений узловых полей.
    std::array<char, 65536> buffer_;            // Один блок на весь экспорт независимо от размера снимка.
    bool compressed_;                           // Смещения относятся к началам блоков AEROLZMA.
public:
    // Открывает временный файл после завершения коллективной записи всех владельцев.
    BinaryColumns(const std::string& path, const FieldSnapshot& snapshot, const std::vector<std::uint64_t>& offsets,
                  bool compressed = false,const fwh::Motion* motion=nullptr)
        : path_(path),frame_(&snapshot,motion),input_(path, std::ios::binary), first_(snapshot.fields.data()), offsets_(offsets), compressed_(compressed) {
        if (!input_) throw FieldError("Cannot open MPI snapshot for visualization: " + path);
    }
    // Передаёт числовые блоки потребителю в исходном little-endian порядке файла полей.
    template<class Consumer> void visit(const Field& field, std::uint64_t count, const Consumer& consume) {
        const int axis=frame_.component(field);
        if (axis<0) {
            Reader reader(input_,offset(field),count,field.precision,compressed_);
            while (count) {
                const auto n=std::min<std::uint64_t>(count,buffer_.size()/reader.width);
                reader.read(buffer_.data(),n);
                consume(buffer_.data(),n);
                count-=n;
            }
            return;
        }
        // Три декодера работают синхронно короткими порциями. Даже при layout=global
        // и LZMA на ведущем процессе не возникает массива скорости размера сетки.
        std::ifstream streams[3];
        std::unique_ptr<Reader> readers[3];
        for (unsigned j=0;j<3;++j) if (const auto* f=frame_.velocity(j)) {
            streams[j].open(path_,std::ios::binary);
            readers[j].reset(new Reader(streams[j],offset(*f),count,f->precision,compressed_));
        }
        // Последняя четверть буфера отведена результату. Даже при разной
        // точности компонент запись double не затрёт ещё не прочитанный float.
        const auto part=buffer_.size()/4;
        auto* result=buffer_.data()+3*part;
        const auto width=field_bytes(field.precision);
        while (count) {
            const auto n=std::min<std::uint64_t>(count,part/sizeof(double));
            for (unsigned j=0;j<3;++j) if (readers[j]) readers[j]->read(buffer_.data()+j*part,n);
            for (size_t i=0;i<n;++i) {
                Coordinate u{};
                for (unsigned j=0;j<3;++j) if (readers[j]) {
                    const auto& r=*readers[j];
                    u[j]=field_codec::load(buffer_.data()+j*part+i*r.width,r.precision);
                }
                field_codec::store(result+i*width,frame_.vector(u)[axis],field.precision);
            }
            consume(result,n);
            count-=n;
        }
    }
private:
    // Возвращает начало заданного столбца в основном файле.
    std::uint64_t offset(const Field& f) const {return offsets_.at(static_cast<size_t>(&f-first_));}
    // Последовательное чтение одного простого либо сжатого столбца.
    struct Reader {
        FieldPrecision precision; // Точность исходного столбца.
        size_t width; // Число байтов на значение.
        std::unique_ptr<io::LzmaInputBuffer> decoder; // Только для LZMA.
        std::unique_ptr<std::istream> decoded; // Поток распакованных значений.
        std::istream* source; // Активный поток на время обхода столбца.
        // Подводит вход к смещению pos с ожидаемой длиной count чисел точности p.
        Reader(std::ifstream& input,std::uint64_t pos,std::uint64_t count,FieldPrecision p,bool compressed)
            :precision(p),width(field_bytes(p)),source(&input) {
            if (!input.is_open()) throw FieldError("Cannot reopen MPI snapshot");
            input.clear();
            input.seekg(static_cast<std::streamoff>(pos));
            if (compressed) {
                decoder.reset(new io::LzmaInputBuffer(input,count*width,true));
                decoded.reset(new std::istream(decoder.get()));
                decoded->exceptions(std::ios::badbit);
                source=decoded.get();
            }
        }
        // Доставляет ровно n значений в dest, сообщая об усечённом файле.
        void read(char* dest,size_t n) {
            if (!source->read(dest,static_cast<std::streamsize>(width*n)))
                throw FieldError("Incomplete MPI field column during visualization");
        }
    };
};
}
