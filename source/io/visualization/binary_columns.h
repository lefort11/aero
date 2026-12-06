#pragma once
#include "../fields.h"
#include "../lzma_stream.h"
#include <algorithm>
#include <array>
#include <fstream>

namespace aero {
// Читает узловые столбцы уже заполненного MPI-файла. Заголовок и смещения
// принадлежат вызывающему коду и соответствуют тому же вызову write_binary_layout.
class BinaryColumns {
    std::ifstream input_;                      // Общий источник для обоих представлений.
    const Field* first_;                       // Начало таблицы полей для поиска смещения по ссылке.
    const std::vector<std::uint64_t>& offsets_; // Байтовые позиции первых значений узловых полей.
    std::array<char, 65536> buffer_;            // Один блок на весь экспорт независимо от размера снимка.
    bool compressed_;                           // Смещения относятся к началам блоков AEROLZMA.
public:
    // Открывает временный файл после завершения коллективной записи всех владельцев.
    BinaryColumns(const std::string& path, const FieldSnapshot& snapshot, const std::vector<std::uint64_t>& offsets,
                  bool compressed = false)
        : input_(path, std::ios::binary), first_(snapshot.fields.data()), offsets_(offsets), compressed_(compressed) {
        if (!input_) throw FieldError("Cannot open MPI snapshot for visualization: " + path);
    }
    // Передаёт числовые блоки потребителю в исходном little-endian порядке файла полей.
    template<class Consumer> void visit(const Field& field, std::uint64_t count, const Consumer& consume) {
        const auto index = static_cast<std::size_t>(&field - first_);
        const auto width=field_bytes(field.precision);
        input_.clear();
        input_.seekg(static_cast<std::streamoff>(offsets_.at(index)));
        if (compressed_) {
            io::LzmaInputBuffer decoder(input_, count * width, true);
            std::istream raw(&decoder);
            raw.exceptions(std::ios::badbit);
            visit_bytes(raw, count, width, consume);
        } else visit_bytes(input_, count, width, consume);
    }
private:
    // Передаёт один и тот же формат little-endian потребителю обычного или сжатого потока.
    template<class Consumer> void visit_bytes(std::istream& input, std::uint64_t count, std::size_t width, const Consumer& consume) {
        while (count) {
            const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(count, buffer_.size() / width));
            if (!input.read(buffer_.data(), static_cast<std::streamsize>(width * n)))
                throw FieldError("Incomplete MPI field column during visualization");
            consume(buffer_.data(), n);
            count -= n;
        }
    }
};
}
