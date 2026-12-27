#include "mpi_fields.h"
#include "../io/async_output/queue.h"
#include "../io/visualization/zone_files.h"
#include "../io/scheduled_output.h"
#include "../io/lzma_stream.h"
#include <algorithm>
#include <fstream>
#include <memory>

namespace aero {
namespace {
// Файл ранга 0 и метаданные живут до публикации последнего блока.
struct GlobalFieldFile {
    const std::string path;                // Конечное имя снимка.
    StagedFieldFile staged;                // Временный файл, очищается при ошибке.
    const OutputZone& zone;                // Постоянная конфигурация из расписания.
    const Mesh* mesh;                      // Геометрия общей визуализации.
    FieldSnapshot metadata;                // Схема заголовка без копии столбцов.
    std::vector<std::uint64_t> offsets;    // Смещения для чтения столбцов визуализаторами.
    std::vector<std::string> sections;     // Заголовки между двоичными столбцами.
    std::ofstream file;                    // Поток сжатого файла.
    std::unique_ptr<io::LzmaOutputBuffer> encoder; // Общий кодек последовательных блоков.
    std::unique_ptr<std::ostream> compressed;      // Несжатая сторона потока.

    // Резервирует временное имя и хранит ссылки до сброса очереди.
    GlobalFieldFile(const std::string& name, const OutputZone& config, const Mesh* geometry)
        : path(name), staged(name), zone(config), mesh(geometry) {}

    // Последним действием публикует основной файл и заказанные представления.
    void publish() {
        if (zone.visualize() || zone.motion) publish_zone_files(staged, path, zone, mesh, metadata, &offsets);
        else staged.publish(!zone.numbered());
    }

    // Только писатель обращается к кодеку и файловому потоку. На границах
    // столбцов сохраняем точные смещения, как и для синхронного вывода.
    void block(size_t column, bool first, bool last, const std::vector<unsigned char>& bytes) {
        if (!compressed) {
            sections = metadata.binary_sections();
            file.open(staged.temporary(), std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            encoder.reset(new io::LzmaOutputBuffer(file, true));
            compressed.reset(new std::ostream(encoder.get()));
            compressed->exceptions(std::ios::badbit | std::ios::failbit);
        }
        if (first) {
            *compressed << sections[column] << std::flush;
            offsets[column] = static_cast<std::uint64_t>(file.tellp());
        }
        if (!bytes.empty()) compressed->write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (last) {
            compressed->flush();
            if (column+1 == offsets.size()) {
                *compressed << sections.back();
                encoder->finish();
                file.close();
                publish();
            }
        }
    }
};

// Владельцы передают на ранг 0 по 256 КиБ одного столбца. Память и размер временного
// файла не зависят от объёма несжатого снимка: на диск сразу идут блоки AEROLZMA.
void write_compressed_fields(const Processes& world, const std::shared_ptr<GlobalFieldFile>& output,
                             const std::vector<OwnedNode>& nodes, const FieldRows& rows,
                             std::uint64_t count, size_t columns, OutputQueue* queue, FieldPrecision precision) {
    std::vector<unsigned char> bytes;
    const auto width=field_bytes(precision);
    constexpr size_t batch = 32768;
    for (size_t c = 0; c < columns; ++c) {
        auto node = nodes.begin();
        std::uint64_t first = 0;
        do {
            const size_t n = static_cast<size_t>(std::min<std::uint64_t>(batch, count - first));
            OutputSlot slot;
            world.local([&] {
                if (!world.rank) slot = OutputSlot(queue, n, 1, 0, width);
                bytes.assign(width*n, 0);
                for (; node != nodes.end() && node->id < first+n; ++node)
                    rows.visit_range(node->slot, node->id, c, c+1, [&](size_t, double value) {
                        field_codec::store(reinterpret_cast<char*>(bytes.data())+(node->id-first)*width,value,precision);
                    });
            });
#ifdef AERO_WITH_MPI
            // У каждой исходной строки ровно один владелец, остальные ранги передают нули.
            // Побитовое ИЛИ сохраняет все биты double, включая знак нуля.
            if (n && MPI_Reduce(world.rank ? static_cast<void*>(bytes.data()) : MPI_IN_PLACE, bytes.data(),
                           static_cast<int>(width*n), MPI_UNSIGNED_CHAR, MPI_BOR, 0, MPI_COMM_WORLD) != MPI_SUCCESS)
                throw FieldError("MPI reduction failed while writing a compressed field");
#endif
            world.local([&] {
                if (world.rank) return;
                const bool begin = first == 0, end = first+n == count;
                if (slot.background()) {
                    auto data = std::make_shared<std::vector<unsigned char>>(std::move(bytes));
                    slot.write([output,c,begin,end,data] { output->block(c,begin,end,*data); });
                } else output->block(c,begin,end,bytes);
            });
            first += n;
        } while (first < count);
    }
}
}
// Записывает общий двоичный снимок без сбора поля на процессе 0.
void write_global_fields(const Processes& world, const std::string& directory, const OutputZone& zone,
                         const std::vector<unsigned>& columns, const FieldNodeSelection& mesh,
                         const std::vector<OwnedNode>& nodes, double gamma, std::uint64_t step, double time,
                         const std::vector<double>& state, const LinearBackground& background,const diagnostic::Fields& scalars,
                         const Mesh* visualization_mesh, OutputQueue* queue) {
    std::shared_ptr<GlobalFieldFile> output;
    std::vector<std::uint64_t> offsets;
    std::string temporary;
    world.local([&] {
        // Нулевой процесс создаёт метаданные и резервирует место для каждого столбца.
        offsets.resize(columns.size());
        if (world.rank)
            return;
        auto name = output_filename(zone, step);
        std::replace(name.begin(), name.end(), '\\', '/');
        output = std::make_shared<GlobalFieldFile>(directory + "/" + name, zone, visualization_mesh);
        temporary = output->staged.temporary();
        auto& metadata = output->metadata;
        metadata.dimension = mesh.dimension;
        metadata.mesh_sha256 = mesh.mesh_sha256;
        metadata.counts = mesh.counts;
        metadata.step = step;
        metadata.time = time;
        for (const auto& var : zone.variables)
            metadata.fields.push_back(output_field(var,zone.precision));
        if (zone.compressed()) output->offsets.resize(columns.size());
        else offsets = metadata.write_binary_layout(temporary);
    });
    // Всем владельцам нужны одинаковые путь и начальные смещения столбцов.
    const FieldRows rows{state.data(), mesh.dimension, gamma, background, scalars, columns};
    // Упаковывает узловую запись в формат распределённого файлового обмена.
    const auto encode = [&](const OwnedNode& n, char* dst, std::size_t pitch) {
        // Один раз восстанавливаем физические величины узла, затем раскладываем запрошенные столбцы.
        rows.visit(n.slot, n.id, [&](std::size_t k, double value) { field_codec::store(dst+k*pitch,value,zone.precision); });
    };
    // Исходный номер узла определяет позицию в файле независимо от разбиения сетки.
    if (zone.compressed()) {
        write_compressed_fields(world, output, nodes, rows, mesh.counts[0], columns.size(), queue,zone.precision);
        return;
    } else {
        world.broadcast(temporary, 0);
        world.broadcast(offsets.data(), static_cast<int>(offsets.size()), 0);
        indexed_io::transfer(world, temporary, indexed_io::Access::Write, static_cast<unsigned>(zone.precision), nodes, offsets, std::ref(encode));
    }
    world.local([&] {
        if (world.rank) return;
        output->offsets = std::move(offsets);
        output->publish();
    });
}
}
