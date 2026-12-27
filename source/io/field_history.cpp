#include "field_history.h"
#include "scheduled_output.h"
#include "number_codec.h"
#include "lzma_stream.h"
#include "../parallel/parallel_for.h"
// Читаем параметры кадра через API статически собранной версии из third_party.
#define ZSTD_STATIC_LINKING_ONLY
#include "../../third_party/zstd/zstd.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace aero {
namespace {
using number_codec::Word;
const char magic[] = "AEROFH02";
const char packed_magic[] = "AEROFH03";
const char zstd_magic[] = "AEROFH04";
const Word commit = 0x31444e454d524641ULL;
constexpr Word source_mode_mask=7; // Вид источника и признак пульсаций занимают младшие три бита.
constexpr Word float32_flag=8;     // Следующий бит задаёт ширину физических столбцов.
constexpr Word rotation_flag=16;   // Перед размерностью записаны девять double закона движения.
constexpr Word wall_flag=32;       // Одно избыточное давление на непроницаемой стенке.
constexpr Word wall_force_flag=wall_flag|2; // Три составляющие силы стенки на газ, с учётом площади.
// Один блок принадлежит одному полю. FW-H может прочитать свой диапазон панелей независимо от соседей.
constexpr size_t block_rows = 32768;

// Считает блоки одного столбца без округления потенциально большого размера вверх.
Word blocks_per_column(Word entries) { return entries / block_rows + (entries % block_rows != 0); }

// Распознаёт сигнатуру многокадрового файла и возвращает его формат через format.
bool history_format(const char* tag, FieldFormat& format) {
    if (!std::memcmp(tag, magic, 8)) format = FieldFormat::Binary;
    else if (!std::memcmp(tag, packed_magic, 8)) format = FieldFormat::Lzma;
    else if (!std::memcmp(tag, zstd_magic, 8)) format = FieldFormat::Zstd;
    else return false;
    return true;
}

// Сжатому кадру нужен возврат к его длине. Обычная история по-прежнему открывается только на добавление.
std::ios::openmode append_mode(bool compressed) {
    return std::ios::binary | (compressed ? std::ios::in | std::ios::ate : std::ios::app);
}

// Записывает служебное целое слово заголовка в двоичном формате.
void put(std::ostream& out, Word value) { number_codec::write_word(out,value,false); }
// Читает служебное слово, диагностируя обрыв потока.
Word get(std::istream& in) {
    char bytes[8];
    if (!in.read(bytes,8)) throw FieldError("Truncated field history");
    return number_codec::read_word(bytes);
}
// Формирует каноническое описание серии, включая неизменяемые параметры среды.
std::string header(const FieldSnapshot& s, const HistoryReference& reference, FieldFormat format) {
    reference.validate();
    if (s.fields.empty()) throw FieldError("Empty field history");
    std::ostringstream out(std::ios::binary);
    out.write(format == FieldFormat::Zstd ? zstd_magic : format == FieldFormat::Lzma ? packed_magic : magic,8);
    put(out,number_codec::real_bits(reference.rho));
    put(out,number_codec::real_bits(reference.p));
    const auto precision=s.fields.front().precision;
    const Word kind=reference.kind==fwh::HistoryKind::WallForce ? wall_force_flag :
                    reference.kind==fwh::HistoryKind::Wall ? wall_flag : 2*static_cast<Word>(reference.kind);
    const auto& motion=reference.motion;
    put(out,kind+reference.perturbations+(precision==FieldPrecision::Float32 ? float32_flag : 0)
            +(motion.attached() ? rotation_flag : 0));
    if (fwh::fixed_wind(reference.kind))
        for (double v:reference.wind) put(out,number_codec::real_bits(v));
    if (motion.attached()) {
        for (double v:motion.center) put(out,number_codec::real_bits(v));
        for (double v:motion.axis) put(out,number_codec::real_bits(v));
        for (double v:{motion.omega,motion.phase,motion.origin}) put(out,number_codec::real_bits(v));
    }
    put(out,s.dimension);
    out.write(s.mesh_sha256.data(),64);
    for (auto count:s.counts) put(out,count);
    const auto location=s.fields.front().location;
    put(out,static_cast<Word>(location));
    put(out,s.fields.size());
    for (const auto& f:s.fields) {
        if (f.precision!=precision || f.location!=location || f.components.size()!=1 || f.components[0]!="value" || !f.units.empty())
            throw FieldError("Expected homogeneous scalar surface columns");
        put(out,f.name.size());
        out.write(f.name.data(),static_cast<std::streamsize>(f.name.size()));
    }
    return out.str();
}
// Записывает кадр со значениями в обычных раздельных столбцах снимка.
void write_columns(std::ostream& out,const FieldSnapshot& s,FieldHistoryBuffer* buffer) {
    put(out,s.step);
    put(out,number_codec::real_bits(s.time));
    for (size_t c=0;c<s.fields.size();++c) {
        const auto& f=s.fields[c];
        field_codec::write(out,buffer ? buffer->column(c) : f.values.data(),s.entity_count(f.location),f.precision);
    }
    put(out,commit^s.step);
}

// Контекст закреплён за потоком, каждый блок получает самостоятельный кадр Zstd с контрольной суммой.
class ZstdEncoder {
public:
    // Создаёт контекст Zstandard с контрольной суммой для каждого независимого блока.
    ZstdEncoder() : context_(ZSTD_createCCtx(), ZSTD_freeCCtx) {
        if (!context_) throw FieldError("Cannot create Zstd encoder");
        check(ZSTD_CCtx_setParameter(context_.get(), ZSTD_c_compressionLevel, 1));
        check(ZSTD_CCtx_setParameter(context_.get(), ZSTD_c_checksumFlag, 1));
    }

    // Сжимает подготовленные байтовые плоскости кадра и возвращает содержимое блока.
    std::string encode(const std::string& planes) {
        std::string bytes(ZSTD_compressBound(planes.size()), '\0');
        const auto size = ZSTD_compress2(context_.get(), &bytes[0], bytes.size(), planes.data(), planes.size());
        check(size);
        bytes.resize(size);
        return bytes;
    }
private:
    // Контекст сжатия текущего потока с освобождением средствами Zstandard.
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context_;
    // Преобразует код ошибки Zstandard в исключение с текстом библиотеки.
    static void check(size_t status) {
        if (ZSTD_isError(status)) throw FieldError(ZSTD_getErrorName(status));
    }
};

// Сжимает набор плоскостей с указанными настройками блока.
std::string compress_planes(const std::string& planes, FieldFormat format) {
    if (format == FieldFormat::Zstd) {
        static thread_local ZstdEncoder encoder;
        return encoder.encode(planes);
    }
    std::ostringstream stream(std::ios::binary);
    io::LzmaOutputBuffer encoder(stream, true);
    std::ostream packed(&encoder);
    packed.exceptions(std::ios::badbit | std::ios::failbit);
    packed.write(planes.data(), static_cast<std::streamsize>(planes.size()));
    encoder.finish();
    return stream.tellp() < static_cast<std::streamoff>(planes.size()) ? stream.str() : std::string();
}

// Собирает одинаковые разряды соседних значений рядом. Если сжатие увеличивает размер,
// оставляем исходный блок little-endian, чтобы читатель узнал его по длине.
template<FieldPrecision precision> std::string encode_block(const double* values, size_t count, FieldFormat format) {
    constexpr size_t width=field_bytes(precision);
    const size_t bytes = count * width;
    const char* raw = reinterpret_cast<const char*>(values);
    std::string canonical;
    if (precision==FieldPrecision::Float32 || !number_codec::native_little_endian) {
        canonical.resize(bytes);
        field_codec::pack(&canonical[0],values,count,precision);
        raw = canonical.data();
    }
    if (bytes >= 64) {
        std::string planes(bytes, '\0');
        for (size_t byte = 0; byte < width; ++byte)
            for (size_t i = 0; i < count; ++i) planes[byte*count+i] = raw[width*i+byte];
        auto packed = compress_planes(planes,format);
        if (!packed.empty() && packed.size() < bytes) return packed;
    }
    return std::string(raw, bytes);
}

// Дописывает блоки прямо в файл. Нулевая длина обозначает незавершённый кадр до публикации каталога.
void write_compressed(std::ostream& out, const FieldSnapshot& s, FieldHistoryBuffer* buffer, FieldFormat format) {
    const auto start = out.tellp();
    put(out, s.step);
    put(out, number_codec::real_bits(s.time));
    put(out, 0);
    std::vector<Word> ends;
    const size_t rows = s.entity_count(s.fields.front().location);
    const size_t per_column = blocks_per_column(rows);
    const size_t blocks = per_column * s.fields.size();
    ends.reserve(blocks);
    // Ограничиваем число одновременно работающих кодеков и сохраняем исходный порядок байтов на диске.
    constexpr size_t batch = 4;
    for (size_t first = 0; first < blocks;) {
        const size_t n = std::min(batch, blocks - first);
        std::array<std::string, batch> packed;
        parallel_for(n, [&](size_t i) {
            const size_t index = first + i, c = index / per_column, row = (index % per_column) * block_rows;
            const double* field = buffer ? buffer->column(c) : s.fields[c].values.data();
            const auto length=std::min(block_rows,rows-row);
            packed[i]=s.fields[c].precision==FieldPrecision::Float32 ? encode_block<FieldPrecision::Float32>(field+row,length,format)
                                                                     : encode_block<FieldPrecision::Float64>(field+row,length,format);
        }, rows >= 1024 ? 2 : batch+1);
        for (size_t i = 0; i < n; ++i) {
            out.write(packed[i].data(), static_cast<std::streamsize>(packed[i].size()));
            if (!out) throw FieldError("Cannot write compressed field history block");
            ends.push_back(static_cast<Word>(out.tellp() - start));
        }
        first += n;
    }
    for (Word end : ends) put(out, end);
    put(out, commit ^ s.step);
    const auto end = out.tellp();
    if (start < 0 || end < start) throw FieldError("Cannot finish compressed field history");
    out.seekp(start + std::streamoff(16));
    put(out, static_cast<Word>(end - start));
    out.seekp(end);
}

// До распаковки проверяем размер данных, окно и границы единственного кадра Zstd.
std::string decode_zstd(const std::string& bytes, size_t expected) {
    ZSTD_FrameHeader frame;
    if (ZSTD_getFrameHeader(&frame, bytes.data(), bytes.size()) != 0 ||
        frame.frameType != ZSTD_frame || !frame.checksumFlag || frame.frameContentSize != expected ||
        frame.windowSize > block_rows*sizeof(double) ||
        ZSTD_findFrameCompressedSize(bytes.data(), bytes.size()) != bytes.size())
        throw FieldError("Invalid Zstd surface block header or length");
    std::string result(expected, '\0');
    if (ZSTD_decompress(&result[0], result.size(), bytes.data(), bytes.size()) != expected)
        throw FieldError("Invalid Zstd surface block or checksum");
    return result;
}

// Распаковывает LZMA-блок и проверяет ожидаемый размер результата.
std::string decode_lzma(std::string bytes, size_t expected) {
    std::istringstream input(std::move(bytes), std::ios::binary);
    char tag[8];
    if (!input.read(tag, 8) || std::memcmp(tag, "AEROLZMA", 8)) throw FieldError("Invalid surface block");
    io::LzmaInputBuffer decoder(input, expected);
    std::istream raw(&decoder);
    raw.exceptions(std::ios::badbit);
    bytes.resize(expected);
    if (!raw.read(&bytes[0], static_cast<std::streamsize>(bytes.size())) || raw.peek() != std::char_traits<char>::eof())
        throw FieldError("Invalid decoded surface block size");
    return bytes;
}

// Распаковывает только нужный пространственный блок и передаёт вызывающему его выбранные строки.
template<FieldPrecision precision> void read_block(std::istream& in, size_t stored, size_t rows, size_t first,
                                                   size_t count, double* output, FieldFormat format) {
    constexpr size_t width=field_bytes(precision);
    std::string bytes(stored, '\0');
    if (!in.read(&bytes[0], static_cast<std::streamsize>(stored))) throw FieldError("Truncated surface block");
    if (stored != rows * width) {
        bytes = format == FieldFormat::Zstd ? decode_zstd(bytes,rows*width) : decode_lzma(std::move(bytes),rows*width);
        // Восстанавливаем только запрошенный диапазон панелей. Индекс байта относится к little-endian.
        for (size_t i = 0; i < count; ++i) {
            char word[width];
            for (size_t b = 0; b < width; ++b) word[b] = bytes[b*rows + first+i];
            output[i] = field_codec::load(word,precision);
        }
        return;
    }
    field_codec::unpack(bytes.data()+width*first,output,count,precision);
}
}

// Ограничение streamsize обеспечивает представимость одной операции записи на любом хосте.
void FieldHistoryBuffer::prepare(size_t rows, size_t columns) {
    const auto limit = std::min<std::uintmax_t>(std::numeric_limits<std::streamsize>::max(),
                                                std::numeric_limits<size_t>::max()) / sizeof(double);
    if (!columns || rows > (limit - 3) / columns) throw FieldError("Surface history frame too large");
    const size_t words = 3 + rows * columns;
    if (words > capacity_) {
        release();
        words_.reset(new double[words]); // Каждый элемент будет заполнен до первой записи кадра.
        capacity_ = words;
    }
    rows_ = rows;
    columns_ = columns;
}

// Соответствие схеме проверяем и для прямой записи, и для блочного сжатия.
void FieldHistoryBuffer::check_shape(const FieldSnapshot& s) const {
    if (!columns_ || columns_ != s.fields.size() || rows_ != s.entity_count(s.fields.front().location))
        throw FieldError("Surface history buffer does not match the columns");
}

// На little-endian машине раскладка памяти уже совпадает с форматом истории.
void FieldHistoryBuffer::write(std::ostream& out, const FieldSnapshot& s) {
    check_shape(s);
    if (s.fields.front().precision==FieldPrecision::Float32) {
        write_columns(out,s,this);
        return;
    }
    const size_t size = 3 + rows_ * columns_;
    const auto marker = commit ^ s.step;
    // Метки копируем как биты без численного преобразования больших номеров шагов в double.
    std::memcpy(words_.get(), &s.step, sizeof(s.step));
    words_[1] = s.time;
    std::memcpy(words_.get() + size - 1, &marker, sizeof(marker));
    if (number_codec::native_little_endian) {
        out.write(reinterpret_cast<const char*>(words_.get()), static_cast<std::streamsize>(8 * size));
    } else {
        for (size_t i = 0; i < size; ++i) {
            Word bits;
            std::memcpy(&bits, words_.get() + i, sizeof(bits));
            put(out, bits);
        }
    }
}

// Проверяет согласованность метаданных, сетки и списка полей истории.
void HistoryReference::validate() const {
    if (motion.attached()) {
        if (perturbations || std::abs(coordinate_length(motion.axis)-1.)>1.e-12 ||
            !std::isfinite(motion.omega) || !std::isfinite(motion.phase) || !std::isfinite(motion.origin))
            throw FieldError("Invalid rotating field history");
        for (double x:motion.center) if (!std::isfinite(x)) throw FieldError("Invalid rotation center");
    }
    if (fwh::wall_history(kind) && perturbations) throw FieldError("FW-H wall requires Euler");
    if ((kind==fwh::HistoryKind::Flux && perturbations) || (kind==fwh::HistoryKind::FixedAll && !perturbations))
        throw FieldError("Incompatible FW-H source mode and equation set");
    if (fwh::fixed_wind(kind)) for (double v:wind)
        if (!std::isfinite(v)) throw FieldError("Nonfinite FW-H reference velocity");
    if (!(rho>0. && p>0. && std::isfinite(rho) && std::isfinite(p)))
        throw FieldError("Surface history requires positive finite rho_inf and p_inf");
}

// Добавляет кадр к истории, при первой записи создавая её заголовок.
void FieldHistoryWriter::append(const std::string& path,const FieldSnapshot& s,const HistoryReference& reference,
                                FieldHistoryBuffer* buffer, FieldFormat format) {
    if (buffer) { s.validate_layout(); buffer->check_shape(s); }
    else s.validate();
    const bool compressed = format == FieldFormat::Lzma || format == FieldFormat::Zstd;
    const auto schema=header(s,reference,format);
    // Граница видимости кадра и проверка ошибок общие для обеих раскладок памяти.
    const auto write_frame = [&](std::ostream& out) {
        if (compressed) write_compressed(out, s, buffer, format);
        else if (buffer) buffer->write(out, s);
        else write_columns(out,s,nullptr);
        out.flush();
        if (!out) throw FieldError("Cannot finish field history frame");
    };
    if (out_.is_open()) {
        if (schema!=header_) throw FieldError("Changed field history schema: "+path);
        if (s.step<=last_step_ || !(s.time>last_time_)) throw FieldError("Non-increasing field history: "+path);
        write_frame(out_);
    } else {
        StagedFieldFile first(path);
        std::ofstream out(first.temporary(),std::ios::binary);
        out.write(schema.data(),static_cast<std::streamsize>(schema.size()));
        write_frame(out);
        out.close();
        if (!out) throw FieldError("Cannot create field history: "+path);
        first.publish(false);
        out_.open(path,append_mode(compressed));
        if (!out_) throw FieldError("Cannot append to field history: "+path);
        header_=schema;
    }
    last_step_=s.step;
    last_time_=s.time;
}

// Проверяет соответствие параметров файла запрошенному описанию истории.
bool FieldHistoryReader::matches(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    char tag[8];
    FieldFormat format;
    return in.read(tag,8) && history_format(tag,format);
}

// Готовит историю к продолжению с контрольной точки и сообщает, удалось ли её использовать.
bool FieldHistoryWriter::resume(const std::string& path,const FieldSnapshot& next,const HistoryReference& reference,
                                Word step,double time,FieldFormat format) {
    if (!FieldHistoryReader::matches(path)) return false;
    FieldReadLimits limits;
    // Размер готовящегося кадра уже известен решателю и может превышать предел обычного внешнего чтения.
    for (const auto& f:next.fields) limits.max_payload_bytes+=sizeof(double)*next.entity_count(f.location);
    limits.max_decoded_bytes=std::max(limits.max_decoded_bytes,limits.max_payload_bytes);
    FieldHistoryReader file(path,limits);
    if (!file.frames() || file.incomplete_tail()) return false;
    const auto last=file.stamp(file.frames()-1);
    const auto schema=header(next,reference,format);
    if (last.first!=step || last.second!=time || header(file.metadata(),file.reference(),file.format())!=schema) return false;
    out_.open(path,append_mode(file.compressed()));
    if (!out_) throw FieldError("Cannot resume field history: "+path);
    header_=schema;
    last_step_=step;
    last_time_=time;
    return true;
}

// Открывает файл с заданными лимитами и строит индекс без уведомлений о ходе чтения.
FieldHistoryReader::FieldHistoryReader(const std::string& path,const FieldReadLimits& limits)
    : FieldHistoryReader(path,limits,IndexProgress{}) {}

// Проверяет заголовок и строит индекс кадров, передавая ход чтения обработчику progress.
FieldHistoryReader::FieldHistoryReader(const std::string& path,const FieldReadLimits& limits,const IndexProgress& progress)
    : in_(path,std::ios::binary) {
    char tag[8],hash[64];
    if (!in_.read(tag,8) || !history_format(tag,format_)) throw FieldError("Invalid field history: "+path);
    reference_.rho=number_codec::real_from_bits(get(in_));
    reference_.p=number_codec::real_from_bits(get(in_));
    const auto mode=get(in_);
    const Word source=mode&(wall_flag|source_mode_mask);
    if (mode>(source_mode_mask|float32_flag|rotation_flag|wall_flag) ||
        ((mode&wall_flag) && source!=wall_flag && source!=wall_force_flag))
        throw FieldError("Invalid field history state mode: "+path);
    const auto precision=(mode&float32_flag) ? FieldPrecision::Float32 : FieldPrecision::Float64;
    reference_.kind=source==wall_force_flag ? fwh::HistoryKind::WallForce :
                    source==wall_flag ? fwh::HistoryKind::Wall : static_cast<fwh::HistoryKind>(source/2);
    reference_.perturbations=(mode%2)!=0;
    if (fwh::fixed_wind(reference_.kind))
        for (double& v:reference_.wind) v=number_codec::real_from_bits(get(in_));
    if (mode&rotation_flag) {
        auto& motion=reference_.motion;
        for (double& v:motion.center) v=number_codec::real_from_bits(get(in_));
        for (double& v:motion.axis) v=number_codec::real_from_bits(get(in_));
        motion.omega=number_codec::real_from_bits(get(in_));
        motion.phase=number_codec::real_from_bits(get(in_));
        motion.origin=number_codec::real_from_bits(get(in_));
        if (!motion.attached()) throw FieldError("Invalid rotation axis: "+path);
    }
    reference_.validate();
    const auto dim=get(in_);
    if (dim<1 || dim>3 || !in_.read(hash,64)) throw FieldError("Invalid history mesh metadata");
    metadata_.dimension=static_cast<unsigned>(dim);
    metadata_.mesh_sha256.assign(hash,64);
    std::array<Word,4> counts;
    for (auto& count:counts) count=get(in_);
    const auto location=get(in_), columns=get(in_);
    if ((location!=0 && location!=3) || !columns || columns>limits.max_fields)
        throw FieldError("Invalid history columns");
    Word budget=limits.max_payload_bytes;
    for (Word i=0;i<columns;++i) {
        const auto size=get(in_);
        if (!size || size>limits.max_string_bytes || size>budget) throw FieldError("Invalid history column name");
        budget-=size;
        std::string name(static_cast<size_t>(size),' ');
        if (!in_.read(&name[0],static_cast<std::streamsize>(size))) throw FieldError("Truncated history column");
        Field field;
        field.precision=precision;
        field.name=std::move(name);
        field.components={"value"};
        field.location=static_cast<FieldLocation>(location);
        metadata_.fields.push_back(std::move(field));
    }
    metadata_.validate(); // Проверяем имена, отпечаток и отсутствие повторов до выделения массивов.
    metadata_.counts=counts;
    const auto entries=counts[location];
    const auto width=field_bytes(precision);
    if (entries>budget/sizeof(double)/columns || entries>limits.max_decoded_bytes/width/columns ||
        entries>(std::numeric_limits<Word>::max()-24)/width/columns)
        throw FieldError("History frame exceeds read limit");
    stride_=24+width*columns*entries;
    offset_=static_cast<Word>(in_.tellg());
    in_.seekg(0,std::ios::end);
    const auto end=in_.tellg();
    if (end<0 || static_cast<Word>(end)<offset_) throw FieldError("Invalid history size");
    if (compressed()) {
        index_compressed(static_cast<Word>(end),progress);
        return;
    }
    const auto bytes=static_cast<Word>(end)-offset_;
    frames_=bytes/stride_;
    incomplete_=bytes%stride_!=0;
    if (frames_) {
        const auto start=offset_+(frames_-1)*stride_;
        in_.seekg(static_cast<std::streamoff>(start));
        const Word step=get(in_);
        in_.seekg(static_cast<std::streamoff>(start+stride_-8));
        if (get(in_)!=(commit^step)) {
            --frames_;
            incomplete_=true;
        }
    }
}

// Храним по одному смещению на кадр. Индекс блоков остаётся на диске для чтения по запросу.
void FieldHistoryReader::index_compressed(Word file_end,const IndexProgress& progress) {
    const Word blocks = blocks_per_column(metadata_.entity_count(metadata_.fields.front().location)) * metadata_.fields.size();
    frame_starts_.push_back(offset_);
    while (frame_starts_.back() < file_end) {
        const Word start = frame_starts_.back(), remaining = file_end - start;
        if (remaining < 24) { incomplete_ = true; break; }
        in_.seekg(static_cast<std::streamoff>(start));
        const Word step = get(in_);
        get(in_);
        const Word span = get(in_);
        if (!span || span > remaining) { incomplete_ = true; break; }
        if (span < 32 + blocks*8) throw FieldError("Invalid compressed frame size");
        in_.seekg(static_cast<std::streamoff>(start + span - 8));
        if (get(in_) != (commit ^ step)) {
            if (span != remaining) throw FieldError("Invalid compressed frame marker");
            incomplete_ = true;
            break;
        }
        frame_starts_.push_back(start + span);
        if (progress) progress(start+span,file_end);
    }
    frames_ = frame_starts_.size() - 1;
}

// Определяет байтовую позицию кадра по его индексу.
Word FieldHistoryReader::frame_offset(Word index) const {
    if (index>=frames_) throw FieldError("Field history frame outside complete range");
    return compressed() ? frame_starts_[index] : offset_+index*stride_;
}

// Читает номер шага и физическое время без загрузки значений кадра.
std::pair<Word,double> FieldHistoryReader::stamp(Word index) {
    const auto start=frame_offset(index);
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(start));
    const auto step=get(in_);
    const double time=number_codec::real_from_bits(get(in_));
    if (!std::isfinite(time)) throw FieldError("Nonfinite history time");
    const Word end = compressed() ? frame_starts_[index+1] : start+stride_;
    in_.seekg(static_cast<std::streamoff>(end-8));
    if (get(in_)!=(commit^step)) throw FieldError("Uncommitted field history frame");
    return {step,time};
}

// Записывает запрошенный диапазон строк кадра в буфер вызывающей стороны.
void FieldHistoryReader::read_range(Word frame,size_t column,Word begin,size_t count,double* output) {
    const auto& field=metadata_.fields.at(column);
    const auto entries=metadata_.entity_count(field.location);
    const auto width=field_bytes(field.precision);
    if (begin>entries || count>entries-begin) throw FieldError("Field history range outside column");
    const auto frame_start=frame_offset(frame);
    in_.clear();
    if (compressed()) {
        const Word blocks = blocks_per_column(entries);
        const Word table = frame_starts_[frame+1] - 8 - blocks * metadata_.fields.size() * 8;
        while (count) {
            const Word block = column * blocks + begin / block_rows;
            const size_t first = begin % block_rows;
            const size_t rows = static_cast<size_t>(std::min<Word>(block_rows, entries - (begin - first)));
            const size_t take = std::min(count, rows - first);
            in_.seekg(static_cast<std::streamoff>(table + 8*(block ? block-1 : 0)));
            const Word lo = block ? get(in_) : 24;
            const Word hi = get(in_);
            if (lo < 24 || hi <= lo || hi > table-frame_start || hi-lo > rows*width)
                throw FieldError("Invalid compressed surface block offsets");
            in_.seekg(static_cast<std::streamoff>(frame_start+lo));
            if (field.precision==FieldPrecision::Float32)
                read_block<FieldPrecision::Float32>(in_,static_cast<size_t>(hi-lo),rows,first,take,output,format_);
            else read_block<FieldPrecision::Float64>(in_,static_cast<size_t>(hi-lo),rows,first,take,output,format_);
            begin += take;
            output += take;
            count -= take;
        }
        return;
    }
    const auto start=frame_start+16+width*(column*entries+begin);
    in_.seekg(static_cast<std::streamoff>(start));
    field_codec::read([&](char* out,size_t n) {
        if (!in_.read(out,static_cast<std::streamsize>(n))) throw FieldError("Truncated field history data");
    },output,count,field.precision);
}

// Загружает один снимок по индексу кадра с проверкой размеров.
FieldSnapshot FieldHistoryReader::read(Word index) {
    auto s=metadata_;
    const auto mark=stamp(index);
    s.step=mark.first;
    s.time=mark.second;
    for (size_t c=0;c<s.fields.size();++c) {
        auto& f=s.fields[c];
        f.values.resize(s.entity_count(f.location));
        read_range(index,c,0,f.values.size(),f.values.data());
    }
    return s;
}
}
