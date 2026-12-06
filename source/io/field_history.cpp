#include "field_history.h"
#include "scheduled_output.h"
#include "number_codec.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace aero {
namespace {
using number_codec::Word;
const char magic[] = "AEROFH02";
const Word commit = 0x31444e454d524641ULL;

void put(std::ostream& out, Word value) { number_codec::write_word(out,value,false); }
Word get(std::istream& in) {
    char bytes[8];
    if (!in.read(bytes,8)) throw FieldError("Truncated field history");
    return number_codec::read_word(bytes);
}
// Формирует каноническое описание серии, включая неизменяемые параметры среды.
std::string header(const FieldSnapshot& s, const HistoryReference& reference) {
    reference.validate();
    if (s.fields.empty()) throw FieldError("Empty field history");
    std::ostringstream out(std::ios::binary);
    out.write(magic,8);
    put(out,number_codec::real_bits(reference.rho));
    put(out,number_codec::real_bits(reference.p));
    put(out,reference.perturbations ? 1 : 0);
    put(out,s.dimension);
    out.write(s.mesh_sha256.data(),64);
    for (auto count:s.counts) put(out,count);
    const auto location=s.fields.front().location;
    put(out,static_cast<Word>(location));
    put(out,s.fields.size());
    for (const auto& f:s.fields) {
        if (f.location!=location || f.components.size()!=1 || f.components[0]!="value" || !f.units.empty())
            throw FieldError("Expected homogeneous scalar surface columns");
        put(out,f.name.size());
        out.write(f.name.data(),static_cast<std::streamsize>(f.name.size()));
    }
    return out.str();
}
void write_frame(std::ostream& out,const FieldSnapshot& s) {
    put(out,s.step);
    put(out,number_codec::real_bits(s.time));
    for (const auto& f:s.fields) {
        if (number_codec::native_little_endian)
            out.write(reinterpret_cast<const char*>(f.values.data()),static_cast<std::streamsize>(8*f.values.size()));
        else for (double v:f.values) put(out,number_codec::real_bits(v));
    }
    put(out,commit^s.step);
    out.flush();
    if (!out) throw FieldError("Cannot finish field history frame");
}
}

void HistoryReference::validate() const {
    if (!(rho>0. && p>0. && std::isfinite(rho) && std::isfinite(p)))
        throw FieldError("Surface history requires positive finite rho_inf and p_inf");
}

void FieldHistoryWriter::append(const std::string& path,const FieldSnapshot& s,const HistoryReference& reference) {
    s.validate();
    const auto schema=header(s,reference);
    if (out_.is_open()) {
        if (schema!=header_) throw FieldError("Changed field history schema: "+path);
        if (s.step<=last_step_ || !(s.time>last_time_)) throw FieldError("Non-increasing field history: "+path);
        write_frame(out_,s);
    } else {
        StagedFieldFile first(path);
        std::ofstream out(first.temporary(),std::ios::binary);
        out.write(schema.data(),static_cast<std::streamsize>(schema.size()));
        write_frame(out,s);
        out.close();
        if (!out) throw FieldError("Cannot create field history: "+path);
        first.publish(false);
        out_.open(path,std::ios::binary|std::ios::app);
        if (!out_) throw FieldError("Cannot append to field history: "+path);
        header_=schema;
    }
    last_step_=s.step;
    last_time_=s.time;
}

bool FieldHistoryReader::matches(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    char tag[8];
    return in.read(tag,8) && !std::memcmp(tag,magic,8);
}

bool FieldHistoryWriter::resume(const std::string& path,const FieldSnapshot& next,const HistoryReference& reference,
                                Word step,double time) {
    if (!FieldHistoryReader::matches(path)) return false;
    FieldReadLimits limits;
    // Размер готовящегося кадра уже известен решателю и может превышать предел обычного внешнего чтения.
    for (const auto& f:next.fields) limits.max_payload_bytes+=sizeof(double)*f.values.size();
    limits.max_decoded_bytes=std::max(limits.max_decoded_bytes,limits.max_payload_bytes);
    FieldHistoryReader file(path,limits);
    if (!file.frames() || file.incomplete_tail()) return false;
    const auto last=file.stamp(file.frames()-1);
    const auto schema=header(next,reference);
    if (last.first!=step || last.second!=time || header(file.metadata(),file.reference())!=schema) return false;
    out_.open(path,std::ios::binary|std::ios::app);
    if (!out_) throw FieldError("Cannot resume field history: "+path);
    header_=schema;
    last_step_=step;
    last_time_=time;
    return true;
}

FieldHistoryReader::FieldHistoryReader(const std::string& path,const FieldReadLimits& limits)
    : in_(path,std::ios::binary) {
    char tag[8],hash[64];
    if (!in_.read(tag,8) || std::memcmp(tag,magic,8)) throw FieldError("Invalid field history: "+path);
    reference_.rho=number_codec::real_from_bits(get(in_));
    reference_.p=number_codec::real_from_bits(get(in_));
    const auto mode=get(in_);
    if (mode>1) throw FieldError("Invalid field history state mode: "+path);
    reference_.perturbations=mode==1;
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
        field.name=std::move(name);
        field.components={"value"};
        field.location=static_cast<FieldLocation>(location);
        metadata_.fields.push_back(std::move(field));
    }
    metadata_.validate(); // Проверяем имена, отпечаток и отсутствие повторов до выделения массивов.
    metadata_.counts=counts;
    const auto entries=counts[location];
    if (entries>std::min(budget,limits.max_decoded_bytes)/8/columns ||
        entries>(std::numeric_limits<Word>::max()-24)/8/columns)
        throw FieldError("History frame exceeds read limit");
    stride_=24+8*columns*entries;
    offset_=static_cast<Word>(in_.tellg());
    in_.seekg(0,std::ios::end);
    const auto end=in_.tellg();
    if (end<0 || static_cast<Word>(end)<offset_) throw FieldError("Invalid history size");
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

Word FieldHistoryReader::frame_offset(Word index) const {
    if (index>=frames_) throw FieldError("Field history frame outside complete range");
    return offset_+index*stride_;
}

std::pair<Word,double> FieldHistoryReader::stamp(Word index) {
    const auto start=frame_offset(index);
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(start));
    const auto step=get(in_);
    const double time=number_codec::real_from_bits(get(in_));
    if (!std::isfinite(time)) throw FieldError("Nonfinite history time");
    in_.seekg(static_cast<std::streamoff>(start+stride_-8));
    if (get(in_)!=(commit^step)) throw FieldError("Uncommitted field history frame");
    return {step,time};
}

void FieldHistoryReader::read_range(Word frame,size_t column,Word begin,size_t count,double* output) {
    const auto entries=metadata_.entity_count(metadata_.fields.at(column).location);
    if (begin>entries || count>entries-begin) throw FieldError("Field history range outside column");
    const auto start=frame_offset(frame)+16+8*(column*entries+begin);
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(start));
    if (number_codec::native_little_endian) {
        if (!in_.read(reinterpret_cast<char*>(output),static_cast<std::streamsize>(8*count)))
            throw FieldError("Truncated field history data");
    } else for (size_t i=0;i<count;++i) output[i]=number_codec::real_from_bits(get(in_));
}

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
