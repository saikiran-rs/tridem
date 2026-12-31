// engine/nc_weights.cpp - see nc_weights.hpp
#include "nc_weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace nc {
namespace {

// packings come in blocks: so many numbers in so many bytes
struct Block { uint32_t packing; int numbers, bytes; };
constexpr Block BLOCKS[] = {
    {GGUF_F32, 1, 4},        {GGUF_F16, 1, 2},        {GGUF_BF16, 1, 2},       {GGUF_Q8_0, 32, 34},     {GGUF_MXFP4, 32, 17},
    {GGUF_Q2_K, 256, 84},    {GGUF_Q3_K, 256, 110},   {GGUF_Q4_K, 256, 144},   {GGUF_Q5_K, 256, 176},   {GGUF_Q6_K, 256, 210},
    {GGUF_IQ1_S, 256, 50},   {GGUF_IQ2_XXS, 256, 66}, {GGUF_IQ2_XS, 256, 74},  {GGUF_IQ2_S, 256, 82},
    {GGUF_IQ3_XXS, 256, 98}, {GGUF_IQ3_S, 256, 110},  {GGUF_IQ4_XS, 256, 136},
};

// the kinds of settings, in the order of the format's numbers: size in bytes and what it is (u/i whole, f fraction, s text, l list)
struct Kind { char what; uint8_t size; };
constexpr Kind KINDS[] = {{'u', 1}, {'i', 1}, {'u', 2}, {'i', 2}, {'u', 4}, {'i', 4}, {'f', 4}, {'u', 1}, {'s', 0}, {'l', 0}, {'u', 8}, {'i', 8}, {'f', 8}};
constexpr uint32_t N_KINDS = sizeof KINDS / sizeof KINDS[0];

[[noreturn]] void refuse(const std::string& path, const std::string& why) { throw std::runtime_error(path + ": " + why); }

// files are little-endian, and so are the processors this engine runs on
uint64_t bits(const uint8_t* at, size_t size) { uint64_t v = 0; std::memcpy(&v, at, size); return v; }

int64_t as_whole(Kind k, const uint8_t* at) {
    const uint64_t v = bits(at, k.size);
    const int spare = 64 - 8 * k.size;
    return k.what == 'i' ? (int64_t) (v << spare) >> spare : (int64_t) v;
}

double as_number(Kind k, const uint8_t* at) {
    if (k.what != 'f') return (double) as_whole(k, at);
    if (k.size == 8) { double v; std::memcpy(&v, at, 8); return v; }
    float v; std::memcpy(&v, at, 4); return v;
}

// Walks through a file's header and refuses to step past the end of the file.
class Header {
public:
    Header(const std::string& path, const uint8_t* start, size_t size) : path_(path), at_(start), left_(size) {}
    const uint8_t* here() const { return at_; }
    const uint8_t* step(uint64_t n) {
        if (n > left_) refuse(path_, "the file ends inside its header");
        const uint8_t* was = at_;
        at_ += n; left_ -= n;
        return was;
    }
    uint32_t u32() { return (uint32_t) bits(step(4), 4); }
    uint64_t u64() { return bits(step(8), 8); }
    std::string_view text() { const uint64_t n = u64(); return {(const char*) step(n), (size_t) n}; }
    void step_over(uint32_t kind) {
        const Kind k = known(kind);
        if (k.what == 's') { text(); return; }
        if (k.what != 'l') { step(k.size); return; }
        const Kind item = known(u32());
        uint64_t n = u64();
        if (item.what == 'l') refuse(path_, "a list of lists in its settings");
        if (item.what == 's') { while (n--) text(); return; }
        if (n > left_ / item.size) refuse(path_, "the file ends inside a list");
        step(n * item.size);
    }
private:
    Kind known(uint32_t kind) const {
        if (kind >= N_KINDS) refuse(path_, "a setting of unknown kind " + std::to_string(kind));
        return KINDS[kind];
    }
    const std::string& path_;
    const uint8_t* at_;
    size_t left_;
};

}  // namespace

size_t packed_size(uint32_t packing, int64_t count) {
    for (const Block& b : BLOCKS)
        if (b.packing == packing) {
            if (count < 0 || count % b.numbers) throw std::runtime_error(std::to_string(count) + " numbers do not fill whole blocks of " + std::to_string(b.numbers));
            return (size_t) (count / b.numbers) * b.bytes;
        }
    throw std::runtime_error("weights of GGUF type " + std::to_string(packing) + ", which this engine cannot read");
}

struct ModelFile::Part {
    int file = -1;
    size_t size = 0;
    uint8_t* bytes = nullptr;

    explicit Part(const std::string& path) {
        file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat info;
        if (file < 0 || fstat(file, &info) != 0) { shut(); refuse(path, std::string("cannot be opened (") + std::strerror(errno) + ")"); }
        size = S_ISREG(info.st_mode) ? (size_t) info.st_size : 0;
        void* p = size ? mmap(nullptr, size, PROT_READ, MAP_SHARED, file, 0) : MAP_FAILED;
        if (p == MAP_FAILED) { shut(); refuse(path, size ? "cannot be mapped into memory" : "is empty or not a file"); }
        bytes = (uint8_t*) p;
    }
    ~Part() { shut(); }
    Part(const Part&) = delete;
    void shut() {
        if (bytes) munmap(bytes, size);
        if (file >= 0) close(file);
        bytes = nullptr; file = -1;
    }
};

ModelFile::ModelFile(const std::string& path) {
    add_part(path);
    // "<name>-00001-of-00007.gguf": five digits each, counted from 1
    const size_t digits = 5, tail = std::strlen("00001-of-00007.gguf");
    if (path.size() <= tail) return;
    const size_t no = path.size() - tail, of = no + digits + std::strlen("-of-");
    if (path[no - 1] != '-' || path.compare(no, of - no, "00001-of-") != 0 || path.compare(of + digits, std::string::npos, ".gguf") != 0) return;
    const std::string total = path.substr(of, digits);
    if (total.find_first_not_of("0123456789") != std::string::npos) return;
    for (int n = 2, last = std::stoi(total); n <= last; ++n) {
        std::string number = std::to_string(n);
        number.insert(0, digits - number.size(), '0');
        add_part(std::string(path).replace(no, digits, number));
    }
}

void ModelFile::add_part(const std::string& path) {
    auto part = std::make_shared<Part>(path);
    Header h(path, part->bytes, part->size);
    if (part->size < 4 || std::memcmp(h.step(4), "GGUF", 4) != 0) refuse(path, "is not a GGUF file");
    if (const uint32_t version = h.u32(); version != 2 && version != 3) refuse(path, "GGUF version " + std::to_string(version) + "; this engine reads 2 and 3");
    const uint64_t n_weights = h.u64(), n_settings = h.u64();

    Settings found;
    for (uint64_t n = 0; n < n_settings; ++n) {
        std::string key(h.text());
        const uint32_t kind = h.u32();
        found[std::move(key)] = {kind, h.here()};
        h.step_over(kind);
    }
    uint64_t grid = 32;   // the weights' bytes start at a multiple of this
    if (const auto it = found.find("general.alignment"); it != found.end()) {
        const Kind k = KINDS[it->second.kind];
        const int64_t v = k.what == 'u' || k.what == 'i' ? as_whole(k, it->second.at) : 0;
        if (v < 1 || v > (1 << 20)) refuse(path, "a general.alignment that makes no sense");
        grid = (uint64_t) v;
    }

    const size_t first = weights_.size();
    std::vector<uint64_t> starts;   // of each weight, counted from where the bytes begin
    for (uint64_t n = 0; n < n_weights; ++n) {
        Weight w;
        w.name = std::string(h.text());
        const uint32_t dims = h.u32();
        if (dims < 1 || dims > w.dim.size()) refuse(path, w.name + " has " + std::to_string(dims) + " dimensions");
        int64_t room = int64_t(1) << 40;   // far more numbers than any weight has; keeps every product below in range
        for (uint32_t d = 0; d < dims; ++d) {
            const uint64_t v = h.u64();
            if (v < 1 || v > (uint64_t) room) refuse(path, w.name + " has an impossible size");
            w.dim[d] = (int64_t) v;
            room /= (int64_t) v;
        }
        w.packing = h.u32();
        try { w.size = packed_size(w.packing, w.dim[0]) * (size_t) (w.dim[1] * w.dim[2] * w.dim[3]); }
        catch (const std::runtime_error& e) { refuse(path, w.name + ": " + e.what()); }
        starts.push_back(h.u64());
        if (!place_.emplace(w.name, weights_.size()).second) refuse(path, w.name + " is there twice");
        weights_.push_back(std::move(w));
    }

    const uint64_t header = (uint64_t) (h.here() - part->bytes), begin = (header + grid - 1) / grid * grid;
    const uint64_t room = begin < part->size ? part->size - begin : 0;
    for (size_t n = 0; n < starts.size(); ++n) {
        Weight& w = weights_[first + n];
        if (starts[n] > room || w.size > room - starts[n]) refuse(path, "the file ends before " + w.name + " does (an unfinished download?)");
        w.data = part->bytes + begin + starts[n];
    }
    if (parts_.empty()) settings_ = std::move(found);
    parts_.push_back(std::move(part));
}

const Weight* ModelFile::look_up(const std::string& name) const {
    const auto it = place_.find(name);
    return it == place_.end() ? nullptr : &weights_[it->second];
}

const Weight& ModelFile::weight(const std::string& name) const {
    if (const Weight* w = look_up(name)) return *w;
    throw std::runtime_error("the model has no weight " + name);
}

const ModelFile::Setting& ModelFile::setting(const std::string& key) const {
    const auto it = settings_.find(key);
    if (it == settings_.end()) throw std::runtime_error("the model has no setting " + key);
    return it->second;
}

std::string ModelFile::text(const std::string& key) const {
    const Setting& s = setting(key);
    if (KINDS[s.kind].what != 's') throw std::runtime_error("the model's setting " + key + " is not a text");
    return {(const char*) s.at + 8, (size_t) bits(s.at, 8)};
}

int64_t ModelFile::whole(const std::string& key) const {
    const Setting& s = setting(key);
    const Kind k = KINDS[s.kind];
    if (k.what != 'u' && k.what != 'i') throw std::runtime_error("the model's setting " + key + " is not a whole number");
    return as_whole(k, s.at);
}

double ModelFile::number(const std::string& key) const {
    const Setting& s = setting(key);
    const Kind k = KINDS[s.kind];
    if (!k.size) throw std::runtime_error("the model's setting " + key + " is not a number");
    return as_number(k, s.at);
}

std::vector<double> ModelFile::numbers(const std::string& key) const {
    std::vector<double> out;
    if (!has(key)) return out;
    const Setting& s = setting(key);
    const Kind item = KINDS[s.kind].what == 'l' ? KINDS[bits(s.at, 4)] : Kind{'s', 0};
    if (!item.size) throw std::runtime_error("the model's setting " + key + " is not a list of numbers");
    const uint64_t n = bits(s.at + 4, 8);
    for (uint64_t j = 0; j < n; ++j) out.push_back(as_number(item, s.at + 12 + j * item.size));
    return out;
}

void ModelFile::let_go() {
    for (const auto& p : parts_) {
        madvise(p->bytes, p->size, MADV_DONTNEED);
        posix_fadvise(p->file, 0, 0, POSIX_FADV_DONTNEED);
    }
}

}  // namespace nc
