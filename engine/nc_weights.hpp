// engine/nc_weights.hpp - the model's files.  A GGUF file (described in ggml's docs/gguf.md) is a list of settings, a list of weights, then the
// weights' bytes.  ModelFile maps the file into memory and notes where every setting and every weight is.  Nothing is copied: a
// setting is read when somebody asks for it, a weight's bytes when they are used.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nc {

// How a weight's numbers are packed.  The numbers on the right are the file format's own.
enum Packing : uint32_t {
    GGUF_F32 = 0, GGUF_F16 = 1, GGUF_BF16 = 30, GGUF_Q8_0 = 8, GGUF_MXFP4 = 39,
    GGUF_Q2_K = 10, GGUF_Q3_K = 11, GGUF_Q4_K = 12, GGUF_Q5_K = 13, GGUF_Q6_K = 14,
    GGUF_IQ1_S = 19, GGUF_IQ2_XXS = 16, GGUF_IQ2_XS = 17, GGUF_IQ2_S = 22, GGUF_IQ3_XXS = 18, GGUF_IQ3_S = 21, GGUF_IQ4_XS = 23,
};

// The size of `count` packed numbers.  Throws when the engine does not know the packing or the numbers do not fill whole blocks.
size_t packed_size(uint32_t packing, int64_t count);

struct Weight {
    std::string name;
    uint32_t packing = 0;
    std::array<int64_t, 4> dim{{1, 1, 1, 1}};   // dim[0] is a row's length
    const uint8_t* data = nullptr;
    size_t size = 0;                            // in bytes
    int64_t count() const { return dim[0] * dim[1] * dim[2] * dim[3]; }
};

class ModelFile {
public:
    explicit ModelFile(const std::string& path);   // of a model in parts (...-00001-of-00002.gguf): the first part
    ModelFile(ModelFile&&) = delete;

    const std::vector<Weight>& weights() const { return weights_; }
    const Weight* look_up(const std::string& name) const;   // nullptr: there is no such weight
    const Weight& weight(const std::string& name) const;    // throws instead

    // the settings; the ones that return a value throw when the setting is missing or of another kind
    bool has(const std::string& key) const { return settings_.count(key) != 0; }
    std::string text(const std::string& key) const;
    int64_t whole(const std::string& key) const;
    double number(const std::string& key) const;                 // a whole number will do
    std::vector<double> numbers(const std::string& key) const;   // a list; empty when missing

    void let_go();   // the weights are elsewhere now: give the file's memory back (reading it again still works)

private:
    struct Part;                                          // one mapped file
    struct Setting { uint32_t kind; const uint8_t* at; };
    using Settings = std::unordered_map<std::string, Setting>;
    void add_part(const std::string& path);
    const Setting& setting(const std::string& key) const;

    std::vector<std::shared_ptr<Part>> parts_;
    Settings settings_;                                   // the first part's
    std::vector<Weight> weights_;
    std::unordered_map<std::string, size_t> place_;       // name -> index in weights_
};

}  // namespace nc
