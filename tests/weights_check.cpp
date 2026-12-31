// tests/weights_check.cpp - the model file reader: files made here, damaged copies of them, and any GGUF files named on the command line.
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -I engine tests/weights_check.cpp engine/nc_weights.cpp -o weights_check && ./weights_check [model.gguf ...]
#include "nc_weights.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>

using namespace nc;
static int bad = 0;
static void expect(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++bad; } }
static void refuses(const char* what, const std::string& reason, const std::function<void()>& f) {
    try { f(); std::printf("FAIL %s: accepted\n", what); ++bad; }
    catch (const std::runtime_error& e) { if (std::string(e.what()).find(reason) == std::string::npos) { std::printf("FAIL %s: \"%s\"\n", what, e.what()); ++bad; } }
}

struct Out {   // writes a GGUF file piece by piece
    std::string b;
    template <class T> Out& n(T v) { b.append((const char*) &v, sizeof v); return *this; }
    Out& s(const std::string& t) { n<uint64_t>(t.size()); b += t; return *this; }
    Out& key(const std::string& k, uint32_t kind) { s(k); return n(kind); }
};
struct W { std::string name; std::vector<uint64_t> dim; uint32_t packing; uint64_t at; };
static std::string file(uint32_t version, uint64_t n_set, const Out& set, const std::vector<W>& ws, size_t data, size_t grid = 32) {
    Out o; o.b = "GGUF"; o.n(version).n<uint64_t>(ws.size()).n(n_set); o.b += set.b;
    for (const W& w : ws) { o.s(w.name).n<uint32_t>((uint32_t) w.dim.size()); for (uint64_t d : w.dim) o.n(d); o.n(w.packing).n(w.at); }
    o.b.resize((o.b.size() + grid - 1) / grid * grid, '\0');
    for (size_t i = 0; i < data; ++i) o.b += (char) (i * 7 + 3);
    return o.b;
}
static std::string dir;
static std::string save(const std::string& name, const std::string& bytes) { const std::string p = dir + "/" + name; std::ofstream(p, std::ios::binary) << bytes; return p; }

// touch everything a file offers
static uint64_t use(const ModelFile& m) {
    uint64_t sum = 0;
    for (const Weight& w : m.weights()) { sum += (uint64_t) w.data[0] + w.data[w.size - 1] + (uint64_t) w.count(); expect(m.look_up(w.name) == &w, "a weight is found by its name"); }
    for (const char* k : {"text", "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "yes", "f32", "f64", "list", "ints", "words", "general.alignment", "none"}) {
        try { sum += m.text(k).size(); } catch (const std::runtime_error&) {}
        try { sum += (uint64_t) m.whole(k); } catch (const std::runtime_error&) {}
        try { sum += std::isfinite(m.number(k)); } catch (const std::runtime_error&) {}
        try { sum += m.numbers(k).size(); } catch (const std::runtime_error&) {}
    }
    return sum;
}

int main(int argc, char** argv) {
    char tmp[] = "/tmp/weights_check.XXXXXX"; dir = mkdtemp(tmp);
    Out set;
    set.key("text", 8).s("nemochonk"); set.key("u8", 0).n<uint8_t>(200); set.key("i8", 1).n<int8_t>(-5); set.key("u16", 2).n<uint16_t>(60000); set.key("i16", 3).n<int16_t>(-300);
    set.key("u32", 4).n<uint32_t>(4000000000u); set.key("i32", 5).n<int32_t>(-7); set.key("u64", 10).n<uint64_t>(1ull << 40); set.key("i64", 11).n<int64_t>(-(1ll << 40)); set.key("yes", 7).n<uint8_t>(1);
    set.key("f32", 6).n<float>(0.5f); set.key("f64", 12).n<double>(1e-5); set.key("list", 9).n<uint32_t>(6).n<uint64_t>(3).n(1.f).n(2.f).n(4.f);
    set.key("ints", 9).n<uint32_t>(5).n<uint64_t>(2).n<int32_t>(-1).n<int32_t>(9); set.key("words", 9).n<uint32_t>(8).n<uint64_t>(2).s("a").s("bc"); set.key("empty", 9).n<uint32_t>(8).n<uint64_t>(0);
    const uint64_t n_set = 16;
    const std::vector<W> ws = {{"a", {4, 3}, GGUF_F32, 0}, {"b", {64}, GGUF_Q8_0, 64}, {"c", {256, 2}, GGUF_IQ3_S, 160}};
    const std::string good = file(3, n_set, set, ws, 380);
    {
        ModelFile m(save("good.gguf", good));
        expect(m.text("text") == "nemochonk", "text"); expect(m.whole("u8") == 200 && m.whole("i8") == -5 && m.whole("u16") == 60000 && m.whole("i16") == -300, "small whole numbers");
        expect(m.whole("u32") == 4000000000ll && m.whole("i32") == -7 && m.whole("u64") == 1ll << 40 && m.whole("i64") == -(1ll << 40) && m.whole("yes") == 1, "large whole numbers");
        expect(m.number("f32") == 0.5 && m.number("f64") == 1e-5 && m.number("i32") == -7, "numbers"); expect(m.numbers("list") == std::vector<double>({1, 2, 4}) && m.numbers("ints") == std::vector<double>({-1, 9}), "lists");
        expect(m.numbers("none").empty() && !m.has("none") && m.has("words") && m.has("empty"), "missing settings");
        const Weight &a = m.weight("a"), &b = m.weight("b"), &c = m.weight("c"); auto at = [&](const Weight& w, size_t i) { return w.data[0] == (uint8_t) (i * 7 + 3); };
        expect(a.size == 48 && a.count() == 12 && a.dim[1] == 3 && a.dim[3] == 1 && at(a, 0), "weight a"); expect(b.size == 68 && at(b, 64), "weight b"); expect(c.size == 220 && at(c, 160), "weight c");
        m.let_go(); expect(at(c, 160), "readable after let_go");
        refuses("missing weight", "no weight x", [&] { m.weight("x"); }); refuses("missing setting", "no setting x", [&] { m.whole("x"); });
        refuses("text as number", "not a whole number", [&] { m.whole("text"); }); refuses("fraction as whole", "not a whole number", [&] { m.whole("f32"); });
        refuses("number as text", "not a text", [&] { m.text("u32"); }); refuses("words as numbers", "not a list of numbers", [&] { m.numbers("words"); });
    }
    {   // other alignment, version 2, a model in parts (only the first part's settings count)
        Out g; g.key("general.alignment", 4).n<uint32_t>(128); ModelFile m(save("aligned.gguf", file(2, 1, g, {{"a", {8}, GGUF_F32, 128}}, 160, 128))); expect(m.weight("a").data[0] == (uint8_t) (128 * 7 + 3), "alignment 128");
        Out one, two; one.key("part", 4).n<uint32_t>(1); two.key("part", 4).n<uint32_t>(2); two.key("extra", 4).n<uint32_t>(2);
        const std::string first = save("m-00001-of-00003.gguf", file(3, 1, one, {{"a", {8}, GGUF_F32, 0}}, 32));
        save("m-00002-of-00003.gguf", file(3, 2, two, {{"b", {8}, GGUF_F32, 0}}, 32)); refuses("a part is missing", "m-00003-of-00003.gguf: cannot be opened", [&] { ModelFile p(first); });
        save("m-00003-of-00003.gguf", file(3, 0, Out(), {{"c", {8}, GGUF_F32, 0}}, 32)); ModelFile p(first); expect(p.weights().size() == 3 && p.look_up("c") && p.whole("part") == 1 && !p.has("extra"), "three parts");
        save("m-00003-of-00003.gguf", file(3, 0, Out(), {{"a", {8}, GGUF_F32, 0}}, 32)); refuses("the same weight in two parts", "a is there twice", [&] { ModelFile q(first); });
    }
    auto broken = [&](const char* what, const std::string& why, const std::string& bytes) { const std::string p = save("broken.gguf", bytes); refuses(what, why, [&] { ModelFile m(p); }); };
    refuses("no file", "cannot be opened", [&] { ModelFile m(dir + "/none.gguf"); }); refuses("a folder", "not a file", [&] { ModelFile m(dir); });
    broken("empty", "is empty", ""); broken("three bytes", "not a GGUF", "GGU"); broken("other file", "not a GGUF", std::string(100, 'x')); broken("version 1", "GGUF version 1", file(1, 0, Out(), {}, 0)); broken("version 4", "GGUF version 4", file(4, 0, Out(), {}, 0));
    broken("unfinished", "the file ends before c does", good.substr(0, good.size() - 1)); broken("starts past the end", "the file ends before a", file(3, 0, Out(), {{"a", {8}, GGUF_F32, ~0ull - 8}}, 32));
    broken("unknown packing", "GGUF type 77", file(3, 0, Out(), {{"a", {8}, 77, 0}}, 32)); broken("half a block", "whole blocks", file(3, 0, Out(), {{"a", {40}, GGUF_Q8_0, 0}}, 99));
    broken("no dimensions", "0 dimensions", file(3, 0, Out(), {{"a", {}, GGUF_F32, 0}}, 32)); broken("five dimensions", "5 dimensions", file(3, 0, Out(), {{"a", {1, 1, 1, 1, 1}, GGUF_F32, 0}}, 32));
    broken("size zero", "impossible size", file(3, 0, Out(), {{"a", {0}, GGUF_F32, 0}}, 32)); broken("size overflows", "impossible size", file(3, 0, Out(), {{"a", {1ull << 32, 1ull << 32}, GGUF_F32, 0}}, 32));
    { Out g; g.key("general.alignment", 4).n<uint32_t>(0); broken("alignment 0", "general.alignment", file(3, 1, g, {}, 0)); } { Out g; g.key("general.alignment", 8).s("x"); broken("alignment is text", "general.alignment", file(3, 1, g, {}, 0)); }
    { Out g; g.key("k", 13).n<uint64_t>(0); broken("unknown kind", "unknown kind 13", file(3, 1, g, {}, 0)); } { Out g; g.key("k", 9).n<uint32_t>(9).n<uint64_t>(1); broken("list of lists", "list of lists", file(3, 1, g, {}, 0)); }
    { Out g; g.key("k", 9).n<uint32_t>(4).n<uint64_t>(~0ull / 2); broken("endless list", "ends inside a list", file(3, 1, g, {}, 0)); } { Out g; g.key("k", 9).n<uint32_t>(8).n<uint64_t>(~0ull); broken("endless list of texts", "ends inside its header", file(3, 1, g, {}, 0)); }
    { Out g; g.key("k", 8).n<uint64_t>(~0ull); broken("endless text", "ends inside its header", file(3, 1, g, {}, 0)); }

    // cut anywhere, and random damage: refused or readable, never a crash
    size_t refused = 0, read = 0; uint64_t sum = 0;
    auto attempt = [&](const std::string& bytes) { const std::string p = save("damaged.gguf", bytes); try { ModelFile m(p); sum += use(m); ++read; } catch (const std::runtime_error&) { ++refused; } };
    for (size_t n = 0; n < good.size(); ++n) attempt(good.substr(0, n));
    expect(read == 0, "a cut file is refused at every length");
    std::mt19937 rng(7); const size_t head = good.size() - 380;
    for (int k = 0; k < 20000; ++k) { std::string d = good; for (int j = 1 + (int) (rng() % 3); j; --j) d[rng() % head] = (char) (rng() % 4 ? rng() : rng() % 2 ? 0xff : 0); attempt(d); }
    std::printf("damaged copies: %zu refused, %zu still readable (%llu)\n", refused, read, (unsigned long long) sum);

    for (int i = 1; i < argc; ++i) { ModelFile m(argv[i]); size_t bytes = 0; for (const Weight& w : m.weights()) bytes += w.size; use(m); std::printf("%s: %zu weights, %.2f GiB\n", argv[i], m.weights().size(), bytes / 1073741824.0); }
    if (std::system(("rm -rf '" + dir + "'").c_str())) {}
    std::printf(bad ? "FAILED: %d\n" : "ok\n", bad);
    return bad != 0;
}
