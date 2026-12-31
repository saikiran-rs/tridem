// tests/picture_check.cpp - the engine's side of pictures, without a GPU.
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -I engine tests/picture_check.cpp engine/nc_picture.cpp -o picture_check
//   ./picture_check                                   damaged picture files are refused
//   ./picture_check FILE LONGEST CELL PATCH > OUT     every picture as the tower gets it (used by tests/check_pictures.py)
#include "nc_picture.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

static const float MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f}, STDV[3] = {0.26862954f, 0.26130258f, 0.27577711f};

static int damaged() {
    const std::string path = "/tmp/picture_check." + std::to_string(getpid());
    auto u32 = [](std::string& s, uint32_t v) { s.append((const char*) &v, 4); };
    auto file = [&](uint32_t count, uint32_t w, uint32_t h, size_t pixels) {
        std::string s = "TRIDPIC1"; u32(s, count);
        for (uint32_t i = 0; i < count && i < 100; ++i) { u32(s, 7 + i); u32(s, w); u32(s, h); }
        return s + std::string(pixels, 'x');
    };
    int bad = 0;
    auto reads = [&](const std::string& bytes, bool want, const char* what) {
        std::ofstream(path, std::ios::binary) << bytes;
        bool ok = true; size_t n = 0;
        try { n = nc::read_pictures(path).size(); } catch (const std::runtime_error&) { ok = false; }
        if (ok != want || (ok && !n)) { std::printf("FAIL %s\n", what); ++bad; }
    };
    const std::string good = file(2, 5, 3, 90);
    reads(good, true, "a good file");
    reads("", false, "an empty file");
    reads("MMI1" + good.substr(4), false, "another kind of file");
    reads(good + "x", false, "a byte too many");
    for (size_t n = 1; n < good.size(); ++n) reads(good.substr(0, n), false, "a file cut short");
    reads(file(0, 0, 0, 0), false, "no pictures");
    reads(file(65, 1, 1, 195), false, "too many pictures");
    reads(file(1, 0, 3, 0), false, "a side of 0");
    reads(file(1, 16385, 1, 16385 * 3), false, "a side too long");
    reads(file(1, 16384, 16384, 10), false, "too many pixels");
    reads(file(1, 0xffffffffu, 0xffffffffu, 3), false, "sizes that overflow");
    unlink(path.c_str());
    std::printf(bad ? "%d FAILED\n" : "OK\n", bad);
    return bad != 0;
}

int main(int argc, char** argv) {
    if (argc == 1) return damaged();
    if (argc != 5) { std::fprintf(stderr, "usage: picture_check [FILE LONGEST CELL PATCH]\n"); return 2; }
    for (const nc::Picture& p : nc::read_pictures(argv[1])) {
        const nc::PictureSize to = nc::seen_size(p.w, p.h, std::atoi(argv[2]), std::atoi(argv[3]));
        const std::vector<float> v = nc::to_patches(p, to, std::atoi(argv[4]), MEAN, STDV);
        const uint32_t head[3] = {(uint32_t) p.start, (uint32_t) to.w, (uint32_t) to.h};
        std::fwrite(head, 4, 3, stdout);
        std::fwrite(v.data(), sizeof(float), v.size(), stdout);
    }
    return 0;
}
