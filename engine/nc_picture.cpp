// engine/nc_picture.cpp - see nc_picture.hpp
#include "nc_picture.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace nc {

std::vector<Picture> read_pictures(const std::string& path) {
    constexpr uint32_t MOST = 64, SIDE = 16384;            // the server's own limits
    constexpr uint64_t PIXELS = 64u << 20, BYTES = 256u << 20;
    struct Entry { uint32_t start, w, h; };
    struct { char tag[8]; uint32_t count; } head;
    std::ifstream f(path, std::ios::binary);
    if (!f.read((char*) &head, sizeof head)) throw std::runtime_error("the picture file cannot be read");
    if (std::memcmp(head.tag, "TRIDPIC1", 8) || !head.count || head.count > MOST) throw std::runtime_error("not a picture file of this server's version");
    std::vector<Entry> list(head.count);
    if (!f.read((char*) list.data(), (std::streamsize) (sizeof(Entry) * list.size()))) throw std::runtime_error("the picture file ends too early");
    uint64_t bytes = sizeof head + sizeof(Entry) * list.size();
    for (const Entry& e : list) {
        if (!e.w || !e.h || e.w > SIDE || e.h > SIDE || (uint64_t) e.w * e.h > PIXELS)
            throw std::runtime_error("a picture of " + std::to_string(e.w) + "x" + std::to_string(e.h) + " pixels");
        bytes += (uint64_t) e.w * e.h * 3;
    }
    // the sizes are checked against the file before any memory is taken for pixels
    if (bytes > BYTES || bytes != std::filesystem::file_size(path)) throw std::runtime_error("the picture file has the wrong length");
    std::vector<Picture> out;
    for (const Entry& e : list) {
        Picture p{e.start, (int) e.w, (int) e.h, std::vector<uint8_t>((size_t) e.w * e.h * 3)};
        if (!f.read((char*) p.rgb.data(), (std::streamsize) p.rgb.size())) throw std::runtime_error("the picture file cannot be read");
        out.push_back(std::move(p));
    }
    return out;
}

uint64_t picture_digest(const Picture& p) {
    uint64_t h = 1469598103934665603ull ^ ((uint64_t) p.w << 32 | (uint32_t) p.h);
    const size_t n8 = p.rgb.size() / 8;
    const uint8_t* d = p.rgb.data();
    for (size_t i = 0; i < n8; ++i) { uint64_t w; std::memcpy(&w, d + i * 8, 8); h = (h ^ w) * 1099511628211ull; h ^= h >> 29; }
    for (size_t i = n8 * 8; i < p.rgb.size(); ++i) h = (h ^ d[i]) * 1099511628211ull;
    h ^= h >> 31; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 32;
    return h;
}

PictureSize seen_size(int w, int h, int longest, int cell) {
    const double over = (double) std::max(w, h) / longest;
    auto side = [&](int s) {
        if (over > 1) s = std::max(1, (int) std::nearbyint(s / over));   // halves go to the even number, as in Python
        return (s + cell - 1) / cell * cell;
    };
    return {side(w), side(h)};
}

namespace {

// Area resizing along one side: every new pixel is the average of the old pixels it covers.  On a line of from * to
// units an old pixel is `to` units long and a new one `from`, so all the borders are whole numbers and one walk along
// the line finds every overlap.
struct Share { int old, now; float part; };                // `part` of the new pixel comes from the old one

std::vector<Share> shares(int from, int to, bool two) {    // two: at most two old pixels each (see to_patches)
    std::vector<Share> v;
    v.reserve((size_t) from + to);
    int64_t at = 0;
    for (int o = 0, n = 0; o < from && n < to;) {
        const int64_t old_end = (int64_t) (o + 1) * to, new_end = (int64_t) (n + 1) * from, stop = std::min(old_end, new_end);
        const float part = (float) ((double) (stop - at) / from);
        if (two && v.size() > 1 && v[v.size() - 2].now == n) v.back().part += part;
        else v.push_back({o, n, part});
        at = stop;
        o += stop == old_end;
        n += stop == new_end;
    }
    return v;
}

}  // namespace

std::vector<float> to_patches(const Picture& p, PictureSize to, int patch, const float mean[3], const float stdv[3]) {
    // OpenCV's INTER_AREA, the reference, reads two pixels per side and no more as soon as one side grows
    const bool grows = to.w > p.w || to.h > p.h;
    const std::vector<Share> across = shares(p.w, to.w, grows), down = shares(p.h, to.h, grows);
    const size_t W = (size_t) to.w, columns = W / patch, cell = (size_t) patch * patch;
    std::vector<float> row(3 * W), sum(3 * W), out(3 * W * to.h);   // row: one old row at the new width, by colour
    int in_row = -1;
    for (size_t i = 0; i < down.size(); ++i) {
        const Share& d = down[i];
        if (d.old != in_row) {
            const uint8_t* px = p.rgb.data() + (size_t) d.old * p.w * 3;
            std::fill(row.begin(), row.end(), 0.f);
            float *r = row.data(), *g = r + W, *b = g + W;
            for (const Share& a : across) {
                const uint8_t* q = px + (size_t) a.old * 3;
                r[a.now] += a.part * q[0]; g[a.now] += a.part * q[1]; b[a.now] += a.part * q[2];
            }
            in_row = d.old;
        }
        if (i == 0 || down[i - 1].now != d.now) std::fill(sum.begin(), sum.end(), 0.f);
        for (size_t x = 0; x < 3 * W; ++x) sum[x] += d.part * row[x];
        if (i + 1 < down.size() && down[i + 1].now == d.now) continue;
        // the new row is complete: a strip of it goes to every patch it crosses
        float* line = out.data() + (size_t) (d.now / patch) * columns * 3 * cell + (size_t) (d.now % patch) * patch;
        for (int c = 0; c < 3; ++c) {
            const float *s = sum.data() + (size_t) c * W, scale = 1.f / (255.f * stdv[c]), shift = mean[c] / stdv[c];
            for (size_t k = 0; k < columns; ++k)
                for (int x = 0; x < patch; ++x) line[(k * 3 + (size_t) c) * cell + (size_t) x] = s[k * patch + (size_t) x] * scale - shift;
        }
    }
    return out;
}

}  // namespace nc
