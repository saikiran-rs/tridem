// engine/nc_picture.hpp - pictures on their way to the vision tower: the server's picture file, the size the model sees
// them in, and their pixels as the tower's input.  Plain C++; tests/check_pictures.py compares it with mistral_common.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nc {

struct Picture { size_t start = 0; int w = 0, h = 0; std::vector<uint8_t> rgb; };   // start: its first token in the prompt

// The file server/tridem_server/pictures.py writes, little endian: "TRIDPIC1", u32 count, count x {u32 start, u32 width,
// u32 height}, then every picture's RGB bytes in the same order.  Throws on anything else.
std::vector<Picture> read_pictures(const std::string& path);
uint64_t picture_digest(const Picture& p);

struct PictureSize { int w, h; };
// The longest side capped at `longest`, then both sides up to whole cells (as mistral_common's ImageEncoder does)
PictureSize seen_size(int w, int h, int longest, int cell);

// The picture resized to `to` and normalized, cut into patches: [rows * columns][3][patch][patch]
std::vector<float> to_patches(const Picture& p, PictureSize to, int patch, const float mean[3], const float stdv[3]);

}  // namespace nc
