// vistest: run the vision tower on one raw RGB picture.  vistest MMPROJ RGB W H OUT.f32 [REPEAT]
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include "nc_vision.hpp"
int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: vistest MMPROJ RGB W H OUT.f32 [REPEAT]\n"); return 2; }
    nc::Vision v(argv[1]);
    std::fprintf(stderr, "%s\n", v.describe().c_str());
    nc::Picture p; p.w = std::atoi(argv[3]); p.h = std::atoi(argv[4]);
    p.rgb.resize((size_t) p.w * p.h * 3);
    std::ifstream in(argv[2], std::ios::binary);
    if (!in.read((char*) p.rgb.data(), (std::streamsize) p.rgb.size())) { std::fprintf(stderr, "short RGB file\n"); return 1; }
    const nc::PictureSize as = v.size(p.w, p.h);
    const std::vector<float> patches = v.patches(p);
    const size_t need = v.need_bytes(as.w, as.h);
    std::fprintf(stderr, "picture %dx%d -> %dx%d, workspace %.1f MiB\n", p.w, p.h, as.w, as.h, need / 1048576.0);
    uint8_t* ws = nullptr;
    if (cudaMalloc(&ws, need) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    cudaStream_t st; cudaStreamCreate(&st);
    cublasHandle_t blas; cublasCreate(&blas);
    nc::VisOut o;
    const int rep = argc > 6 ? std::atoi(argv[6]) : 1;
    for (int r = 0; r < rep; ++r) {
        v.encode(patches, as.w, as.h, ws, need, st, blas, o);
        std::fprintf(stderr, "encode %.1f ms (weights %.1f ms), %dx%d rows of %d\n", v.last_ms, v.last_upload_ms, o.nx, o.ny, o.n_out);
    }
    std::ofstream out(argv[5], std::ios::binary);
    out.write((const char*) o.embd.data(), (std::streamsize) (o.embd.size() * sizeof(float)));
    return 0;
}
