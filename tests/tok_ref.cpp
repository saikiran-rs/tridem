// Token ids from llama.cpp's own vocabulary code, to check the server's tokenizer against.
// usage: tok_ref vocab.gguf < texts (each text: uint32 length + bytes) > ids (each: uint32 count + int32 ids)
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "llama.h"
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    const llama_vocab* v = llama_model_get_vocab(m);
    uint32_t n;
    while (std::fread(&n, 4, 1, stdin) == 1) {
        std::string s(n, 0);
        if (n && std::fread(&s[0], 1, n, stdin) != n) return 1;
        std::vector<llama_token> ids(n + 8);
        const int k = llama_tokenize(v, s.data(), (int) n, ids.data(), (int) ids.size(), false, false);
        if (k < 0) return 1;
        const uint32_t kk = (uint32_t) k;
        std::fwrite(&kk, 4, 1, stdout); std::fwrite(ids.data(), 4, kk, stdout);
    }
}
