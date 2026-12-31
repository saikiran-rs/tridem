// Full-context banks. Physical pages below hot_pages have both blocks in VRAM.
// Every index is device-resident. Sparse attention reads selected overflow rows
// from its own card's mapped backing store. No cross-device writer or P2P.
struct IndexBlock {
    int8_t iq[KV_PAGE][IDX_D];
    __half id[KV_PAGE][IDX_D / 32];
};
struct ValueBlock {
    int8_t k[KV_PAGE][MQA_D], v[KV_PAGE][MQA_D];
    __half kd[KV_PAGE][MQA_D / 32], vd[KV_PAGE][MQA_D / 32];
};
struct Q8Page { IndexBlock index; ValueBlock data; };
static_assert(sizeof(Q8Page) == 680 * KV_PAGE);
struct Banks {
    uint8_t* end = nullptr;  // just below the prompt scratch, grows down
    ValueBlock* spill = nullptr;
    ValueBlock* staged = nullptr;
    ValueBlock* sparse = nullptr;
    int layers = 0, layer = 0, hot_pages = 0;
    __host__ __device__ size_t bytes(int count) const {
        const int hot = count < hot_pages ? count : hot_pages;
        return ((size_t)hot * sizeof(Q8Page) + (size_t)(count-hot) * sizeof(IndexBlock)) * layers;
    }
    __device__ __forceinline__ IndexBlock* index(int pg) const {
        return reinterpret_cast<IndexBlock*>(end - bytes(pg+1) +
            layer * (pg < hot_pages ? sizeof(Q8Page) : sizeof(IndexBlock)));
    }
    __device__ __forceinline__ ValueBlock* data(int pg) const {
        if (pg < hot_pages) return &reinterpret_cast<Q8Page*>(index(pg))->data;
        return spill + (size_t)(pg-hot_pages) * layers + layer;
    }
};
