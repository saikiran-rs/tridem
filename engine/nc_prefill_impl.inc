// engine/nc_prefill_impl.inc - Engine::prefill: a prompt chunk of up to pf_T rows through all 40 layers at once
// (included by nc_engine.cu inside namespace nc, after the Engine class).
//
// Same tensor-parallel layout as forward() and the same two all-reduces per layer, but: dense matrices through cuBLAS
// (Q8_0 -> fp16, fp32 accumulate), the gated delta product as pre-pass / column-parallel scan / post-pass, MQA
// attention in row sub-batches, and the routed experts as a grouped bf16 tensor-core GEMM on the cards: each card
// computes the picks of its own VRAM experts plus a share of the host experts, which it copies into a staging buffer.
// Only the last row's logits are made.  The recurrent state ends in history row 0, so decode continues from there.

#define CKB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    throw std::runtime_error(std::string(#x) + ": cublas status " + std::to_string((int) s_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

static int pf_tiles_cap(int T) { return T * N_USED / 64 + N_EXPERT + 64; }

// cuBLAS, streams, events and the small pinned host tables of a card's prompt path (before the pool is sized, so the
// handle's own allocations count against the free VRAM)
void Engine::pf_setup(Card& c) {
    Pf& p = c.pf;
    k_init_fp4_bf<<<1,256,0,c.st>>>();
    p.T = o_.pf_T;
    p.R = 128;   // rows of a sub-batch at most (indexer picks, attention parts); the scores scratch is 32 MB (rows x depth)
    p.nblk = std::min(Pf::STAGE_MAX, std::max(2, o_.pf_scap / Pf::STAGE_BLK));
    p.scap = p.nblk * Pf::STAGE_BLK;
    CKB(cublasCreate(&p.blas));
    CKB(cublasSetStream(p.blas, c.st));
    const int nm = 28;
    const unsigned fl = cudaHostAllocPortable | cudaHostAllocMapped;
    CK(cudaHostAlloc((void**) &p.h_cnt, sizeof(int) * nm * N_EXPERT, fl));
    CK(cudaHostAlloc((void**) &p.h_off, sizeof(int) * nm * N_EXPERT, fl));
    CK(cudaHostAlloc((void**) &p.h_tiles, sizeof(MoeTile) * nm * (size_t) pf_tiles_cap(p.T), fl));
    CK(cudaEventCreateWithFlags(&p.ev, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&p.cs, cudaStreamNonBlocking));
    for (int h = 0; h < p.nblk; ++h) { CK(cudaEventCreateWithFlags(&p.cdone[h], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&p.gdone[h], cudaEventDisableTiming)); }
    std::memset(p.h_cnt, 0, sizeof(int) * nm * N_EXPERT);
    if (c.idx == 0) {
        const size_t T = (size_t) p.T;
        CK(cudaHostAlloc((void**) &p.h_lat, sizeof(float) * T * LATENT, cudaHostAllocPortable)); CK(cudaHostAlloc((void**) &p.h_sum, sizeof(float) * T * LATENT, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &p.h_ids, sizeof(int) * T * N_USED, cudaHostAllocPortable)); CK(cudaHostAlloc((void**) &p.h_wts, sizeof(float) * T * N_USED, cudaHostAllocPortable));
        for (cudaEvent_t* e : {&p.lrdy, &p.lhost, &p.mixed, &p.sumup}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    }
    CK(cudaStreamCreateWithFlags(&p.xd, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&p.xh, cudaStreamNonBlocking));
    for (int h = 0; h < 2; ++h) { CK(cudaEventCreateWithFlags(&p.xpack[h], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&p.xh2d[h], cudaEventDisableTiming)); }
    for (int h = 0; h < 2; ++h) for (int b = 0; b < 128; ++b) CK(cudaEventCreateWithFlags(&p.xd2h[h][b], cudaEventDisableTiming));
}

// the prompt scratch, carved out of `base` (the cold tail of the card's expert pool, borrowed while a prompt is read);
// with base == nullptr only measures.  Returns the bytes used.
size_t Engine::pf_layout(Card& c, size_t max_proj, uint8_t* base) {
    Pf& p = c.pf;
    p.hcap = std::max(2 * p.T, 4096);
    const size_t T = (size_t) p.T;
    size_t off = 0;
    auto get = [&](auto* tag, size_t n) {
        using U = std::remove_pointer_t<decltype(tag)>;
        off = (off + 255) & ~(size_t) 255;
        U* r = base ? reinterpret_cast<U*>(base + off) : nullptr;
        off += n * sizeof(U);
        return r;
    };
    const int qmax = (o_.mqa_split ? c.HQL : MQA_H) * MQA_D;
    const bool pf_h16 = !std::getenv("NC_PF_H16") || std::atoi(std::getenv("NC_PF_H16")) != 0;
    const bool pf_wy = !std::getenv("NC_PF_WY") || std::atoi(std::getenv("NC_PF_WY")) != 0;
    const bool pf_rech = !std::getenv("NC_PF_RECH") || std::atoi(std::getenv("NC_PF_RECH")) != 0;
    const bool pf_ffh16 = !std::getenv("NC_PF_FFH16") || std::atoi(std::getenv("NC_PF_FFH16")) != 0;
    bool use_bf16_moe = false;   // the H buffer must fit the bf16 kernel if any layer uses it
    for (int il = 0; il < N_LAYER; ++il) if (ffn_of(il) == FFN_MOE && !pf_s8(il)) use_bf16_moe = true;
    size_t max_mproj = 0;
    for (const Layer& L : c.L) if (L.mix == MIX_MQA) max_mproj = std::max(max_mproj, (size_t) L.mproj_rows);
    p.S = get((float*) nullptr, T * 3 * N_EMBD);
    p.c32 = get((float*) nullptr, T * N_EMBD); p.c16 = get((__half*) nullptr, T * N_EMBD);
    // Routing, mixer, MoE, exchange, FFN use these regions sequentially on
    // c.st. Neither the expert staging stream nor the exchange reads past it.
    p.s16 = p.c16;
    // H is also the MTP concatenation (eh16 = T*6144 half on card 0). Its last read precedes MTP projection.
    const size_t hwords = use_bf16_moe ? (size_t) p.hcap * FF_EXP / 2
                        : std::max(((size_t) p.hcap * (FF_EXP + FF_EXP / 8) + 3) / 4, (c.idx == 0 && mtp_.on) ? T * N_EMBD : (size_t) 0);
    const size_t proj_need = pf_h16 ? std::max({(T * max_proj + 1) / 2, T * max_mproj, T * XW_A, hwords})
                                    : std::max({T * max_proj, T * XW_A, hwords});
    p.proj = get((float*)nullptr, proj_need);
    p.H = reinterpret_cast<__nv_bfloat16*>(p.proj);
    p.sumA = p.proj;
    // rec (GDP) and ffh32 (FFN) live in different phases of a layer; sc32 holds [T][N_EMBD] floats for router/mtp.
    const size_t rec_w = (pf_h16 && pf_wy && pf_rech) ? (size_t) c.HL * (sizeof(RecH) / sizeof(float)) : (size_t) c.HL * GREC;
    const size_t ffh_w = pf_ffh16 ? (size_t) 0 : (size_t) std::max(c.ffn_rows, FF_SHARED);
    size_t scan = T * std::max({rec_w, ffh_w, (size_t) N_EMBD});
    if (o_.bank_hot) scan=std::max(scan,(size_t)mp_*sizeof(ValueBlock)/sizeof(float));
    p.rec = get((float*) nullptr, scan);
    p.rec_floats = scan;
    p.ffh32 = p.rec; p.sc32 = p.rec;
    p.O = get((float*) nullptr, T * (size_t) std::max(c.HL * GDP_V, qmax));
    p.g16 = get((__half*) nullptr, T * (size_t) std::max(std::max(c.ffn_rows, FF_SHARED), qmax));
    p.partA = get((float*) nullptr, T * XW_A);
    p.rlog = p.c32; p.ids = get((int*) nullptr, T * N_USED); p.wts = get((float*) nullptr, T * N_USED);
    p.latent = get((float*) nullptr, T * LATENT);
    p.iq = get((float*) nullptr, T * IDX_H * IDX_D); p.iw = get((float*) nullptr, T * IDX_H); p.ikn = get((float*) nullptr, T * IDX_D);
    p.tok = get((int*) nullptr, T);
    p.isc = get((float*) nullptr, (size_t) 8 << 20); p.isel = get((int*) nullptr, (size_t) p.R * IDX_TOPK);
    const int nch = IDX_TOPK / ATT_CH;
    p.pm = get((float*) nullptr, (size_t) p.R * nch * MQA_H); p.pl = get((float*) nullptr, (size_t) p.R * nch * MQA_H);
    p.po = get((float*) nullptr, (size_t) p.R * nch * MQA_H * MQA_D);
    p.plist = get((int*) nullptr, T * N_USED); p.cnt = get((int*) nullptr, N_EXPERT); p.cur = get((int*) nullptr, N_EXPERT);
    p.off = get((int*) nullptr, N_EXPERT);
    p.stage = get((uint8_t*) nullptr, (size_t) p.scap * max_units_ * UNIT);
    p.tiles = get((MoeTile*) nullptr, (size_t) pf_tiles_cap(p.T));
    p.hist_new = get((float*) nullptr, (size_t) 3 * c.HL * GDP_NCH);
    {   // the largest dense matrix on this card, dequantized per GEMM
        size_t mx = 0;
        for (const Layer& L : c.L) {
            for (const Mat* m : {&L.gproj, &L.gwo, &L.mproj, &L.iqb, &L.mwo, &L.up, &L.down, &L.lat_down, &L.sh_up, &L.sh_down, &L.lat_up})
                mx = std::max(mx, m->rows * (size_t) m->ld);
        }
        if (c.idx == 0) mx = std::max(mx, mtp_.eh.rows * (size_t) mtp_.eh.ld);
        p.w16 = get((__half*) nullptr, mx); p.w16_n = mx;
    }
    p.blas_ws = get((uint8_t*) nullptr, (size_t) 32 << 20);
    if (base) { CKB(cublasSetWorkspace(p.blas, p.blas_ws, (size_t) 32 << 20)); p.on = true; }
    return off;
}

int Engine::pf_low(Card& c, int T) {
    const int was = c.pf.T; const Pf keep = c.pf;
    c.pf.T = T;
    const size_t n = pf_layout(c, c.pf.max_proj, nullptr), step = (size_t) max_units_ * UNIT;
    c.pf = keep; c.pf.T = was;
    return c.n_slots - (int) ((n + step - 1) / step) * max_units_;
}
void Engine::pf_fit(int T) {
    static const bool fit = !std::getenv("NC_PF_FIT") || std::atoi(std::getenv("NC_PF_FIT")) != 0;
    int t = o_.pf_T;
    if (fit) for (int k : {1024, 2048, 3072, 4096, 6144, 8192, 10496, 12288, 16384}) if (k >= T && k < t) { t = k; break; }
    for (auto& c : cards_) {
        Pf& p = c.pf;
        int low = p.low;
        if (p.T != t && (!pf_dirty_ || t > p.T)) {   // between two chunks of a prompt the scratch only grows: what it took is overwritten
            const int l = t == o_.pf_T ? p.borrow0 : pf_low(c, t);
            p.T = t;
            CK(cudaSetDevice(c.dev));
            pf_layout(c, p.max_proj, c.pool + (size_t) l * UNIT);
            low = l;
        } else if (!pf_dirty_) low = t == o_.pf_T ? p.borrow0 : pf_low(c, t);
        if (pf_dirty_) low = std::min(low, p.low);
        if (low != p.low) { p.low = low; pf_tables_dirty_ = true; }
    }
}
void Engine::pf_claim() {
    if (pf_restoring_) pf_restore_poll(true);
    for (;;) {
        bool any = false;
        for (const AdJob& b : ad_jobs_) if (b.vs >= cards_[(size_t) b.g].pf.borrow0) any = true;
        if (!any) return;
        adapt(true);
    }
}

// the prompt's streamed-expert lists and ownership tables (again after the adaptive cache moved experts)
void Engine::pf_tables() {
    std::vector<int> w((size_t) G_, 1);
    if (G_ == 3) w = {2, 2, 1};
    if (const char* s = std::getenv("NC_PF_SPLIT")) { std::string t(s); for (char& ch : t) if (ch == ':' || ch == ';') ch = ','; std::vector<int> v = parse_ints(t); if ((int) v.size() == G_) w = v; }
    std::vector<int> pat;
    for (int g = 0; g < G_; ++g) for (int k = 0; k < w[(size_t) g]; ++k) pat.push_back(g);
    std::vector<size_t> nh((size_t) G_, 0), ub((size_t) G_, 0);
    size_t nb = 0;
    for (int il = 0; il < N_LAYER; ++il) {
        if (ffn_of(il) != FFN_MOE) continue;
        const Layer& L0 = cards_[0].L[(size_t) il];
        std::vector<std::pair<int, const uint8_t*>> st;
        for (int e = 0; e < N_EXPERT; ++e) if (L0.hslot[(size_t) e] >= 0) st.push_back({e, hpool_ + (size_t) L0.hslot[(size_t) e] * UNIT});
        for (auto& c : cards_) {
            const Layer& L = c.L[(size_t) il];
            for (int e = 0; e < N_EXPERT; ++e) {
                const int sl = L.slot_h[(size_t) e];
                if (pf_taken(c, il, sl)) { st.push_back({e, hpool_ + (size_t) bc_[(size_t) il * N_EXPERT + (size_t) e] * UNIT}); ++nb; }
            }
        }
        for (auto& c : cards_) { c.L[(size_t) il].pf_host.clear(); c.L[(size_t) il].pf_src.clear(); }
        for (size_t k = 0; k < st.size(); ++k) {
            const int g = pat[k % pat.size()];
            cards_[(size_t) g].L[(size_t) il].pf_host.push_back(st[k].first);
            cards_[(size_t) g].L[(size_t) il].pf_src.push_back(st[k].second);
            ++nh[(size_t) g]; ub[(size_t) g] += (size_t) xs_[il].lay.bytes();
        }
        for (auto& c : cards_) {
            Layer& L = c.L[(size_t) il];
            std::vector<int> own((size_t) N_EXPERT, -1);
            for (int e = 0; e < N_EXPERT; ++e) if (L.slot_h[(size_t) e] >= 0 && !pf_taken(c, il, L.slot_h[(size_t) e])) own[(size_t) e] = L.slot_h[(size_t) e];
            for (int e : L.pf_host) own[(size_t) e] = -2;
            CK(cudaSetDevice(c.dev));
            if (!L.pf_own) L.pf_own = c.alloc<int>(N_EXPERT);
            CK(cudaMemcpy(L.pf_own, own.data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice));
        }
    }
    static bool told = false;
    if (!told) {
    told = true;
    std::fprintf(stderr, "INFO prompts: %zu experts in borrowed slots stream with the host ones\n", nb);
    for (int g = 0; g < G_; ++g) std::fprintf(stderr, "INFO prompts: card %d streams %zu experts (%.1f GiB per prompt chunk)\n", g, nh[(size_t) g],
                                              (double) ub[(size_t) g] / (1 << 30));
    }
    pf_tables_dirty_ = false;
}

// The experts a prompt streams, per MoE layer: the host ones plus the ones in the borrowed (cold tail) slots of every
// card's pool, whose pinned copies also restore those slots afterwards.  Dealt to the cards by link speed
// (NC_PF_SPLIT, default 2,2,1 on 3 cards: the third card sits on a x8 link).  Each card's ownership table: slot >= 0
// a resident VRAM expert, -2 a streamed expert dealt to it, -1 another card's.
void Engine::pf_assign() {
    for (auto& c : cards_) {   // pinned copies of the borrowed slots
        Pf& p = c.pf;
        const size_t K = (size_t) (c.n_slots - p.borrow0);
        if (K == 0) continue;
        CK(cudaSetDevice(c.dev));
        p.bpool = hpool_ + (size_t) p.bbase * UNIT;
        CK(cudaMemcpy(p.bpool, c.pool + (size_t) p.borrow0 * UNIT, K * (size_t) UNIT, cudaMemcpyDeviceToHost));
        {   // the link's speed, on the same bytes on their way back
            const size_t nb = std::min(K * (size_t) UNIT, (size_t) 256 << 20);
            const double a = now_s();
            CK(cudaMemcpy(c.pool + (size_t) p.borrow0 * UNIT, p.bpool, nb, cudaMemcpyHostToDevice));
            pc_bw_[c.idx] = (double) nb / (now_s() - a);
        }
        CK(cudaStreamCreateWithFlags(&p.rst, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&p.rev, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&p.rev0, cudaEventDisableTiming));
    }
    bc_.assign((size_t) N_LAYER * N_EXPERT, -1);
    for (int il = 0; il < N_LAYER; ++il) if (ffn_of(il) == FFN_MOE) for (const auto& c : cards_) for (int e = 0; e < N_EXPERT; ++e) {
        const int sl = c.L[(size_t) il].slot_h[(size_t) e];
        if (sl >= c.pf.borrow0) bc_[(size_t) il * N_EXPERT + (size_t) e] = c.pf.bbase + (sl - c.pf.borrow0);
    }
    pf_tables();
    pc_on_ = !(std::getenv("NC_PF_CPU") && std::atoi(std::getenv("NC_PF_CPU")) == 0);
    pc_min_.assign(28, 0.f);
    for (int g = 0; g < G_; ++g) std::fprintf(stderr, "INFO prompts: card %d takes %.1f GB/s from RAM\n", g, pc_bw_[g] / 1e9);
    // the prompt exchange (fp16): 2 slots x (cards' partials + the sums) x pf_T rows, flags f1 / f2 per slot and card
    pxcap_ = (size_t) o_.pf_T * XW_A;
    CK(cudaSetDevice(cards_[0].dev));
    CK(cudaHostAlloc((void**) &pxh_, sizeof(__half) * 2 * (MAX_CARDS + 1) * pxcap_, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &pxflag_, sizeof(uint32_t) * 2 * 2 * MAX_CARDS, cudaHostAllocMapped | cudaHostAllocPortable));
    if (const char* e = std::getenv("NC_PF_XCPU")) xcpu_ = std::atoi(e) != 0;
    if (const char* e = std::getenv("NC_PF_XQ8")) xq8_ = std::atoi(e) != 0;
    xdma_ = true;   // the copy engines move the partials both ways at once (NC_PF_XDMA=0: the older host-sum exchange)
    if (const char* e = std::getenv("NC_PF_XDMA")) xdma_ = std::atoi(e) != 0;
    if (xdma_) { xcpu_ = false; xq8_ = false; }
    if (const char* e = std::getenv("NC_PF_XROWS")) xrows_ = std::max(16, std::atoi(e));
    if (const char* e = std::getenv("NC_PF_XNP")) xper_ = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("NC_PF_XNG")) xng_ = std::max(1, std::atoi(e));
    if ((o_.pf_T + xrows_ - 1) / xrows_ > XBLK_MAX) xrows_ = (o_.pf_T + XBLK_MAX - 1) / XBLK_MAX;
    CK(cudaHostAlloc((void**) &xpf_, sizeof(uint32_t) * 2 * (MAX_CARDS + 1) * XBLK_MAX, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(xpf_, 0, sizeof(uint32_t) * 2 * (MAX_CARDS + 1) * XBLK_MAX);
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        c.pf.xcnt = c.alloc<unsigned>(XBLK_MAX);
        CK(cudaMemset(c.pf.xcnt, 0, sizeof(unsigned) * XBLK_MAX));
    }
    if (xdma_) std::fprintf(stderr, "INFO prompt exchange: DMA copy-engine duplex (fp16), %d-row blocks\n", xrows_);
    else if (xcpu_) std::fprintf(stderr, "INFO prompt exchange: host sums (%s), %d-row blocks, %d put + %d gather CTAs\n", xq8_ ? "Q8_0" : "fp16", xrows_, xper_, xng_);
    std::memset(pxflag_, 0, sizeof(uint32_t) * 2 * 2 * MAX_CARDS);
    // reduce slices by weight (NC_PF_XSPLIT; default on 3 cards 1,1,0: the x8 card only reads the sums)
    xw_.assign((size_t) G_, 1);
    if (G_ == 3) xw_ = {1, 1, 0};
    if (const char* e = std::getenv("NC_PF_XSPLIT")) { std::vector<int> v = parse_ints(e); if ((int) v.size() == G_) xw_ = v; }
}

// column slice [c0, c1) of card g for a row width W (multiples of 8)
static void xslice(const std::vector<int>& w, int g, int W, int& c0, int& c1) {
    int tot = 0, pre = 0;
    for (size_t i = 0; i < w.size(); ++i) { tot += w[i]; if ((int) i < g) pre += w[i]; }
    const int n8 = W / 8;
    c0 = (int) ((long) n8 * pre / tot) * 8;
    c1 = (int) ((long) n8 * (pre + w[(size_t) g]) / tot) * 8;
}

// the same product with 8-bit activations on the int8 tensor cores; false: this shape is left to cuBLAS
template <class OUT>
static bool q8gemm(Card& c, const Mat& W, const __half* X, int ldx, OUT* Y, int ldy, int N, int K, int T, bool acc) {
    const int lt = (T + 127) & ~127, ln = W.pk.n ? (N + 127) & ~127 : W.gl;
    const size_t nq = ((size_t) T * K + 255) & ~(size_t) 255, nx = (nq + (size_t) lt * (K / 128) * sizeof(float) + 255) & ~(size_t) 255;
    const size_t nw = W.pk.n ? ((size_t) W.rows * K + 255) & ~(size_t) 255 : 0, need = nx + nw + (W.pk.n ? (size_t) ln * (K / 128) * sizeof(__half) : 0);
    if ((!W.g && !(W.pk.n && dense_s8())) || K % 128 || N % 2 || T < 64 || need > c.pf.w16_n * sizeof(__half)) return false;
    static bool set[MAX_CARDS] = {};
    if (!set[c.idx]) {
        CK(cudaFuncSetAttribute(k_q8_gemm_i8<OUT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) QG_SMEM));
        CK(cudaFuncSetAttribute(k_q8_gemm_i8<OUT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) QG_SMEM));
        set[c.idx] = true;
    }
    int8_t* xq = reinterpret_cast<int8_t*>(c.pf.w16); float* xd = reinterpret_cast<float*>(xq + nq);
    k_pf_quant_i8<<<(unsigned) (((size_t) T * (K / 128) + 7) / 8), 256, 0, c.st>>>(X, ldx, xq, xd, K, T, lt);
    const int8_t* wq = W.q; const __half* wg = W.g;
    if (W.pk.n) {   // packed: unpacked for this product
        int8_t* uq = xq + nx; __half* ug = reinterpret_cast<__half*>(uq + nw);
        for (int g = 0; g < W.pk.n && W.pk.s[g].r0 < N; ++g) {
            DSeg sg = W.pk.s[g]; sg.r1 = std::min(sg.r1, N);
            k_dense_unpack<false><<<(unsigned) (((size_t) (sg.r1 - sg.r0) * (K / 128) + 7) / 8), 256, 0, c.st>>>(sg, K, uq, ug, ln, nullptr);
        }
        wq = uq; wg = ug;
    }
    const unsigned nb = (unsigned) ((T + 127) / 128) * (unsigned) ((N + 127) / 128);
    if (acc) k_q8_gemm_i8<OUT, true><<<nb, 256, QG_SMEM, c.st>>>(wq, wg, ln, N, K, xq, xd, lt, T, Y, ldy);
    else     k_q8_gemm_i8<OUT, false><<<nb, 256, QG_SMEM, c.st>>>(wq, wg, ln, N, K, xq, xd, lt, T, Y, ldy);
    return true;
}
static void dense_h16(Card& c, const Mat& W, int N, int K) {   // the first N rows as fp16 in w16
    if (!W.pk.n) { const size_t n8 = (size_t) N * K / 8; k_q8_deq<<<(unsigned) ((n8 + 255) / 256), 256, 0, c.st>>>(W.q, W.d, c.pf.w16, n8); return; }
    for (int g = 0; g < W.pk.n && W.pk.s[g].r0 < N; ++g) {
        DSeg sg = W.pk.s[g]; sg.r1 = std::min(sg.r1, N);
        k_dense_unpack<true><<<(unsigned) (((size_t) (sg.r1 - sg.r0) * (K / 128) + 7) / 8), 256, 0, c.st>>>(sg, K, nullptr, nullptr, 0, c.pf.w16);
    }
}
// Y[t][n] (+)= sum_k W[n][k] X[t][k], W a Q8_0 matrix (rows 0..N), X fp16, Y fp32 (or fp16 if y_h16=true)
void Engine::hgemm(Card& c, const Mat& W, const __half* X, int ldx, float* Y, int ldy, int N, int K, int T, bool acc) {
    if (!W.q && !W.pk.n) throw std::runtime_error("prompt path needs Q8_0 dense weights (--dense q8)");
    if ((size_t) N > W.rows || K != W.ld) throw std::runtime_error("hgemm shape");
    if (q8gemm(c, W, X, ldx, Y, ldy, N, K, T, acc)) return;
    dense_h16(c, W, N, K);
    const float al = 1.f, be = acc ? 1.f : 0.f;
    CKB(cublasGemmEx(c.pf.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, c.pf.w16, CUDA_R_16F, K, X, CUDA_R_16F, ldx, &be, Y,
                     CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
static void hgemm_h16(Card& c, const Mat& W, const __half* X, int ldx, __half* Y, int ldy, int N, int K, int T, bool acc) {
    if (!W.q && !W.pk.n) throw std::runtime_error("prompt path needs Q8_0 dense weights (--dense q8)");
    if ((size_t) N > W.rows || K != W.ld) throw std::runtime_error("hgemm_h16 shape");
    if (q8gemm(c, W, X, ldx, Y, ldy, N, K, T, acc)) return;
    dense_h16(c, W, N, K);
    const float al = 1.f, be = acc ? 1.f : 0.f;
    CKB(cublasGemmEx(c.pf.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, c.pf.w16, CUDA_R_16F, K, X, CUDA_R_16F, ldx, &be, Y,
                     CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// fp16 weights (FP16 router): Y[t][n] = sum_k W[n][k] X[t][k], W fp16, X fp16, Y fp32
void Engine::hgemm_f16(Card& c, const __half* W, int N, int K, const __half* X, int ldx, float* Y, int ldy, int T) {
    const float al = 1.f, be = 0.f;
    CKB(cublasGemmEx(c.pf.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_16F, K, X, CUDA_R_16F, ldx, &be, Y,
                     CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// fp32 weights (router fallback, indexer head weights): Y[t][n] = sum_k W[n][k] X[t][k]
void Engine::sgemm(Card& c, const float* W, int N, int K, const float* X, int ldx, float* Y, int ldy, int T) {
    const float al = 1.f, be = 0.f;
    static const bool use_tf32 = std::getenv("NC_PF_TF32") != nullptr && std::atoi(std::getenv("NC_PF_TF32")) != 0;
    if (use_tf32) {
        CKB(cublasGemmEx(c.pf.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_32F, K, X, CUDA_R_32F, ldx, &be, Y,
                         CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }
    CKB(cublasSgemm(c.pf.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, K, X, ldx, &be, Y, ldy));
}

// the host side of one pipelined exchange: each block of rows, once every card put it, summed into SUM (all CPU workers)
void Engine::xrun(const XJob& j) {
    static const bool xsync = std::getenv("NC_PF_XSYNC") && std::atoi(std::getenv("NC_PF_XSYNC")) != 0;
    uint32_t* fb = xpf_ + (size_t) j.slot * (MAX_CARDS + 1) * XBLK_MAX;
    const size_t cap_bytes = pxcap_ * sizeof(__half);
    const uint8_t* Pb = reinterpret_cast<const uint8_t*>(pxh_) + (size_t) j.slot * (MAX_CARDS + 1) * cap_bytes;
    uint8_t* Sb = const_cast<uint8_t*>(Pb) + (size_t) MAX_CARDS * cap_bytes;
    const size_t rb_q8 = (size_t) (j.W >> 8) * 272;
    const int nthr = cpu_->threads();
    if (xsync && !xq8_) {
        std::atomic<int> ready{-1}, done_cnt{0}, bgen{0};
        const uint16_t* P = reinterpret_cast<const uint16_t*>(Pb);
        uint16_t* S = reinterpret_cast<uint16_t*>(Sb);
        const std::function<void(int)> f = [&](int id) {
            for (int b = 0; b < j.nblk; ++b) {
                if (id == 0) {
                    for (int g = 0; g < G_; ++g) {
                        const volatile uint32_t* fl = fb + (size_t) g * XBLK_MAX + b;
                        while (*fl != j.ep) { if (cpu_quit_.load(std::memory_order_relaxed)) { ready.store(1 << 20, std::memory_order_release); return; } _mm_pause(); }
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    ready.store(b, std::memory_order_release);
                } else {
                    while (ready.load(std::memory_order_acquire) < b) { if (cpu_quit_.load(std::memory_order_relaxed)) return; _mm_pause(); }
                    if (ready.load(std::memory_order_acquire) >= (1 << 19)) return;
                }
                const size_t r0 = (size_t) b * j.rows, r1 = std::min((size_t) j.T, r0 + (size_t) j.rows);
                const size_t n16 = ((r1 - r0) * j.W) >> 4;
                const size_t i0 = (n16 * (size_t) id / (size_t) nthr) << 4;
                const size_t i1 = (n16 * (size_t) (id + 1) / (size_t) nthr) << 4;
                if (i1 > i0) {
                    const uint16_t* part[MAX_CARDS];
                    for (int g = 0; g < G_; ++g) part[g] = P + (size_t) g * pxcap_ + r0 * j.W + i0;
                    xreduce_rows(part, G_, S + r0 * j.W + i0, i1 - i0);
                }
                const int gen = bgen.load(std::memory_order_acquire);
                if (done_cnt.fetch_add(1, std::memory_order_acq_rel) == nthr - 1) {
                    std::atomic_thread_fence(std::memory_order_release);
                    _mm_sfence();
                    *(volatile uint32_t*) (fb + (size_t) MAX_CARDS * XBLK_MAX + b) = j.ep;
                    done_cnt.store(0, std::memory_order_relaxed);
                    bgen.fetch_add(1, std::memory_order_release);
                } else {
                    while (bgen.load(std::memory_order_acquire) == gen) { if (cpu_quit_.load(std::memory_order_relaxed)) return; _mm_pause(); }
                }
            }
        };
        cpu_->run_fn(f);
        return;
    }
    std::atomic<int> next{0};
    const std::function<void(int)> f = [&](int) {
        for (;;) {
            const int b = next.fetch_add(1);
            if (b >= j.nblk) return;
            for (int g = 0; g < G_; ++g) {
                const volatile uint32_t* fl = fb + (size_t) g * XBLK_MAX + b;
                while (*fl != j.ep) { if (cpu_quit_.load(std::memory_order_relaxed)) return; _mm_pause(); }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const size_t r0 = (size_t) b * j.rows, r1 = std::min((size_t) j.T, r0 + (size_t) j.rows);
            if (xq8_) {
                const uint8_t* part[MAX_CARDS];
                for (int g = 0; g < G_; ++g) part[g] = Pb + (size_t) g * cap_bytes + r0 * rb_q8;
                xreduce_rows_q8(part, G_, Sb + r0 * rb_q8, r1 - r0, j.W, rb_q8);
            } else {
                const uint16_t* P = reinterpret_cast<const uint16_t*>(Pb);
                uint16_t* S = reinterpret_cast<uint16_t*>(Sb);
                const uint16_t* part[MAX_CARDS];
                for (int g = 0; g < G_; ++g) part[g] = P + (size_t) g * pxcap_ + r0 * j.W;
                xreduce_rows(part, G_, S + r0 * j.W, (r1 - r0) * j.W);
            }
            std::atomic_thread_fence(std::memory_order_release);
            _mm_sfence();
            *(volatile uint32_t*) (fb + (size_t) MAX_CARDS * XBLK_MAX + b) = j.ep;
        }
    };
    cpu_->run_fn(f);
}

void Engine::pf_exchange(int T, int W, bool A) {
    const uint32_t ep = ++pepoch_;
    const int slot = (int) (ep & 1);
    const int ld = A ? XW_A : N_EMBD;   // partB / sumB alias partA / sumA with row stride 3072
    if (xdma_ && G_ == 1) {   // one card: its partials are the sums (fp16, packed rows of W)
        Card& c = cards_[0];
        CK(cudaSetDevice(c.dev));
        const size_t n8 = (size_t) T * (W >> 3);
        k_f2h_pack8<<<(unsigned) ((n8 + 255) / 256), 256, 0, c.st>>>(c.pf.partA, ld, reinterpret_cast<__half*>(c.pf.sumA), W, T);
        return;
    }
    if (xdma_) {
        int rows = xrows_;
        if ((T + rows - 1) / rows > 128) rows = (T + 127) / 128;
        const int nblk = (T + rows - 1) / rows;
        __half* base = pxh_ + (size_t) slot * (MAX_CARDS + 1) * pxcap_;
        __half* sum_h = base + (size_t) MAX_CARDS * pxcap_;
        const size_t n8 = (size_t) T * (W >> 3);
        if (cards_[0].pf.xd2h_used) {
            for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaEventSynchronize(c.pf.xh2d[slot])); }
        }
        // Pack partA (fp32, ld) -> p.g16 (packed fp16, W), wait on xd/xh, then issue all D2H blocks!
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            Pf& p = c.pf;
            k_f2h_pack8<<<(unsigned) ((n8 + 255) / 256), 256, 0, c.st>>>(p.partA, ld, p.g16, W, T);
            CK(cudaEventRecord(p.xpack[slot], c.st));
            CK(cudaStreamWaitEvent(p.xd, p.xpack[slot], 0));
            CK(cudaStreamWaitEvent(p.xh, p.xpack[slot], 0));
            __half* Ph = base + (size_t) c.idx * pxcap_;
            for (int b = 0; b < nblk; ++b) {
                const size_t r0 = (size_t) b * rows, r1 = std::min((size_t) T, r0 + (size_t) rows);
                const size_t off = r0 * W, nb = (r1 - r0) * W * sizeof(__half);
                CK(cudaMemcpyAsync(Ph + off, p.g16 + off, nb, cudaMemcpyDeviceToHost, p.xd));
                CK(cudaEventRecord(p.xd2h[slot][b], p.xd));
            }
        }
        // Pipeline: as each block finishes D2H on all cards, CPU reduces in L3 and immediately issues H2D into p.sumA (__half*)!
        static const bool xdma_onecall = !std::getenv("NC_PF_XDMA_ONECALL") || std::atoi(std::getenv("NC_PF_XDMA_ONECALL")) != 0;
        const int nthr = cpu_->threads();
        const uint16_t* P16 = reinterpret_cast<const uint16_t*>(base);
        uint16_t* S16 = reinterpret_cast<uint16_t*>(sum_h);
        if (xdma_onecall) {
            std::atomic<int> ready{-1}, done_cnt{0}, bgen{0};
            const std::function<void(int)> f = [&](int id) {
                for (int b = 0; b < nblk; ++b) {
                    if (id == 0) {
                        for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaEventSynchronize(c.pf.xd2h[slot][b])); }
                        ready.store(b, std::memory_order_release);
                    } else {
                        while (ready.load(std::memory_order_acquire) < b) { _mm_pause(); }
                    }
                    const size_t r0 = (size_t) b * rows, r1 = std::min((size_t) T, r0 + (size_t) rows);
                    const size_t off = r0 * W, cnt = (r1 - r0) * W;
                    const size_t n16 = cnt >> 4;
                    const size_t i0 = (n16 * (size_t) id / (size_t) nthr) << 4;
                    const size_t i1 = (n16 * (size_t) (id + 1) / (size_t) nthr) << 4;
                    if (i1 > i0) {
                        const uint16_t* part[MAX_CARDS];
                        for (int g = 0; g < G_; ++g) part[g] = P16 + (size_t) g * pxcap_ + off + i0;
                        xreduce_rows(part, G_, S16 + off + i0, i1 - i0);
                    }
                    const int gen = bgen.load(std::memory_order_acquire);
                    if (done_cnt.fetch_add(1, std::memory_order_acq_rel) == nthr - 1) {
                        done_cnt.store(0, std::memory_order_relaxed);
                        bgen.fetch_add(1, std::memory_order_release);
                    } else {
                        while (bgen.load(std::memory_order_acquire) == gen) { _mm_pause(); }
                    }
                    if (id == 0) {
                        const size_t nb = cnt * sizeof(__half);
                        for (auto& c : cards_) {
                            CK(cudaSetDevice(c.dev));
                            CK(cudaMemcpyAsync(reinterpret_cast<__half*>(c.pf.sumA) + off, sum_h + off, nb, cudaMemcpyHostToDevice, c.pf.xh));
                        }
                    }
                }
            };
            cpu_->run_fn(f);
        } else {
            for (int b = 0; b < nblk; ++b) {
                for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaEventSynchronize(c.pf.xd2h[slot][b])); }
                const size_t r0 = (size_t) b * rows, r1 = std::min((size_t) T, r0 + (size_t) rows);
                const size_t off = r0 * W, cnt = (r1 - r0) * W;
                const size_t n16 = cnt >> 4;
                const std::function<void(int)> f = [&](int id) {
                    const size_t i0 = (n16 * (size_t) id / (size_t) nthr) << 4;
                    const size_t i1 = (n16 * (size_t) (id + 1) / (size_t) nthr) << 4;
                    if (i1 <= i0) return;
                    const uint16_t* part[MAX_CARDS];
                    for (int g = 0; g < G_; ++g) part[g] = P16 + (size_t) g * pxcap_ + off + i0;
                    xreduce_rows(part, G_, S16 + off + i0, i1 - i0);
                };
                cpu_->run_fn(f);
                const size_t nb = cnt * sizeof(__half);
                for (auto& c : cards_) {
                    CK(cudaSetDevice(c.dev));
                    CK(cudaMemcpyAsync(reinterpret_cast<__half*>(c.pf.sumA) + off, sum_h + off, nb, cudaMemcpyHostToDevice, c.pf.xh));
                }
            }
        }
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            CK(cudaEventRecord(c.pf.xh2d[slot], c.pf.xh));
            CK(cudaStreamWaitEvent(c.st, c.pf.xh2d[slot], 0));
        }
        cards_[0].pf.xd2h_used = true;
        return;
    }
    if (xcpu_) {
        const int nblk = (T + xrows_ - 1) / xrows_;
        while (xq_head_.load(std::memory_order_acquire) - xq_tail_.load(std::memory_order_acquire) >= (uint32_t) XQN - 1) _mm_pause();
        const uint32_t h = xq_head_.load(std::memory_order_relaxed);
        xq_[h % XQN] = XJob{ep, W, T, slot, nblk, xrows_};
        xq_head_.store(h + 1, std::memory_order_release);
        uint32_t* fb = xpf_ + (size_t) slot * (MAX_CARDS + 1) * XBLK_MAX;
        if (xq8_) {
            const size_t cap_bytes = pxcap_ * sizeof(__half);
            uint8_t* base = reinterpret_cast<uint8_t*>(pxh_) + (size_t) slot * (MAX_CARDS + 1) * cap_bytes;
            const int rb_q8 = (W >> 8) * 272;
            for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                XPipeQ8 x;
                x.P = base + (size_t) c.idx * cap_bytes;
                x.SUM = base + (size_t) MAX_CARDS * cap_bytes;
                x.putf = fb + (size_t) c.idx * XBLK_MAX;
                x.sumf = fb + (size_t) MAX_CARDS * XBLK_MAX;
                x.cnt = c.pf.xcnt;
                k_xp_pipe_q8<<<(unsigned) (xper_ + xng_), 256, 0, c.st>>>(x, c.pf.partA, ld, c.pf.sumA, ld, W, rb_q8, T, xrows_, nblk, xper_, ep);
            }
            return;
        }
        __half* base = pxh_ + (size_t) slot * (MAX_CARDS + 1) * pxcap_;
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            XPipe x;
            x.P = base + (size_t) c.idx * pxcap_;
            x.SUM = base + (size_t) MAX_CARDS * pxcap_;
            x.putf = fb + (size_t) c.idx * XBLK_MAX;
            x.sumf = fb + (size_t) MAX_CARDS * XBLK_MAX;
            x.cnt = c.pf.xcnt;
            k_xp_pipe<<<(unsigned) (xper_ + xng_), 256, 0, c.st>>>(x, c.pf.partA, ld, c.pf.sumA, ld, W, T, xrows_, nblk, xper_, ep);
        }
        return;
    }
    XchgH X;
    X.P = pxh_ + (size_t) slot * (MAX_CARDS + 1) * pxcap_;
    X.SUM = X.P + (size_t) MAX_CARDS * pxcap_;
    X.f1 = pxflag_ + slot * 2 * MAX_CARDS;
    X.f2 = X.f1 + MAX_CARDS;
    unsigned owners = 0;
    for (int g = 0; g < G_; ++g) { int c0, c1; xslice(xw_, g, W, c0, c1); if (c1 > c0) owners |= 1u << g; }
    const unsigned nb = (unsigned) std::min<size_t>(((size_t) T * W / 8 + 255) / 256, 224);
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        k_xp_put<<<nb, 256, 0, c.st>>>(X.P + (size_t) c.idx * pxcap_, c.pf.partA, ld, W, T);
        k_x_flag<<<1, 1, 0, c.st>>>(X.f1 + c.idx, ep);
    }
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        int c0, c1; xslice(xw_, c.idx, W, c0, c1);
        if (c1 > c0) {
            k_xp_reduce<<<nb, 256, 0, c.st>>>(X, pxcap_, G_, c.idx, c.pf.partA, ld, c.pf.sumA, ld, W, T, c0, c1, ep);
            k_x_flag<<<1, 1, 0, c.st>>>(X.f2 + c.idx, ep);
        }
        k_xp_gather<<<nb, 256, 0, c.st>>>(X, G_, c.idx, owners, c.pf.sumA, ld, W, T, c0, c1, ep);
    }
}

void Engine::prefill(const int* tok, int T, int pos0) {
    if (pf_T() == 0 || T < 1 || T > pf_T()) throw std::runtime_error("prefill T");
    pf_claim();   // the scratch takes the borrowed slots again
    pf_fit(T);
    if (pf_tables_dirty_) pf_tables();
    if (pos0 + T > o_.ctx) throw std::runtime_error("context full");
    sync_pt();
    const int sl = pf_slot_ >= 0 ? pf_slot_ : 0;
    if (pf_slot_ >= 0 && S_ == 1) throw std::runtime_error("prefill slot without --parallel");
    if (const char* xb = std::getenv("NC_PF_XBENCH")) {   // the exchange alone: sweep (xrows,xper,xng) or run n exchanges
        static bool done = false;
        if (!done) {
            done = true;
            if (std::getenv("NC_PF_XSWEEP")) {
                const int cfgs[][3] = {{64,48,24},{128,48,24},{256,48,24},{128,32,32},{128,64,32},{128,48,48},{64,64,32},{256,64,48},{128,80,32},{128,32,16},{64,32,32},{256,32,32}};
                const int n = std::max(1, std::atoi(xb));
                for (auto& cf : cfgs) {
                    if ((o_.pf_T + cf[0] - 1) / cf[0] > XBLK_MAX) continue;
                    xrows_ = cf[0]; xper_ = cf[1]; xng_ = cf[2];
                    double ma = 0, mb = 0;
                    for (int mode = 0; mode < 2; ++mode) {
                        for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
                        const double a = now_s();
                        for (int i = 0; i < n; ++i) pf_exchange(T, mode == 0 ? XW_A : N_EMBD, mode == 0);
                        for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
                        if (mode == 0) ma = (now_s() - a) * 1000 / n; else mb = (now_s() - a) * 1000 / n;
                    }
                    std::fprintf(stderr, "XSWEEP rows=%3d np=%2d ng=%2d (%s): A=%.2f ms  B=%.2f ms  est=%.0f ms\n",
                                 xrows_, xper_, xng_, xq8_ ? "q8" : "fp16", ma, mb, 28*ma + 12*ma*0.8 + 32*mb);
                }
            } else {
                const int n = std::max(1, std::atoi(xb));
                for (int mode = 0; mode < 2; ++mode) {
                    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
                    const double a = now_s();
                    for (int i = 0; i < n; ++i) pf_exchange(T, mode == 0 ? XW_A : N_EMBD, mode == 0);
                    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
                    std::fprintf(stderr, "XBENCH %s T=%d W=%d: %.2f ms per exchange (%s)\n", mode == 0 ? "A" : "B", T, mode == 0 ? XW_A : N_EMBD,
                                 (now_s() - a) * 1000 / n, xcpu_ ? "host sums" : "card sums");
                }
                if (G_ >= 3 && std::getenv("NC_PF_DMA_BENCH")) {
                    Card& c = cards_[G_ - 1];
                    CK(cudaSetDevice(c.dev));
                    const size_t nb = (size_t) T * XW_A * sizeof(__half);
                    void* h1 = nullptr; void* h2 = nullptr;
                    CK(cudaHostAlloc(&h1, nb, cudaHostAllocDefault));
                    CK(cudaHostAlloc(&h2, nb, cudaHostAllocDefault));
                    cudaStream_t sd, sh; CK(cudaStreamCreate(&sd)); CK(cudaStreamCreate(&sh));
                    CK(cudaMemcpyAsync(h1, c.pf.partA, nb, cudaMemcpyDeviceToHost, sd)); CK(cudaStreamSynchronize(sd));
                    CK(cudaMemcpyAsync(c.pf.partA, h2, nb, cudaMemcpyHostToDevice, sh)); CK(cudaStreamSynchronize(sh));
                    auto t0 = now_s();
                    for (int i = 0; i < n; ++i) CK(cudaMemcpyAsync(h1, c.pf.partA, nb, cudaMemcpyDeviceToHost, sd));
                    CK(cudaStreamSynchronize(sd));
                    const double d2h = (now_s() - t0) * 1000 / n;
                    t0 = now_s();
                    for (int i = 0; i < n; ++i) CK(cudaMemcpyAsync(c.pf.partA, h2, nb, cudaMemcpyHostToDevice, sh));
                    CK(cudaStreamSynchronize(sh));
                    const double h2d = (now_s() - t0) * 1000 / n;
                    t0 = now_s();
                    for (int i = 0; i < n; ++i) {
                        CK(cudaMemcpyAsync(h1, c.pf.partA, nb, cudaMemcpyDeviceToHost, sd));
                        CK(cudaMemcpyAsync(c.pf.partA, h2, nb, cudaMemcpyHostToDevice, sh));
                    }
                    CK(cudaStreamSynchronize(sd)); CK(cudaStreamSynchronize(sh));
                    const double dup = (now_s() - t0) * 1000 / n;
                    std::fprintf(stderr, "DMA card%d %.1f MiB: D2H=%.2f ms (%.2f GB/s)  H2D=%.2f ms (%.2f GB/s)  DUPLEX=%.2f ms (%.2f GB/s/dir)\n",
                                 c.idx, nb / 1048576.0, d2h, nb / 1e6 / d2h, h2d, nb / 1e6 / h2d, dup, nb / 1e6 / dup);
                    CK(cudaStreamDestroy(sd)); CK(cudaStreamDestroy(sh));
                    CK(cudaFreeHost(h1)); CK(cudaFreeHost(h2));
                }
            }
        }
    }
    const double t0 = now_s();
    static const bool prof = std::getenv("NC_PF_PROF") != nullptr;
    static const bool pev = std::getenv("NC_PF_EV") != nullptr;   // one card's kernel timeline (events, no syncs)
    static const int pev_card = std::getenv("NC_PF_EV") ? std::atoi(std::getenv("NC_PF_EV")) : 0;
    int nev = 0;
    static const bool ksync = std::getenv("NC_PF_KSYNC") != nullptr;   // debugging: sync after each routing-stage kernel
    auto pmark = [&](Card& c, const char* lab) {
        if (ksync && lab[0] == 'r' && lab[1] == '.') {
            const cudaError_t er = cudaStreamSynchronize(c.st);
            if (er != cudaSuccess) { std::fprintf(stderr, "FAULT after %s card %d: %s\n", lab, c.idx, cudaGetErrorString(er)); std::fflush(stderr); std::_Exit(3); }
        }
        if (!pev || c.idx != pev_card) return;
        if (nev >= (int) pf_evs_.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); pf_evs_.push_back(e); pf_lab_.push_back(""); }
        CK(cudaEventRecord(pf_evs_[(size_t) nev], c.st)); pf_lab_[(size_t) nev] = lab; ++nev;
    };
    if (pev) { CK(cudaSetDevice(cards_[(size_t) pev_card].dev)); pmark(cards_[(size_t) pev_card], "start"); }
    struct { long n_vram = 0, n_sent = 0, n_cpu = 0, n_waste = 0, p_vram = 0, p_sent = 0, p_cpu = 0; double t_cpu = 0, t_wait = 0; } ps;
    for (auto& c : cards_) { c.pf.ahead.clear(); c.pf.ahead_il = -1; }
    std::map<std::string, double> pt;
    auto tick = [&](const char* lab, double& last) {
        if (!prof) return;
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            const cudaError_t er = cudaStreamSynchronize(c.st);
            if (er != cudaSuccess) { std::fprintf(stderr, "FAULT in prompt step %s card %d: %s\n", lab, c.idx, cudaGetErrorString(er)); std::fflush(stderr); std::_Exit(3); }
        }
        const double t = now_s(); pt[lab] += t - last; last = t;
    };
    double tl = now_s();
    const int* xtok = vis_ids(tok, T);   // picture rows: pseudo ids -> arena rows
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        Pf& p = c.pf;
        CK(cudaMemcpyAsync(p.tok, xtok, sizeof(int) * T, cudaMemcpyHostToDevice, c.st));
        k_embed_rows<<<T, 256, 0, c.st>>>(h_tok_, p.tok, p.c32, N_EMBD, vis_arena_);
        k_streams_init<<<(T * N_EMBD + 255) / 256, 256, 0, c.st>>>(p.S, p.c32, N_EMBD, T);
    }
    tick("embed", tl);
    int mi = -1;
    static const bool old_hc_pf = std::getenv("NC_OLD_HC") != nullptr && std::atoi(std::getenv("NC_OLD_HC")) != 0;
    bool pend_w = false; int pend_ldu = N_EMBD;
    std::vector<const float*> pend_mix(cards_.size(), nullptr), pend_ww(cards_.size(), nullptr), pend_u(cards_.size(), nullptr);
    for (int il = 0; il < N_LAYER; ++il) {
        const Mixer mx = mixer_of(il);
        const Ffn ff = ffn_of(il);
        if (ff == FFN_MOE) ++mi;
        // 1. routing and the per-expert pick counts (MoE layers): the read is taken before the mixer
        //    (when pend_w is set, fuse previous layer's hc_write + moe_read + attn_read in ONE pass over S!)
        bool did_attn_read = false;
        __half* moe16_buf = nullptr;
        if (ff == FFN_MOE) {
            const bool fuse_attn = (mx != MIX_MQA);   // MIX_MQA needs p.c32 intact after sgemm(router) writes p.rlog (aliases p.c32)!
            for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                Layer& L = c.L[(size_t) il];
                Pf& p = c.pf;
                cudaStream_t s = c.st;
                float* sc32_out = L.router_h ? nullptr : p.sc32;
                if (!old_hc_pf && pend_w && fuse_attn) {
                    if (xdma_)
                        k_hc_write_read2_pf<__half><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], reinterpret_cast<const __half*>(pend_u[c.idx]), pend_ldu,
                                                                      L.hc_moe_read, L.pre_exp_norm, sc32_out, p.g16,
                                                                      L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                    else
                        k_hc_write_read2_pf<float><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                                     L.hc_moe_read, L.pre_exp_norm, sc32_out, p.g16,
                                                                     L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                    did_attn_read = true;
                } else if (!old_hc_pf && pend_w) {
                    if (xdma_)
                        k_hc_write_read_pf<__half><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], reinterpret_cast<const __half*>(pend_u[c.idx]), pend_ldu,
                                                                     L.hc_moe_read, L.pre_exp_norm, sc32_out, p.s16, N_EMBD, RMS_EPS);
                    else
                        k_hc_write_read_pf<float><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                                    L.hc_moe_read, L.pre_exp_norm, sc32_out, p.s16, N_EMBD, RMS_EPS);
                } else if (!old_hc_pf && fuse_attn) {
                    k_hc_read2_pf<<<T, 256, 0, s>>>(p.S, L.hc_moe_read, L.pre_exp_norm, sc32_out, p.g16,
                                                    L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                    did_attn_read = true;
                } else {
                    k_hc_read_pf<<<T, 256, 0, s>>>(p.S, L.hc_moe_read, L.pre_exp_norm, sc32_out, p.s16, N_EMBD, RMS_EPS);
                }
                pmark(c, "r.hc_read");
                moe16_buf = did_attn_read ? p.g16 : p.s16;   // p.s16 aliases p.c16; when fuse_attn wrote p.c16, moe16 lives in p.g16!
                if (L.router_h) hgemm_f16(c, L.router_h, N_EXPERT, N_EMBD, moe16_buf, N_EMBD, p.rlog, N_EXPERT, T);
                else            sgemm(c, L.router, N_EXPERT, N_EMBD, p.sc32, N_EMBD, p.rlog, N_EXPERT, T);
                pmark(c, "r.router");
                k_route_fast<<<T, 32, 0, s>>>(p.rlog, L.probs_b, p.ids, p.wts);
                pmark(c, "r.k_route");
                hgemm(c, L.lat_down, moe16_buf, N_EMBD, p.latent, LATENT, LATENT, N_EMBD, T, false);
                pmark(c, "r.lat_down");
                if (c.idx == 0 && pc_on_ && cpu_->prompt_ok(xs_[il].lay)) {
                    CK(cudaEventRecord(p.lrdy, s));
                    CK(cudaStreamWaitEvent(p.xd, p.lrdy, 0));
                    CK(cudaMemcpyAsync(p.h_ids, p.ids, sizeof(int) * (size_t) T * N_USED, cudaMemcpyDeviceToHost, p.xd));
                    CK(cudaMemcpyAsync(p.h_wts, p.wts, sizeof(float) * (size_t) T * N_USED, cudaMemcpyDeviceToHost, p.xd));
                    CK(cudaMemcpyAsync(p.h_lat, p.latent, sizeof(float) * (size_t) T * LATENT, cudaMemcpyDeviceToHost, p.xd));
                    CK(cudaEventRecord(p.lhost, p.xd));
                }
                CK(cudaMemsetAsync(p.cnt, 0, sizeof(int) * N_EXPERT, s));
                k_moe_count<<<(T * N_USED + 255) / 256, 256, 0, s>>>(p.ids, T * N_USED, L.pf_own, p.cnt);
                pmark(c, "r.count");
                k_copy_words_v<<<2, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(p.cnt), reinterpret_cast<volatile uint32_t*>(p.h_cnt + (size_t) mi * N_EXPERT), N_EXPERT);
                CK(cudaEventRecord(p.ev, s));
            }
            pend_w = false;
        }
        tick("route", tl);
        // 2. the mixer -> partA[:, 0..3072)
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            Layer& L = c.L[(size_t) il];
            Pf& p = c.pf;
            cudaStream_t s = c.st;
            if (mx == MIX_GDP) {
                const int HL = c.HL, CHL = HL * GDP_NCH;
                const size_t SH = (size_t) HL * GDP_D * GDP_V;
                if (!did_attn_read) {
                    if (!old_hc_pf && pend_w) {
                        if (xdma_)
                            k_hc_write_read_pf<__half><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], reinterpret_cast<const __half*>(pend_u[c.idx]), pend_ldu,
                                                                         L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                        else
                            k_hc_write_read_pf<float><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                                        L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                    } else
                        k_hc_read_pf<<<T, 256, 0, s>>>(p.S, L.hc_attn_read, L.attn_norm, nullptr, p.c16, N_EMBD, RMS_EPS);
                    pmark(c, "g.hc_read");
                }
                static const bool pf_h16 = !std::getenv("NC_PF_H16") || std::atoi(std::getenv("NC_PF_H16")) != 0;
                static const bool pf_wy = !std::getenv("NC_PF_WY") || std::atoi(std::getenv("NC_PF_WY")) != 0;
                static const bool pf_rech = !std::getenv("NC_PF_RECH") || std::atoi(std::getenv("NC_PF_RECH")) != 0;
                const bool use_rech = pf_h16 && pf_wy && pf_rech;
                const float* hist_in = pf_slot_ >= 0 ? L.sconv + (size_t) sl * 3 * CHL : L.conv_hist + (size_t) gdp_row_ * 3 * CHL;
                if (pf_h16) {
                    __half* proj_h = reinterpret_cast<__half*>(p.proj);
                    hgemm_h16(c, L.gproj, p.c16, N_EMBD, proj_h, L.gproj_rows, L.gproj_rows, N_EMBD, T, false);
                    pmark(c, "g.gproj");
                    if (use_rech)
                        k_gdp_pre_h<true><<<dim3((unsigned) ((T + 7) / 8), (unsigned) HL), 256, 0, s>>>(proj_h, L.gproj_rows, L.conv_w, hist_in, L.ssm_a, L.dt_b, HL, T, p.rec);
                    else
                        k_gdp_pre_h<false><<<dim3((unsigned) ((T + 7) / 8), (unsigned) HL), 256, 0, s>>>(proj_h, L.gproj_rows, L.conv_w, hist_in, L.ssm_a, L.dt_b, HL, T, p.rec);
                    pmark(c, "g.pre");
                    k_gdp_conv_save_h<<<(CHL + 255) / 256, 256, 0, s>>>(proj_h, L.gproj_rows, hist_in, p.hist_new, CHL, T);
                    pmark(c, "g.conv_save");
                } else {
                    hgemm(c, L.gproj, p.c16, N_EMBD, p.proj, L.gproj_rows, L.gproj_rows, N_EMBD, T, false);
                    pmark(c, "g.gproj");
                    k_gdp_pre<<<dim3((unsigned) T, (unsigned) HL), 256, 0, s>>>(p.proj, L.gproj_rows, L.conv_w, hist_in, L.ssm_a, L.dt_b, HL, p.rec);
                    pmark(c, "g.pre");
                    k_gdp_conv_save<<<(CHL + 255) / 256, 256, 0, s>>>(p.proj, L.gproj_rows, hist_in, p.hist_new, CHL, T);
                    pmark(c, "g.conv_save");
                }
                const float* st_in = pf_slot_ >= 0 ? L.sstate + (size_t) sl * SH : L.state_hist + (size_t) gdp_row_ * SH;
                if (pf_wy) {
                    const int NC = (T + WY_CH - 1) / WY_CH;
                    const int wy_sub = std::max(1, std::min(128, (int) (((size_t) p.T * XW_A * sizeof(float)) / ((size_t) HL * sizeof(WyChunk)))));
                    WyChunk* wy = reinterpret_cast<WyChunk*>(p.partA);
                    const float* cur_st = st_in;
                    static const bool pf_wy16 = !std::getenv("NC_PF_WY16") || std::atoi(std::getenv("NC_PF_WY16")) != 0;
                    for (int c0 = 0; c0 < NC; c0 += wy_sub) {
                        const int ncs = std::min(wy_sub, NC - c0);
                        if (use_rech)
                            k_wy_prep3<true><<<dim3((unsigned) ncs, (unsigned) HL), 256, 0, s>>>(p.rec, HL, T, c0, wy);
                        else
                            k_wy_prep3<false><<<dim3((unsigned) ncs, (unsigned) HL), 256, 0, s>>>(p.rec, HL, T, c0, wy);
                        if (pf_wy16)
                            k_wy_scan3_v16<<<(unsigned) (HL * 4), 128, 0, s>>>(wy, HL, T, c0, ncs, cur_st, L.state_hist, p.O);
                        else
                            k_wy_scan3<<<(unsigned) (HL * 2), 256, 0, s>>>(wy, HL, T, c0, ncs, cur_st, L.state_hist, p.O);
                        cur_st = L.state_hist;
                    }
                } else {
                    k_gdp_scan<<<(unsigned) (HL * GDP_V / 8), 256, 0, s>>>(p.rec, HL, T, st_in, L.state_hist, p.O);
                }
                pmark(c, "g.scan");
                if (pf_slot_ >= 0) {   // the slot's committed state
                    CK(cudaMemcpyAsync(L.sstate + (size_t) sl * SH, L.state_hist, sizeof(float) * SH, cudaMemcpyDeviceToDevice, s));
                    CK(cudaMemcpyAsync(L.sconv + (size_t) sl * 3 * CHL, p.hist_new, sizeof(float) * 3 * CHL, cudaMemcpyDeviceToDevice, s));
                } else
                CK(cudaMemcpyAsync(L.conv_hist, p.hist_new, sizeof(float) * 3 * CHL, cudaMemcpyDeviceToDevice, s));
                if (pf_h16)
                    k_gdp_post_h<<<dim3((unsigned) T, (unsigned) (HL + 7) / 8), 512, 0, s>>>(p.O, reinterpret_cast<const __half*>(p.proj), L.gproj_rows, L.ssm_norm, HL, p.g16, HL * GDP_V);
                else
                    k_gdp_post<<<dim3((unsigned) T, (unsigned) (HL + 7) / 8), 512, 0, s>>>(p.O, p.proj, L.gproj_rows, L.ssm_norm, HL, p.g16, HL * GDP_V);
                pmark(c, "g.post");
                hgemm(c, L.gwo, p.g16, HL * GDP_V, p.partA, XW_A, N_EMBD, HL * GDP_V, T, false);
                pmark(c, "g.gwo");
            } else if (L.owner >= 0 && L.owner != c.idx) {
                CK(cudaMemset2DAsync(p.partA, sizeof(float) * XW_A, 0, sizeof(float) * N_EMBD, T, s));
            } else {
                const int qw = L.mq_h * MQA_D, ldp = L.mproj_rows;
                if (!did_attn_read) {
                    if (!old_hc_pf && pend_w) {
                        if (xdma_)
                            k_hc_write_read_pf<__half><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], reinterpret_cast<const __half*>(pend_u[c.idx]), pend_ldu,
                                                                         L.hc_attn_read, L.attn_norm, p.c32, p.c16, N_EMBD, RMS_EPS);
                        else
                            k_hc_write_read_pf<float><<<T, 256, 0, s>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                                        L.hc_attn_read, L.attn_norm, p.c32, p.c16, N_EMBD, RMS_EPS);
                    } else
                        k_hc_read_pf<<<T, 256, 0, s>>>(p.S, L.hc_attn_read, L.attn_norm, p.c32, p.c16, N_EMBD, RMS_EPS);
                    pmark(c, "m.hc_read");
                }
                hgemm(c, L.mproj, p.c16, N_EMBD, p.proj, ldp, ldp, N_EMBD, T, false);
                pmark(c, "m.mproj");
                k_ln_rows<<<T, 128, 0, s>>>(p.proj + qw + 2 * MQA_D, ldp, L.ik_w, L.ik_b, p.ikn, IDX_D, IDX_D, LN_EPS);
                k_kv_append<<<T, 256, 0, s>>>(p.proj, ldp, qw, p.ikn, L.kc, L.vc, L.ic, kvm(c, sl, pos0, nullptr, L));
                pmark(c, "m.kv_append");
                const bool use_sel = pos0 + T > IDX_TOPK;
                if (use_sel) {
                    k_ln_rows_h<<<T, 256, 0, s>>>(p.c32, N_EMBD, L.iq_w, L.iq_b, p.s16, N_EMBD, N_EMBD, LN_EPS);
                    hgemm(c, L.iqb, p.s16, N_EMBD, p.iq, IDX_H * IDX_D, IDX_H * IDX_D, N_EMBD, T, false);
                    sgemm(c, L.iproj, IDX_H, N_EMBD, p.c32, N_EMBD, p.iw, IDX_H, T);
                    pmark(c, "m.iq_proj");
                }
                ValueBlock* staged=nullptr;
                if (o_.bank_hot && bank_pages_>c.bank.hot_pages) {
                    staged=reinterpret_cast<ValueBlock*>(p.rec);
                    k_stage_pages<<<(pos0+T+KV_PAGE-1)/KV_PAGE,256,0,s>>>(kvm(c,sl,0,nullptr,L),staged);
                }
                const int ldsc = (pos0 + T + 63) / 64 * 64;
                static const bool rc_align = std::getenv("NC_PF_RC_ALIGN") && std::atoi(std::getenv("NC_PF_RC_ALIGN")) != 0;
                static const bool rec_isc = !std::getenv("NC_PF_REC_ISC") || std::atoi(std::getenv("NC_PF_REC_ISC")) != 0;
                static const bool old_sc = std::getenv("NC_PF_IDX_OLD") != nullptr;
                static const bool s8_sc = std::getenv("NC_PF_IDX_S8") && std::atoi(std::getenv("NC_PF_IDX_S8")) != 0;
                static const bool idx_opt = !std::getenv("NC_PF_IDX_OPT") || std::atoi(std::getenv("NC_PF_IDX_OPT")) != 0;
                const bool use_rec_isc = rec_isc && !staged && use_sel && !old_sc && !s8_sc && p.rec_floats >= (size_t) p.R * ldsc;
                float* isc_buf = use_rec_isc ? p.rec : p.isc;
                int Rc = 0;
                if (use_rec_isc) {
                    Rc = std::min({1024, T, (int) (p.rec_floats / (size_t) ldsc)});
                    if (Rc >= 64) Rc &= ~63;
                } else {
                    Rc = std::max(16, std::min(p.R, (int) ((size_t) (8u << 20) / (size_t) ldsc)));
                    if (rc_align && use_sel && Rc >= 64) Rc &= ~63;
                }
                // p.c32 is free after the index weights. One padded group of 16 queries fits when T >= 16.
                const bool pack_q = use_sel && idx_opt && !old_sc && !s8_sc && T >= 16 && pos0 + T >= 4096;
                uint4* packed = reinterpret_cast<uint4*>(p.c32);
                if (pack_q) {
                    Rc &= ~15;
                    k_idx_pack_q<<<dim3((T + 15) / 16, IDX_H), 32 * (IDX_D / 16), 0, s>>>(p.iq, packed, T);
                }
                for (int r0 = 0; r0 < T; r0 += Rc) {
                    const int nr = std::min(Rc, T - r0);
                    if (use_sel) {
                        const int nl = pos0 + r0 + nr;
                        KvMap ikm = kvm(c, sl, pos0 + r0, nullptr, L);
                        if (old_sc)
                        k_idx_scores<<<dim3((unsigned) ((nl + 7) / 8), (unsigned) nr), 256, 0, s>>>(
                            p.iq + (size_t) r0 * IDX_H * IDX_D, p.iw + (size_t) r0 * IDX_H, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, isc_buf,
                            ldsc, ikm);
                        else if (s8_sc && (ikm.bank.end || ikm.iq8))
                        k_idx_scores_tc_s8<<<dim3((unsigned) ((nl + 63) / 64), (unsigned) ((nr + 63) / 64)), 128, 0, s>>>(
                            p.iq + (size_t) r0 * IDX_H * IDX_D, p.iw + (size_t) r0 * IDX_H, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), isc_buf,
                            ldsc, ikm, nr);
                        else if (pack_q)
                        k_idx_scores_tc<true, true><<<dim3((nr + 63) / 64, (nl + 63) / 64), 128, 0, s>>>(
                            nullptr, p.iw + (size_t) r0 * IDX_H, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, isc_buf,
                            ldsc, ikm, nr, packed + (size_t) r0 * IDX_H * IDX_D / 8);
                        else if (idx_opt)
                        k_idx_scores_tc<true><<<dim3((unsigned) ((nr + 63) / 64), (unsigned) ((nl + 63) / 64)), 128, 0, s>>>(
                            p.iq + (size_t) r0 * IDX_H * IDX_D, p.iw + (size_t) r0 * IDX_H, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, isc_buf,
                            ldsc, ikm, nr);
                        else
                        k_idx_scores_tc<false><<<dim3((unsigned) ((nl + 63) / 64), (unsigned) ((nr + 63) / 64)), 128, 0, s>>>(
                            p.iq + (size_t) r0 * IDX_H * IDX_D, p.iw + (size_t) r0 * IDX_H, IDX_H, 1.0f / sqrtf((float) (IDX_H * IDX_D)), L.ic, isc_buf,
                            ldsc, ikm, nr);
                        pmark(c, "m.idx_sc");
                    }
                    for (int sr = 0; sr < nr; sr += p.R) {
                        const int snr = std::min(p.R, nr - sr);
                        const int* sel = nullptr;
                        if (use_sel) {
                            const int nl_s = pos0 + r0 + sr + snr;
                            idx_topk_run(c, s, isc_buf + (size_t) sr * ldsc, ldsc, p.isel, pos0 + r0 + sr, nullptr, nl_s, snr);
                            pmark(c, "m.idx_topk");
                            sel = p.isel;
                        }
                        const int nch = sel ? IDX_TOPK / ATT_CH : (pos0 + r0 + sr + snr + ATT_CH - 1) / ATT_CH;
                        KvMap att_km = kvm(c, sl, pos0 + r0 + sr, nullptr, L);
                        att_km.bank.staged = staged;
                        attn_part(L.mq_h, dim3((unsigned) nch, (unsigned) snr), s, p.proj + (size_t) (r0 + sr) * ldp, ldp, L.kc, L.vc, sel, att_km, p.pm, p.pl,
                                  p.po, nch);
                        k_attn_merge<<<dim3((unsigned) L.mq_h, (unsigned) snr), 256, 0, s>>>(p.pm, p.pl, p.po, p.O + (size_t) (r0 + sr) * qw, nch, L.mq_h);
                        pmark(c, "m.attn");
                    }
                }
                k_f2h<<<(unsigned) (((size_t) T * qw + 255) / 256), 256, 0, s>>>(p.O, qw, p.g16, qw, qw, T);
                hgemm(c, L.mwo, p.g16, qw, p.partA, XW_A, N_EMBD, qw, T, false);
                pmark(c, "m.mwo");
            }
        }
        pend_w = false;
        tick(mx == MIX_GDP ? "mixer gdp" : "mixer mqa", tl);
        if (prof && std::getenv("NC_PF_LAYERS")) std::fprintf(stderr, "PFDBG layer %d mixer ok\n", il);
        // 3. the routed experts -> partA[:, 3072..3840): every card computes its VRAM experts and the ones it is sent; the CPU
        //    computes the ones with so few rows that sending them would take longer
        if (ff == FFN_MOE) {
            const ExpLayout& xl = xs_[il].lay;
            const size_t xb = (size_t) xl.bytes(), slot_b = (size_t) max_units_ * UNIT;
            const bool help = pc_on_ && cpu_->prompt_ok(xl);
            if (help) { CK(cudaSetDevice(cards_[0].dev)); CK(cudaEventRecord(cards_[0].pf.mixed, cards_[0].st)); }
            std::vector<std::vector<PcExp>> snd((size_t) G_);   // to send, the ones with the most rows first
            for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                Pf& p = c.pf; Layer& L = c.L[(size_t) il];
                CK(cudaEventSynchronize(p.ev));
                const int* cnt = p.h_cnt + (size_t) mi * N_EXPERT;
                bool sent[N_EXPERT] = {};
                if (p.ahead_il == il) for (const Pf::Ahead& a : p.ahead) sent[a.e] = true;
                auto& v = snd[(size_t) c.idx];
                for (size_t q = 0; q < L.pf_host.size(); ++q) { const int e = L.pf_host[q]; if (cnt[e] > 0 && !sent[e]) v.push_back({e, L.pf_src[q], cnt[e]}); }
                std::stable_sort(v.begin(), v.end(), [](const PcExp& a, const PcExp& b) { return a.n > b.n; });
            }
            if (help) {
                pcj_.ex.clear(); pcj_.il = il; pcj_.T = T;
                double tc = 0, tp[MAX_CARDS] = {};
                for (int g = 0; g < G_; ++g) tp[g] = (double) (snd[(size_t) g].size() * xb) / pc_bw_[g];
                for (;;) {
                    int g = 0; for (int k = 1; k < G_; ++k) if (tp[k] > tp[g]) g = k;
                    auto& v = snd[(size_t) g];
                    if (v.empty()) break;
                    const double one = pc_k_ * (pc_exp_ + pc_pick_ * v.back().n);
                    if (tc + one > tp[g]) break;
                    tc += one; tp[g] -= (double) xb / pc_bw_[g];
                    pcj_.ex.push_back(v.back()); v.pop_back();
                }
                if (!pcj_.ex.empty()) pc_req_.fetch_add(1, std::memory_order_release);
                for (const PcExp& x : pcj_.ex) { ++ps.n_cpu; ps.p_cpu += x.n; }
            }
            for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                Layer& L = c.L[(size_t) il];
                Pf& p = c.pf;
                cudaStream_t s = c.st;
                const int* cnt = p.h_cnt + (size_t) mi * N_EXPERT;
                int* off = p.h_off + (size_t) mi * N_EXPERT;
                MoeTile* ht = p.h_tiles + (size_t) mi * pf_tiles_cap(p.T);
                std::vector<PcExp>& v = snd[(size_t) c.idx];
                // groups of experts: the VRAM ones, then one per staging block (first the blocks sent ahead)
                struct Ent { int e; const uint8_t* w; };
                struct Group { std::vector<Ent> x; int blk; };
                std::vector<Group> gr(1); gr[0].blk = -1;
                for (int e = 0; e < N_EXPERT; ++e)
                    if (L.slot_h[(size_t) e] >= 0 && !pf_taken(c, il, L.slot_h[(size_t) e]) && cnt[e] > 0) { gr[0].x.push_back({e, c.pool + (size_t) L.slot_h[(size_t) e] * UNIT}); ++ps.n_vram; ps.p_vram += cnt[e]; }
                if (p.ahead_il == il) for (const Pf::Ahead& a : p.ahead) {
                    if (gr.back().blk != a.blk) gr.push_back({{}, a.blk});
                    if (cnt[a.e] > 0) { gr.back().x.push_back({a.e, p.stage + (size_t) (a.blk * Pf::STAGE_BLK + a.at) * slot_b}); ++ps.n_sent; ps.p_sent += cnt[a.e]; }
                    else ++ps.n_waste;
                }
                const size_t g_new = gr.size();
                p.ahead.clear(); p.ahead_il = -1;
                for (size_t q = 0; q < v.size(); q += Pf::STAGE_BLK) {
                    Group g; g.blk = (int) ((p.bq + (uint32_t) (gr.size() - g_new)) % (uint32_t) p.nblk);
                    for (size_t j = 0; j < Pf::STAGE_BLK && q + j < v.size(); ++j) { g.x.push_back({v[q + j].e, p.stage + ((size_t) g.blk * Pf::STAGE_BLK + j) * slot_b}); ++ps.n_sent; ps.p_sent += v[q + j].n; }
                    gr.push_back(std::move(g));
                }
                size_t to_send = 0;   // of the new blocks: copied in order, a block's bytes once its last use was launched
                auto send = [&]() {
                    const Group& g = gr[g_new + to_send];
                    CK(cudaStreamWaitEvent(p.cs, p.gdone[g.blk], 0));
                    for (size_t j = 0; j < g.x.size(); ++j) CK(cudaMemcpyAsync(const_cast<uint8_t*>(g.x[j].w), v[to_send * Pf::STAGE_BLK + j].src, xb, cudaMemcpyHostToDevice, p.cs));
                    CK(cudaEventRecord(p.cdone[g.blk], p.cs));
                    ++to_send; ++p.bq;
                };
                const size_t n_new = gr.size() - g_new, n_old = g_new - 1;   // n_old blocks still wait for their GEMMs
                while (to_send < n_new && to_send + n_old < (size_t) p.nblk) send();
                for (int e = 0; e < N_EXPERT; ++e) off[e] = -1;
                int np = 0;
                for (const Group& g : gr) for (const Ent& x : g.x) { off[x.e] = np; np += cnt[x.e]; }
                CK(cudaMemset2DAsync(p.partA + N_EMBD, sizeof(float) * XW_A, 0, sizeof(float) * LATENT, T, s));
                k_copy_words<<<2, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(off), reinterpret_cast<uint32_t*>(p.off), N_EXPERT);
                CK(cudaMemsetAsync(p.cur, 0, sizeof(int) * N_EXPERT, s));
                k_moe_scatter<<<(T * N_USED + 255) / 256, 256, 0, s>>>(p.ids, T * N_USED, p.off, p.cur, p.plist);
                pmark(c, "e.scatter");
                const bool use_bf16_moe = !pf_s8(il);
                const int tile_m = use_bf16_moe ? 128 : 64;
                int8_t* lat_q = nullptr; float* lat_d = nullptr;
                int8_t* Hq = nullptr; float* Hd = nullptr;
                if (!use_bf16_moe) {
                    lat_q = reinterpret_cast<int8_t*>(p.g16);
                    const size_t lqb = ((size_t) T * LATENT + 255) & ~(size_t) 255;
                    lat_d = reinterpret_cast<float*>(lat_q + lqb);
                    Hq = reinterpret_cast<int8_t*>(p.H);
                    Hd = reinterpret_cast<float*>(Hq + (size_t) p.hcap * FF_EXP);
                    k_pf_quant_lat_i8<<<(unsigned) ((T * (LATENT / 32) + 7) / 8), 256, 0, s>>>(p.latent, lat_q, lat_d, T);
                }
                int nt_used = 0;
                for (size_t k = 0; k < gr.size(); ++k) {
                    const Group& g = gr[k];
                    if (g.blk >= 0) CK(cudaStreamWaitEvent(s, p.cdone[g.blk], 0));
                    for (size_t i0 = 0; i0 < g.x.size();) {   // as many experts at once as the H buffer has rows for
                        size_t i1 = i0; int picks = 0;
                        while (i1 < g.x.size() && (i1 == i0 || picks + cnt[g.x[i1].e] <= p.hcap)) picks += cnt[g.x[i1++].e];
                        if (picks > p.hcap) throw std::runtime_error("prefill: an expert's picks exceed the H buffer");
                        const int b0 = off[g.x[i0].e];
                        MoeTile* ht_b = ht + nt_used;
                        int nt = 0;
                        for (size_t q = i0; q < i1; ++q) {
                            const int e = g.x[q].e;
                            for (int m0 = 0; m0 < cnt[e]; m0 += tile_m) {
                                if (nt_used + nt >= pf_tiles_cap(p.T)) throw std::runtime_error("prefill: tile list overflow");
                                MoeTile& tt = ht_b[nt++];
                                tt.w = g.x[q].w; tt.p0 = off[e] + m0; tt.rows = std::min(tile_m, cnt[e] - m0); tt.h0 = off[e] + m0 - b0; tt.pad = 0;
                            }
                        }
                        i0 = i1;
                        MoeTile* dt = p.tiles + nt_used;
                        nt_used += nt;
                        {
                            const int nw = (int) (sizeof(MoeTile) * nt / 4);
                            k_copy_words<<<std::min(64, (nw + 255) / 256), 256, 0, s>>>(reinterpret_cast<const uint32_t*>(ht_b), reinterpret_cast<uint32_t*>(dt), nw);
                        }
                        const size_t dn = (size_t) xl.dn_off();
                        if (use_bf16_moe) {
                            NC_FMT(xl.up, (k_moe_gemm<0, F><<<dim3(FF_EXP / 64,(unsigned)nt), 256, 0, s>>>(dt, p.plist, p.latent, p.wts, p.H, nullptr, 0, 0)));
                            if (xl.mx4c_down && xl.down == EF_MXFP4)
                                k_moe_gemm<1, EF_MXFP4, true><<<dim3(LATENT / 64, (unsigned) nt), 256, 0, s>>>(dt, p.plist, p.latent, p.wts, p.H, p.partA + N_EMBD, XW_A, dn);
                            else
                                NC_FMT(xl.down, (k_moe_gemm<1, F, false><<<dim3(LATENT / 64,(unsigned)nt), 256, 0, s>>>(dt, p.plist, p.latent, p.wts, p.H, p.partA + N_EMBD, XW_A, dn)));
                        } else {
                            k_moe_gemm_s8<0, true, false><<<dim3(FF_EXP / 128, (unsigned) nt), 256, 0, s>>>(dt, p.plist, lat_q, lat_d, p.wts, Hq, Hd, nullptr, 0, dn);
                            if (xl.mx4c_down)
                                k_moe_gemm_s8<1, true, true><<<dim3(LATENT / 128, (unsigned) nt), 256, 0, s>>>(dt, p.plist, Hq, Hd, p.wts, nullptr, nullptr, p.partA + N_EMBD, XW_A, dn);
                            else
                                k_moe_gemm_s8<1, true, false><<<dim3(LATENT / 128, (unsigned) nt), 256, 0, s>>>(dt, p.plist, Hq, Hd, p.wts, nullptr, nullptr, p.partA + N_EMBD, XW_A, dn);
                        }
                    }
                    pmark(c, "e.gemm");
                    if (g.blk >= 0) {
                        CK(cudaEventRecord(p.gdone[g.blk], s));
                        if (to_send < n_new) send();
                    }
                }
                if (!v.empty()) pc_min_[(size_t) mi] = (float) v.back().n / (float) T;
            }
            if (help && !pcj_.ex.empty()) {   // the CPU's sums join card 0's
                Card& c = cards_[0]; Pf& p = c.pf;
                CK(cudaSetDevice(c.dev));
                const double w0 = now_s();
                while (pc_ack_.load(std::memory_order_acquire) != pc_req_.load(std::memory_order_relaxed)) _mm_pause();
                ps.t_wait += now_s() - w0; ps.t_cpu += pc_secs_;
                double want = 0; for (const PcExp& x : pcj_.ex) want += pc_exp_ + pc_pick_ * x.n;
                pc_k_ = std::min(20.0, std::max(0.05, pc_k_ * 0.75 + 0.25 * pc_secs_ / want));
                CK(cudaStreamWaitEvent(p.cs, p.mixed, 0));   // the mixer is done with the scratch the sums go through
                CK(cudaMemcpyAsync(p.rec, p.h_sum, sizeof(float) * (size_t) T * LATENT, cudaMemcpyHostToDevice, p.cs));
                CK(cudaEventRecord(p.sumup, p.cs));
                CK(cudaStreamWaitEvent(c.st, p.sumup, 0));
                k_pf_add_rows<<<(unsigned) (((size_t) T * LATENT / 4 + 255) / 256), 256, 0, c.st>>>(p.rec, LATENT, p.partA + N_EMBD, XW_A, LATENT, T);
                pmark(c, "e.cpu");
            }
            // the next MoE layer's experts that surely come: the ones the last chunk's rows chose most (its counts are still here)
            static const bool ahead_on = !std::getenv("NC_PF_AHEAD") || std::atoi(std::getenv("NC_PF_AHEAD")) != 0;
            int il2 = il + 1; while (il2 < N_LAYER && ffn_of(il2) != FFN_MOE) ++il2;
            if (ahead_on && il2 < N_LAYER && pc_lastT_ > 0 && T * 2 >= pc_lastT_) for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                Pf& p = c.pf; const Layer& L = c.L[(size_t) il2];
                const int* cnt = p.h_cnt + (size_t) (mi + 1) * N_EXPERT;
                std::vector<PcExp> v;
                const float bar = std::max(1.5f * pc_min_[(size_t) mi + 1] * (float) pc_lastT_, 8.f);
                for (size_t q = 0; q < L.pf_host.size(); ++q) if ((float) cnt[L.pf_host[q]] >= bar) v.push_back({L.pf_host[q], L.pf_src[q], cnt[L.pf_host[q]]});
                std::stable_sort(v.begin(), v.end(), [](const PcExp& a, const PcExp& b) { return a.n > b.n; });
                const size_t nb2 = std::min(v.size() / Pf::STAGE_BLK, (size_t) p.nblk);   // whole blocks
                for (size_t b = 0; b < nb2; ++b) {
                    const int blk = (int) (p.bq++ % (uint32_t) p.nblk);
                    CK(cudaStreamWaitEvent(p.cs, p.gdone[blk], 0));
                    for (int j = 0; j < Pf::STAGE_BLK; ++j) {
                        const PcExp& x = v[b * Pf::STAGE_BLK + (size_t) j];
                        CK(cudaMemcpyAsync(p.stage + (size_t) (blk * Pf::STAGE_BLK + j) * slot_b, x.src, (size_t) xs_[il2].lay.bytes(), cudaMemcpyHostToDevice, p.cs));
                        p.ahead.push_back({x.e, blk, j});
                    }
                    CK(cudaEventRecord(p.cdone[blk], p.cs));
                }
                p.ahead_il = il2;
            }
        }
        tick("experts", tl);
        // 4. all-reduce A, hyper-connection write
        pf_exchange(T, ff == FFN_MOE ? XW_A : N_EMBD, true);
        tick("exchange A", tl);
        for (auto& c : cards_) {
            CK(cudaSetDevice(c.dev));
            Layer& L = c.L[(size_t) il];
            Pf& p = c.pf;
            cudaStream_t s = c.st;
            if (ff == FFN_NONE) {
                if (!old_hc_pf && il + 1 < N_LAYER) {
                    pend_mix[c.idx] = L.hc_attn_mix; pend_ww[c.idx] = L.hc_attn_write; pend_u[c.idx] = p.sumA;
                } else {
                    if (xdma_)
                        k_hc_write<__half><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, reinterpret_cast<const __half*>(p.sumA), N_EMBD, N_EMBD, T);
                    else
                        k_hc_write<float><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, p.sumA, XW_A, N_EMBD, T);
                    pmark(c, "x.A");
                }
                continue;
            }
            if (!old_hc_pf) {
                const int ldA = (xdma_ && ff != FFN_MOE) ? N_EMBD : XW_A;
                if (xdma_)
                    k_hc_write_read_pf<__half><<<T, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, reinterpret_cast<const __half*>(p.sumA), ldA,
                                                                 L.hc_ffn_read, L.ffn_norm, nullptr, p.s16, N_EMBD, RMS_EPS);
                else
                    k_hc_write_read_pf<float><<<T, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, p.sumA, XW_A,
                                                                L.hc_ffn_read, L.ffn_norm, nullptr, p.s16, N_EMBD, RMS_EPS);
                pmark(c, "x.A");
            } else {
                const int ldA = (xdma_ && ff != FFN_MOE) ? N_EMBD : XW_A;
                if (xdma_)
                    k_hc_write<__half><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, reinterpret_cast<const __half*>(p.sumA), ldA, N_EMBD, T);
                else
                    k_hc_write<float><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, s>>>(p.S, L.hc_attn_mix, L.hc_attn_write, p.sumA, XW_A, N_EMBD, T);
                pmark(c, "x.A");
                // 5. FFN -> partB (aliases partA, row stride 3072)
                k_hc_read_pf<<<T, 256, 0, s>>>(p.S, L.hc_ffn_read, L.ffn_norm, nullptr, p.s16, N_EMBD, RMS_EPS);
                pmark(c, "f.hc_read");
            }
            float* partB = p.partA;
            static const bool pf_ffh16 = !std::getenv("NC_PF_FFH16") || std::atoi(std::getenv("NC_PF_FFH16")) != 0;
            if (ff == FFN_DENSE) {
                if (pf_ffh16 && (L.up_rows & 7) == 0) {
                    hgemm_h16(c, L.up, p.s16, N_EMBD, p.g16, L.up_rows, L.up_rows, N_EMBD, T, false);
                    const size_t n8 = (size_t) T * L.up_rows / 8;
                    k_relu2c_h16<<<(unsigned) ((n8 + 255) / 256), 256, 0, s>>>(p.g16, n8);
                } else {
                    hgemm(c, L.up, p.s16, N_EMBD, p.ffh32, L.up_rows, L.up_rows, N_EMBD, T, false);
                    k_relu2c_h<<<(unsigned) (((size_t) T * L.up_rows + 255) / 256), 256, 0, s>>>(p.ffh32, L.up_rows, p.g16, L.up_rows, L.up_rows, T);
                }
                hgemm(c, L.down, p.g16, L.up_rows, partB, N_EMBD, N_EMBD, L.up_rows, T, false);
                pmark(c, "f.dense");
            } else {
                if (pf_ffh16 && (L.sh_rows & 7) == 0) {
                    hgemm_h16(c, L.sh_up, p.s16, N_EMBD, p.g16, L.sh_rows, L.sh_rows, N_EMBD, T, false);
                    const size_t n8 = (size_t) T * L.sh_rows / 8;
                    k_relu2c_h16<<<(unsigned) ((n8 + 255) / 256), 256, 0, s>>>(p.g16, n8);
                } else {
                    hgemm(c, L.sh_up, p.s16, N_EMBD, p.ffh32, L.sh_rows, L.sh_rows, N_EMBD, T, false);
                    k_relu2c_h<<<(unsigned) (((size_t) T * L.sh_rows + 255) / 256), 256, 0, s>>>(p.ffh32, L.sh_rows, p.g16, L.sh_rows, L.sh_rows, T);
                }
                hgemm(c, L.sh_down, p.g16, L.sh_rows, partB, N_EMBD, N_EMBD, L.sh_rows, T, false);
                pmark(c, "f.shared");
                if (xdma_)
                    k_rms_rows_h<__half><<<T, 256, 0, s>>>(reinterpret_cast<const __half*>(p.sumA) + N_EMBD, XW_A, L.routed_norm, p.c16, LATENT, LATENT, RMS_EPS);
                else
                    k_rms_rows_h<float><<<T, 256, 0, s>>>(p.sumA + N_EMBD, XW_A, L.routed_norm, p.c16, LATENT, LATENT, RMS_EPS);
                hgemm(c, L.lat_up, p.c16, LATENT, partB + L.lu_r0, N_EMBD, L.lu_r1 - L.lu_r0, LATENT, T, true);
                pmark(c, "f.lat_up");
            }
        }
        tick("ffn", tl);
        if (ff == FFN_NONE) {
            if (!old_hc_pf && il + 1 < N_LAYER) { pend_w = true; pend_ldu = xdma_ ? N_EMBD : XW_A; }
            continue;
        }
        if (ff != FFN_NONE) {
            pf_exchange(T, N_EMBD, false);   // sumB aliases sumA (row stride 3072)
            tick("exchange B", tl);
            for (auto& c : cards_) {
                CK(cudaSetDevice(c.dev));
                Layer& L = c.L[(size_t) il];
                if (!old_hc_pf) {
                    pend_mix[c.idx] = L.hc_ffn_mix; pend_ww[c.idx] = L.hc_ffn_write; pend_u[c.idx] = c.pf.sumA;
                } else {
                    if (xdma_)
                        k_hc_write<__half><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, c.st>>>(c.pf.S, L.hc_ffn_mix, L.hc_ffn_write, reinterpret_cast<const __half*>(c.pf.sumA), N_EMBD, N_EMBD, T);
                    else
                        k_hc_write<float><<<(T * N_EMBD / 4 + 255) / 256, 256, 0, c.st>>>(c.pf.S, L.hc_ffn_mix, L.hc_ffn_write, c.pf.sumA, N_EMBD, N_EMBD, T);
                    pmark(c, "x.B");
                }
            }
            if (!old_hc_pf) { pend_w = true; pend_ldu = N_EMBD; }
        }
    }
    // the last row's logits; card 0 keeps every row's head input for the MTP pass
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        Pf& p = c.pf;
        if (!old_hc_pf && pend_w) {
            if (xdma_)
                k_hc_write_read_pf<__half><<<T, 256, 0, c.st>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], reinterpret_cast<const __half*>(pend_u[c.idx]), pend_ldu,
                                                                c.hc_head, c.out_norm, c.idx == 0 && mtp_.on ? p.sc32 : nullptr, nullptr, N_EMBD, RMS_EPS);
            else
                k_hc_write_read_pf<float><<<T, 256, 0, c.st>>>(p.S, pend_mix[c.idx], pend_ww[c.idx], pend_u[c.idx], pend_ldu,
                                                               c.hc_head, c.out_norm, c.idx == 0 && mtp_.on ? p.sc32 : nullptr, nullptr, N_EMBD, RMS_EPS);
            if (c.idx == 0 && mtp_.on)
                CK(cudaMemcpyAsync(c.cur, p.sc32 + (size_t) (T - 1) * N_EMBD, sizeof(float) * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
            else
                k_hc_read<<<1, 256, 0, c.st>>>(p.S + (size_t) (T - 1) * 3 * N_EMBD, c.hc_head, c.out_norm, c.cur, N_EMBD, RMS_EPS);
        } else {
            k_hc_read<<<1, 256, 0, c.st>>>(p.S + (size_t) (T - 1) * 3 * N_EMBD, c.hc_head, c.out_norm, c.cur, N_EMBD, RMS_EPS);
        }
        gemv_i8<false>(c.st, c.outw, c.cur, N_EMBD, c.logits, c.out_rows, c.out_rows, N_EMBD, 1, c.xq, c.xd);
        CK(cudaMemcpyAsync(h_logits_ + c.out_r0, c.logits, sizeof(float) * c.out_rows, cudaMemcpyDeviceToHost, c.st));
        if (c.idx == 0 && mtp_.on) {
            if (old_hc_pf || !pend_w)
                k_hc_read_pf<<<T, 256, 0, c.st>>>(p.S, c.hc_head, c.out_norm, p.sc32, nullptr, N_EMBD, RMS_EPS);
            CK(cudaMemcpyAsync(mtp_.hb, c.cur, sizeof(float) * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
            if (pf_slot_ >= 0 && mtp_.hbs)
                CK(cudaMemcpyAsync(mtp_.hbs + (size_t) sl * MAXT * N_EMBD, c.cur, sizeof(float) * N_EMBD, cudaMemcpyDeviceToDevice, c.st));
        }
    }
    if (pev) { CK(cudaSetDevice(cards_[(size_t) pev_card].dev)); pmark(cards_[(size_t) pev_card], "head"); }
    launched();
    for (auto& c : cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
    while (xq_tail_.load(std::memory_order_acquire) != xq_head_.load(std::memory_order_acquire)) _mm_pause();
    tick("head", tl);
    gdp_row_ = 0; hb_last_ = 0; last_T_ = 1; last_pos0_ = pos0 + T - 1; pos_ = pos0 + T;
    pf_dirty_ = true;
    pc_lastT_ = T;
    static const bool stats = std::getenv("NC_PF_STATS") != nullptr;
    if (stats) std::fprintf(stderr, "PFSTAT T=%d pos0=%d %.0f ms (%.0f tok/s): experts VRAM %ld sent %ld (%ld for nothing) CPU %ld; rows %.0f%% %.0f%% %.0f%%; CPU busy %.0f ms, waited %.0f ms, k %.2f\n",
                            T, pos0, (now_s() - t0) * 1e3, T / (now_s() - t0), ps.n_vram, ps.n_sent, ps.n_waste, ps.n_cpu, 100.0 * ps.p_vram / std::max(1L, ps.p_vram + ps.p_sent + ps.p_cpu),
                            100.0 * ps.p_sent / std::max(1L, ps.p_vram + ps.p_sent + ps.p_cpu), 100.0 * ps.p_cpu / std::max(1L, ps.p_vram + ps.p_sent + ps.p_cpu), ps.t_cpu * 1e3, ps.t_wait * 1e3, pc_k_);
    t_prefill += now_s() - t0;
    n_prefill_rows += T;
    if (pev && nev > 1) {
        CK(cudaSetDevice(cards_[(size_t) pev_card].dev));
        std::map<std::string, double> ms;
        for (int i = 1; i < nev; ++i) { float m = 0; CK(cudaEventElapsedTime(&m, pf_evs_[(size_t) i - 1], pf_evs_[(size_t) i])); ms[pf_lab_[(size_t) i]] += m; }
        std::fprintf(stderr, "PFEV card%d T=%d pos0=%d:", pev_card, T, pos0);
        for (auto& kv : ms) std::fprintf(stderr, "  %s %.1f", kv.first.c_str(), kv.second);
        std::fprintf(stderr, "\n");
    }
    if (prof) {
        std::fprintf(stderr, "PFPROF T=%d pos0=%d total %.1f ms:", T, pos0, (now_s() - t0) * 1000);
        for (auto& kv : pt) std::fprintf(stderr, "  %s %.1f", kv.first.c_str(), kv.second * 1000);
        std::fprintf(stderr, "\n");
    }
}

// (the CPU driver's thread) the CPU's share of a prompt chunk's experts of one layer
void Engine::pf_cpu_run() {
    Card& c = cards_[0]; Pf& p = c.pf;
    CK(cudaSetDevice(c.dev));
    CK(cudaEventSynchronize(p.lhost));
    const double t0 = now_s();
    const PcJob& j = pcj_;
    int at[N_EXPERT]; for (int& x : at) x = -1;
    std::vector<PromptExpert> ex(j.ex.size());
    int np = 0;
    for (size_t i = 0; i < j.ex.size(); ++i) { ex[i] = {j.ex[i].src, np, 0}; at[j.ex[i].e] = (int) i; np += j.ex[i].n; }
    if ((int) pc_row_.size() < np) { pc_row_.resize((size_t) np); pc_wt_.resize((size_t) np); }
    for (int t = 0; t < j.T; ++t) for (int k = 0; k < N_USED; ++k) {
        const int i = at[p.h_ids[t * N_USED + k]];
        if (i < 0) continue;
        PromptExpert& x = ex[(size_t) i];
        if (x.n >= j.ex[(size_t) i].n) throw std::runtime_error("prefill: the CPU's pick lists do not match the counts");
        pc_row_[(size_t) (x.first + x.n)] = t; pc_wt_[(size_t) (x.first + x.n)] = p.h_wts[t * N_USED + k]; ++x.n;
    }
    PromptJob q;
    q.ex = ex.data(); q.n_ex = (int) ex.size(); q.row = pc_row_.data(); q.wt = pc_wt_.data();
    q.latent = p.h_lat; q.out = p.h_sum; q.T = j.T; q.lay = xs_[j.il].lay;
    cpu_->run_prompt(q);
    pc_secs_ = now_s() - t0;
}

// The MTP head over prompt rows 0..Tm of the last prefill: (head input of row j, token at row j + 1) at pos0 + j.  Only
// its attention K/V (and indexer key) caches matter for prompt rows (its output only feeds drafts), so this is the
// embedding, the two norms, eh_proj and the k / v / ik rows of the attention projection, batched.
void Engine::mtp_prefill(const int* next_toks, int Tm, int pos0) {
    if (!mtp_.on || Tm < 1) return;
    const double t0 = now_s();
    Card& c = cards_[0];
    Pf& p = c.pf;
    Mtp& m = mtp_; Layer& L = m.L;
    cudaStream_t s = c.st;
    CK(cudaSetDevice(c.dev));
    const int qw = MQA_H * MQA_D, nkv = L.mproj_rows - qw;
    __half* eh16 = reinterpret_cast<__half*>(p.H);   // [Tm][6144]
    CK(cudaMemcpyAsync(p.tok, vis_ids(next_toks, Tm), sizeof(int) * Tm, cudaMemcpyHostToDevice, s));
    k_embed_rows<<<Tm, 256, 0, s>>>(h_tok_, p.tok, p.c32, N_EMBD, vis_arena_);
    k_rms_rows_h<<<Tm, 256, 0, s>>>(p.c32, N_EMBD, m.enorm, eh16, 2 * N_EMBD, N_EMBD, RMS_EPS);
    k_rms_rows_h<<<Tm, 256, 0, s>>>(p.sc32, N_EMBD, m.hnorm, eh16 + N_EMBD, 2 * N_EMBD, N_EMBD, RMS_EPS);
    hgemm(c, m.eh, eh16, 2 * N_EMBD, p.c32, N_EMBD, N_EMBD, 2 * N_EMBD, Tm, false);
    k_rms_rows_h<<<Tm, 256, 0, s>>>(p.c32, N_EMBD, L.attn_norm, p.c16, N_EMBD, N_EMBD, RMS_EPS);
    Mat kv = L.mproj;   // rows qw.. (k | v | ik)
    kv.q += (size_t) qw * kv.ld; kv.d += (size_t) qw * kv.ld / 32; kv.rows -= (size_t) qw; if (kv.g) kv.g += qw;
    hgemm(c, kv, p.c16, N_EMBD, p.proj, nkv, nkv, N_EMBD, Tm, false);
    k_ln_rows<<<Tm, 128, 0, s>>>(p.proj + 2 * MQA_D, nkv, L.ik_w, L.ik_b, p.ikn, IDX_D, IDX_D, LN_EPS);
    sync_pt();
    k_kv_append<<<Tm, 256, 0, s>>>(p.proj, nkv, 0, p.ikn, L.kc, L.vc, L.ic, kvm(c, pf_slot_ >= 0 ? pf_slot_ : 0, pos0, nullptr, L));
    CK(cudaStreamSynchronize(s));
    t_mtp += now_s() - t0;
}

// ---- pictures: the vision tower in the prompt scratch of card vis_card_
void Engine::vis_open(const std::string& path, int card, int cache_mib) {
    if (card < 0 || card >= G_) throw std::runtime_error("--vision-card out of range");
    if (!cards_[(size_t) card].pf.on) throw std::runtime_error("pictures need the prompt scratch (--pf-chunk)");
    vis_.reset(new nc::Vision(path));
    if (vis_->hp().n_out != N_EMBD) throw std::runtime_error("the vision projector's rows do not match the model");
    vis_card_ = card;
    vis_cap_ = std::max(1, (int) (((size_t) std::max(16, cache_mib) << 20) / (sizeof(float) * N_EMBD)));
    CK(cudaHostAlloc((void**) &vis_arena_, sizeof(float) * N_EMBD * (size_t) vis_cap_, cudaHostAllocPortable | cudaHostAllocMapped));
    nc::PictureSize most = vis_->size(1 << 20, 1 << 20);
    size_t need = vis_->need_bytes(most.w, most.h);
    if (need > vis_room()) {   // a small card with a small --prompt-chunk: larger pictures are scaled down further, to what fits (the server reads the limit from INFO)
        const int full = most.w;
        while (need > vis_room() && vis_->shrink(560)) { most = vis_->size(1 << 20, 1 << 20); need = vis_->need_bytes(most.w, most.h); }
        if (need <= vis_room()) std::fprintf(stderr, "NOTE pictures are scaled to %d pixels instead of %d: the prompt scratch has no room for more (a larger --prompt-chunk gives it)\n", most.w, full);
    }
    std::fprintf(stderr, "INFO vision: %s on card %d; the largest picture (%dx%d) needs %.0f of the %.0f MiB prompt scratch; "
                 "%d picture rows in %d MiB of pinned RAM\n", vis_->describe().c_str(), card, most.w, most.h, need / 1048576.0,
                 vis_room() / 1048576.0, vis_cap_, cache_mib);
    if (need > vis_room()) throw std::runtime_error("the prompt scratch is too small for the largest picture");
}

size_t Engine::vis_room() const {
    const Card& c = cards_[(size_t) vis_card_];
    return c.pf.on ? (size_t) (c.n_slots - c.pf.borrow0) * UNIT : 0;
}

void Engine::vis_encode(const nc::Picture& p, nc::PictureSize as, nc::VisOut& out) {
    if (!vis_) throw std::runtime_error("no vision tower");
    const std::vector<float> patches = vis_->patches(p);
    const double t0 = now_s();
    pf_claim();   // the scratch takes the borrowed slots again
    for (auto& c : cards_) if (c.pf.low != c.pf.borrow0) { c.pf.low = c.pf.borrow0; pf_tables_dirty_ = true; }
    sync_pt();
    Card& c = cards_[(size_t) vis_card_];
    CK(cudaSetDevice(c.dev));
    CK(cudaStreamSynchronize(c.st));
    vis_->encode(patches, as.w, as.h, c.pool + (size_t) c.pf.borrow0 * UNIT, vis_room(), c.st, c.pf.blas, out);
    CKB(cublasSetWorkspace(c.pf.blas, c.pf.blas_ws, (size_t) 32 << 20));
    pf_dirty_ = true;   // the borrowed slots' experts were overwritten: they come back before the next decode forward
    t_vision += now_s() - t0;
    ++n_pictures;
}

const int* Engine::vis_ids(const int* ids, int n) {
    int k = 0;
    while (k < n && ids[k] >= 0) ++k;
    if (k == n) return ids;
    if (!vis_arena_ || !vis_lookup) throw std::runtime_error("a picture row without a vision tower");
    vis_xl_.assign(ids, ids + n);
    for (int i = k; i < n; ++i)
        if (vis_xl_[(size_t) i] < 0) {
            const int r = vis_lookup(vis_xl_[(size_t) i]);
            if (r < 0 || r >= vis_cap_) throw std::runtime_error("a picture row is not in the picture cache");
            vis_xl_[(size_t) i] = -1 - r;
        }
    return vis_xl_.data();
}

// the borrowed pool slots get their experts back (before any decode forward)
void Engine::pf_end() {
    if (!pf_dirty_) return;
    const double t0 = now_s();
    pf_dirty_ = false;
    // until the bytes are back, the borrowed slots' experts are host experts
    std::vector<std::vector<int8_t>> touched((size_t) G_, std::vector<int8_t>((size_t) N_LAYER, 0));
    for (int il = 0; il < N_LAYER; ++il) {
        if (ffn_of(il) != FFN_MOE) continue;
        for (auto& c : cards_) {
            Layer& L = c.L[(size_t) il];
            for (int e = 0; e < N_EXPERT; ++e) {
                const int sl = L.slot_h[(size_t) e];
                if (!pf_taken(c, il, sl)) continue;
                const size_t k = (size_t) il * N_EXPERT + (size_t) e;
                pf_flips_.push_back({c.idx, il, e, sl});
                L.slot_h[(size_t) e] = -1;
                hs_dirty_[(size_t) il] = 1; cards_[0].L[(size_t) il].hslot[(size_t) e] = bc_[k];
                c.pf.back.push_back({sl, bc_[k], (size_t) xs_[il].lay.bytes(), ad_score_.empty() ? 0.f : ad_score_[k] + (float) ad_cnt_[k]});
                for (auto& d : cards_) d.L[(size_t) il].on_gpu[(size_t) e] = 0;
                if (!ad_busy_.empty()) ad_busy_[(size_t) il * N_EXPERT + (size_t) e] = 1;
                touched[(size_t) c.idx][(size_t) il] = 1;
            }
        }
    }
    for (auto& c : cards_) {
        if (c.pf.back.empty()) continue;
        std::stable_sort(c.pf.back.begin(), c.pf.back.end(), [](const Pf::Back& a, const Pf::Back& b) { return a.s > b.s; });
        CK(cudaSetDevice(c.dev));
        CK(cudaEventRecord(c.pf.rev0, c.st));                 // after the prompt's last use of the scratch
        CK(cudaStreamWaitEvent(c.pf.rst, c.pf.rev0, 0));
    }
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        for (int il = 0; il < N_LAYER; ++il)
            if (touched[(size_t) c.idx][(size_t) il])
                CK(cudaMemcpyAsync(c.L[(size_t) il].slot, c.L[(size_t) il].slot_h.data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice, c.st));
    }
    pf_restoring_ = !pf_flips_.empty();
    t_pf_restore += now_s() - t0;
}

void Engine::pf_restore_pump() {
    static const size_t piece = (size_t) (std::getenv("NC_PF_RPIECE_MIB") ? std::max(1, std::atoi(std::getenv("NC_PF_RPIECE_MIB"))) : 64) << 20;
    int cur = 0; CK(cudaGetDevice(&cur));
    for (auto& c : cards_) {
        if (c.pf.nback >= c.pf.back.size()) continue;
        CK(cudaSetDevice(c.dev));
        const cudaError_t q = cudaEventQuery(c.pf.rev);
        if (q == cudaErrorNotReady) continue;   // the last piece is still on its way
        CK(q);
        pf_send_back(c, piece);
    }
    CK(cudaSetDevice(cur));
}

// the next `bytes` of a card's restore (its device is current)
void Engine::pf_send_back(Card& c, size_t bytes) {
    Pf& p = c.pf;
    for (size_t n = 0; n < bytes && p.nback < p.back.size(); ++p.nback) {
        const Pf::Back& b = p.back[p.nback];
        CK(cudaMemcpyAsync(c.pool + (size_t) b.slot * UNIT, hpool_ + (size_t) b.host * UNIT, b.n, cudaMemcpyHostToDevice, p.rst));
        n += b.n;
    }
    CK(cudaEventRecord(p.rev, p.rst));
}

void Engine::pf_restore_poll(bool wait) {
    if (!pf_restoring_) return;
    const double t0 = now_s();
    for (auto& c : cards_) {
        if (c.pf.back.empty()) continue;
        CK(cudaSetDevice(c.dev));
        if (wait) {   // the rest at once
            pf_send_back(c, (size_t) -1);
            CK(cudaStreamSynchronize(c.pf.rst));
        } else {
            if (c.pf.nback < c.pf.back.size()) return;
            const cudaError_t q = cudaEventQuery(c.pf.rev);
            if (q == cudaErrorNotReady) return;
            CK(q);
        }
    }
    for (auto& c : cards_) { c.pf.back.clear(); c.pf.nback = 0; }
    std::vector<std::vector<int8_t>> touched((size_t) G_, std::vector<int8_t>((size_t) N_LAYER, 0));
    for (const PfFlip& f : pf_flips_) {
        cards_[(size_t) f.g].L[(size_t) f.il].slot_h[(size_t) f.e] = f.sl;
        hs_dirty_[(size_t) f.il] = 1; cards_[0].L[(size_t) f.il].hslot[(size_t) f.e] = -1;
        for (auto& d : cards_) d.L[(size_t) f.il].on_gpu[(size_t) f.e] = 1;
        if (!ad_busy_.empty()) ad_busy_[(size_t) f.il * N_EXPERT + (size_t) f.e] = 0;
        touched[(size_t) f.g][(size_t) f.il] = 1;
    }
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        for (int il = 0; il < N_LAYER; ++il)
            if (touched[(size_t) c.idx][(size_t) il])
                CK(cudaMemcpyAsync(c.L[(size_t) il].slot, c.L[(size_t) il].slot_h.data(), sizeof(int) * N_EXPERT, cudaMemcpyHostToDevice, c.st));
    }
    pf_flips_.clear();
    pf_restoring_ = false;
    t_pf_restore += now_s() - t0;
}
