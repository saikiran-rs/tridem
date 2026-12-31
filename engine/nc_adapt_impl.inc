// engine/nc_adapt_impl.inc - the adaptive expert cache of decode (included by nc_engine.cu inside namespace nc).
//
// The static placement (expert profile) puts the experts that were hot in the profiling text in VRAM; the rest are
// computed by the CPU from pinned RAM, which bounds decode by RAM bandwidth.  The experts the current text actually
// uses (decayed pick counts) swap places with the coldest VRAM experts, in the background on a copy stream per card:
//   stage 0: the victim's bytes go down into a free host slot (the victim keeps being computed by its card meanwhile);
//   stage 1: the victim flips to the CPU (that host slot), its VRAM slot takes the newcomer's bytes (the newcomer keeps
//            being computed by the CPU from its host slot meanwhile);
//   done:    the newcomer flips to the card; its host slot is free for a later victim.
// Flips happen between forwards (the cards are idle then), so a forward always sees consistent tables.  An expert in one
// of the slots a prompt borrows has a pinned copy already (bc_): such a victim needs no stage 0, and the newcomer's host
// slot stays as its copy.  A file can store its layers in different formats; experts then swap places only
// with experts of the same size.
int Engine::adapt_spares(int base, int n) {
    std::vector<int> sizes;
    for (int il = 0; il < N_LAYER; ++il) if (ffn_of(il) == FFN_MOE) {
        const auto it = std::find(sizes.begin(), sizes.end(), xs_[il].units);
        ad_cls_[il] = (int) (it - sizes.begin());
        if (it == sizes.end()) sizes.push_back(xs_[il].units);
    }
    const int per = sizes.size() == 1 ? n : std::max(16, n / (int) sizes.size());
    ad_hfree_.assign(sizes.size(), {});
    int at = base;
    for (size_t k = 0; k < sizes.size(); ++k) for (int i = 0; i < per; ++i) { ad_hfree_[k].push_back(at); at += sizes[k]; }
    return at - base;
}

void Engine::adapt_init() {
    if (const char* e = std::getenv("NC_ADAPT_EVERY")) ad_every_ = std::atoi(e);
    if (const char* e = std::getenv("NC_ADAPT_SWAPS")) ad_swaps_ = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("NC_ADAPT_DECAY")) ad_decay_ = (float) std::atof(e);
    if (const char* e = std::getenv("NC_ADAPT_GAIN")) ad_gain_ = (float) std::atof(e);
    if (const char* e = std::getenv("NC_ADAPT_INFLIGHT")) ad_inflight_ = std::max(1, std::atoi(e));
    if (ad_every_ <= 0 || hpool_n_ == 0 || ad_extra_ == 0) { ad_every_ = 0; return; }
    ad_score_.assign((size_t) N_LAYER * N_EXPERT, 0.f);
    ad_cnt_.assign((size_t) N_LAYER * N_EXPERT, 0);
    ad_busy_.assign((size_t) N_LAYER * N_EXPERT, 0);
    size_t spare = 0; for (const auto& v : ad_hfree_) spare += v.size();
    ad_st_.assign((size_t) G_, nullptr);
    ad_evfree_.assign((size_t) G_, {});
    for (auto& c : cards_) {
        CK(cudaSetDevice(c.dev));
        CK(cudaStreamCreateWithFlags(&ad_st_[(size_t) c.idx], cudaStreamNonBlocking));
    }
    std::fprintf(stderr, "INFO adaptive expert cache: every %d forwards, up to %d new swaps per card (%d in flight), decay %.3f, gain %.1f, "
                         "%zu spare host slots, %zu expert size%s\n", ad_every_, ad_swaps_, ad_inflight_, ad_decay_, ad_gain_, spare, ad_hfree_.size(), ad_hfree_.size() == 1 ? "" : "s");
}

void Engine::adapt(bool drain) {
    const double t0 = now_s();
    std::vector<std::vector<uint8_t>> touched((size_t) G_, std::vector<uint8_t>((size_t) N_LAYER, 0));
    std::vector<int> inflight((size_t) G_, 0);
    bool flipped = false;
    // finished copies advance their swaps
    for (size_t j = 0; j < ad_jobs_.size();) {
        AdJob& b = ad_jobs_[j];
        Card& c = cards_[(size_t) b.g];
        CK(cudaSetDevice(c.dev));
        const cudaError_t q = cudaEventQuery(b.ev);
        if (q == cudaErrorNotReady) { ++inflight[(size_t) b.g]; ++j; continue; }
        CK(q);
        if (b.stage == 0) {   // the victim is on the host now: flip it, then the newcomer's bytes go up into its VRAM slot
            hs_dirty_[(size_t) b.vl] = 1; cards_[0].L[(size_t) b.vl].hslot[(size_t) b.ve] = b.hf;
            c.L[(size_t) b.vl].slot_h[(size_t) b.ve] = -1;
            for (auto& d : cards_) d.L[(size_t) b.vl].on_gpu[(size_t) b.ve] = 0;
            touched[(size_t) b.g][(size_t) b.vl] = 1;
            CK(cudaMemcpyAsync(c.pool + (size_t) b.vs * UNIT, hpool_ + (size_t) b.hs * UNIT, (size_t) xs_[b.hl].lay.bytes(), cudaMemcpyHostToDevice,
                               ad_st_[(size_t) b.g]));
            CK(cudaEventRecord(b.ev, ad_st_[(size_t) b.g]));
            b.stage = 1;
            ++inflight[(size_t) b.g];
            ++j;
        } else {              // the newcomer is in VRAM: flip it; its host slot is free
            hs_dirty_[(size_t) b.hl] = 1; cards_[0].L[(size_t) b.hl].hslot[(size_t) b.he] = -1;
            c.L[(size_t) b.hl].slot_h[(size_t) b.he] = b.vs;
            for (auto& d : cards_) d.L[(size_t) b.hl].on_gpu[(size_t) b.he] = 1;
            touched[(size_t) b.g][(size_t) b.hl] = 1;
            if (b.hf < 0) bc_[(size_t) b.hl * N_EXPERT + (size_t) b.he] = b.hs;
            else ad_hfree_[(size_t) ad_cls_[b.hl]].push_back(b.hs);
            ad_busy_[(size_t) b.hl * N_EXPERT + (size_t) b.he] = 0;
            ad_busy_[(size_t) b.vl * N_EXPERT + (size_t) b.ve] = 0;
            ad_evfree_[(size_t) b.g].push_back(b.ev);
            ++n_swaps;
            ad_jobs_[j] = ad_jobs_.back();
            ad_jobs_.pop_back();
        }
        flipped = true;
    }
    auto done = [&]() {
        if (flipped) {
            for (auto& c : cards_) send_table(c, c.slots, touched[(size_t) c.idx], [&](size_t il) -> const std::vector<int>& { return c.L[il].slot_h; });
            pf_tables_dirty_ = true;
        }
        t_adapt += now_s() - t0;
    };
    if (drain) return done();
    if (++ad_tick_ < ad_every_) return done();
    ad_tick_ = 0;
    // new swaps: the hottest host experts against each card's coldest VRAM experts
    const float dk = std::pow(ad_decay_, (float) ad_every_);
    struct Cand { float s; int il, e; };
    std::vector<Cand> hot;
    const size_t nc = ad_hfree_.size();                  // expert sizes
    std::vector<std::vector<Cand>> cold((size_t) G_ * nc);   // [card][size]
    for (int il = 0; il < N_LAYER; ++il) {
        if (ffn_of(il) != FFN_MOE) continue;
        const Layer& L0 = cards_[0].L[(size_t) il];
        for (int e = 0; e < N_EXPERT; ++e) {
            const size_t k = (size_t) il * N_EXPERT + (size_t) e;
            ad_score_[k] = ad_score_[k] * dk + (float) ad_cnt_[k];
            ad_cnt_[k] = 0;
            if (L0.hslot[(size_t) e] >= 0 && !ad_busy_[k] && ad_score_[k] > ad_gain_) hot.push_back({ad_score_[k], il, e});
        }
        for (auto& c : cards_) {
            static const bool all = !std::getenv("NC_ADAPT_BORROWED") || std::atoi(std::getenv("NC_ADAPT_BORROWED")) != 0;
            const int lim = c.pf.on && !all ? c.pf.borrow0 : c.n_slots;
            const Layer& L = c.L[(size_t) il];
            for (int e = 0; e < N_EXPERT; ++e) {
                const int sl = L.slot_h[(size_t) e];
                const size_t k = (size_t) il * N_EXPERT + (size_t) e;
                if (sl >= 0 && sl < lim && !ad_busy_[k]) cold[(size_t) c.idx * nc + (size_t) ad_cls_[il]].push_back({ad_score_[k], il, e});
            }
        }
    }
    size_t nfree = 0; for (const auto& v : ad_hfree_) nfree += v.size();
    if (hot.empty() || nfree == 0) return done();
    std::vector<int> room((size_t) G_);
    size_t total_room = 0;
    for (int g = 0; g < G_; ++g) {
        room[(size_t) g] = std::max(0, std::min(ad_swaps_, ad_inflight_ - inflight[(size_t) g]));
        total_room += (size_t) room[(size_t) g];
    }
    const size_t nh = std::min(hot.size(), std::min(total_room, nfree) * (nc > 1 ? 4 : 1));   // more sizes: some of the hottest may find no partner
    if (nh == 0) return done();
    std::partial_sort(hot.begin(), hot.begin() + (long) nh, hot.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    for (size_t q = 0; q < cold.size(); ++q) {
        auto& v = cold[q];
        const size_t n = std::min(v.size(), (size_t) room[q / nc]);
        std::partial_sort(v.begin(), v.begin() + (long) n, v.end(), [](const Cand& a, const Cand& b) { return a.s < b.s; });
        v.resize(n);
    }
    std::vector<size_t> ci(cold.size(), 0);
    for (size_t i = 0; i < nh; ++i) {
        const size_t cls = (size_t) ad_cls_[hot[i].il];
        auto& hfree = ad_hfree_[cls];
        if (hfree.empty()) continue;
        auto at = [&](int k) { return (size_t) k * nc + cls; };
        int g = -1;
        for (int k = 0; k < G_; ++k)
            if (room[(size_t) k] > 0 && ci[at(k)] < cold[at(k)].size() && (g < 0 || cold[at(k)][ci[at(k)]].s < cold[at(g)][ci[at(g)]].s)) g = k;
        if (g < 0) continue;
        const Cand v = cold[at(g)][ci[at(g)]];
        if (hot[i].s < v.s + ad_gain_) continue;
        ++ci[at(g)];
        --room[(size_t) g];
        Card& c = cards_[(size_t) g];
        AdJob b;
        b.g = g; b.hl = hot[i].il; b.he = hot[i].e; b.vl = v.il; b.ve = v.e; b.stage = 0;
        b.hs = cards_[0].L[(size_t) b.hl].hslot[(size_t) b.he];
        b.vs = c.L[(size_t) b.vl].slot_h[(size_t) b.ve];
        const bool copied = c.pf.on && b.vs >= c.pf.borrow0;   // the victim's bytes are in RAM already
        if (copied) b.hf = -1; else { b.hf = hfree.back(); hfree.pop_back(); }
        ad_busy_[(size_t) b.hl * N_EXPERT + (size_t) b.he] = 1;
        ad_busy_[(size_t) b.vl * N_EXPERT + (size_t) b.ve] = 1;
        CK(cudaSetDevice(c.dev));
        auto& evs = ad_evfree_[(size_t) g];
        if (evs.empty()) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); evs.push_back(e); }
        b.ev = evs.back();
        evs.pop_back();
        if (copied) {
            int& bc = bc_[(size_t) b.vl * N_EXPERT + (size_t) b.ve];
            hs_dirty_[(size_t) b.vl] = 1; cards_[0].L[(size_t) b.vl].hslot[(size_t) b.ve] = bc; bc = -1;
            c.L[(size_t) b.vl].slot_h[(size_t) b.ve] = -1;
            for (auto& d : cards_) d.L[(size_t) b.vl].on_gpu[(size_t) b.ve] = 0;
            touched[(size_t) g][(size_t) b.vl] = 1;
            CK(cudaMemcpyAsync(c.pool + (size_t) b.vs * UNIT, hpool_ + (size_t) b.hs * UNIT, (size_t) xs_[b.hl].lay.bytes(), cudaMemcpyHostToDevice, ad_st_[(size_t) g]));
            b.stage = 1;
            flipped = true;
        } else
        CK(cudaMemcpyAsync(hpool_ + (size_t) b.hf * UNIT, c.pool + (size_t) b.vs * UNIT, (size_t) xs_[b.vl].lay.bytes(), cudaMemcpyDeviceToHost,
                           ad_st_[(size_t) g]));
        CK(cudaEventRecord(b.ev, ad_st_[(size_t) g]));
        ad_jobs_.push_back(b);
    }
    done();
}
