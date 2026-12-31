// Bank pages grow down from the fixed prompt workspace. Reclaim whole experts,
// never partially overwrite a live one. All transfers are between rounds.
void Engine::bank_resize(int pages) {
    if (!o_.bank_hot) return;
    if (pages < 0 || pages > page_count()) throw std::runtime_error("bank page range");
    // Round to 4096 tokens so sequential decoding does not drain swaps every 64 tokens.
    pages = std::min(page_count(), (pages+63)/64*64);
    if (pages == bank_pages_) return;
    if (pf_restoring_) pf_restore_poll(true);
    // Finish both stages of every in-flight swap before changing ownership.
    while (!ad_jobs_.empty()) {
        for (auto& c: cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(ad_st_[c.idx])); }
        adapt(true);
    }
    for (auto& c: cards_) {
        CK(cudaSetDevice(c.dev));
        const int top = c.pf.borrow0, mlow = top - c.mirror_slots;             // the mirror covers units [mlow, top)
        const int edge = top - (int)((c.bank.bytes(pages)+UNIT-1) / UNIT);     // the banks reach down to this unit
        const int old = c.displaced.empty() ? top : c.displaced.back().slot;
        bool touched[N_LAYER]={};
        auto flip = [&](const Card::Displaced& d, bool out) {
            touched[d.il]=true;
            c.L[d.il].slot_h[d.e]=out ? -1 : d.slot;
            hs_dirty_[(size_t) d.il] = 1; cards_[0].L[d.il].hslot[d.e]=out ? c.mirror_base+d.slot-mlow : -1;
            for (auto& x: cards_) x.L[d.il].on_gpu[d.e]=!out;
            if (!ad_busy_.empty()) ad_busy_[(size_t)d.il*N_EXPERT+d.e]=out;
        };
        if (edge < old) {        // the banks grow: every expert that ends above the edge moves to the mirror
            std::vector<Card::Displaced> add;
            for (int il=0; il<N_LAYER; ++il) if (ffn_of(il)==FFN_MOE) {
                const auto& slots = c.L[il].slot_h;
                for (int e=0; e<N_EXPERT; ++e) if (slots[e]>=0 && slots[e]<top && slots[e]+xs_[il].units>edge) add.push_back({il,e,slots[e]});
            }
            if (add.empty()) continue;
            std::sort(add.begin(),add.end(),[](const Card::Displaced& a,const Card::Displaced& b) { return a.slot>b.slot; });
            const int low = add.back().slot;
            if (low < mlow || low < 0) throw std::runtime_error("bank exceeds pool");
            CK(cudaMemcpyAsync(c.mirror+(size_t)(low-mlow)*UNIT,c.pool+(size_t)low*UNIT,(size_t)(old-low)*UNIT,cudaMemcpyDeviceToHost,c.st));
            for (const auto& d: add) { flip(d,true); c.displaced.push_back(d); }
        } else {                 // they shrink: the experts that fit below the edge again come back
            int end = old;
            while (!c.displaced.empty() && c.displaced.back().slot+xs_[c.displaced.back().il].units<=edge) {
                const auto d = c.displaced.back(); c.displaced.pop_back();
                flip(d,false); end = d.slot+xs_[d.il].units;
            }
            if (end == old) continue;
            CK(cudaMemcpyAsync(c.pool+(size_t)old*UNIT,c.mirror+(size_t)(old-mlow)*UNIT,(size_t)(end-old)*UNIT,cudaMemcpyHostToDevice,c.st));
        }
        for (int il=0; il<N_LAYER; ++il) if (touched[il])
            CK(cudaMemcpyAsync(c.L[il].slot,c.L[il].slot_h.data(),N_EXPERT*sizeof(int),cudaMemcpyHostToDevice,c.st));
    }
    for (auto& c: cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
    if (pages > cards_[0].bank.hot_pages && bank_pages_ <= cards_[0].bank.hot_pages)
        std::fprintf(stderr,"INFO mapped KV overflow at %d allocated tokens\n", pages*KV_PAGE);
    bank_pages_=pages;
    pf_tables_dirty_=true;
}

// The trunk's cache is replicated. Park card zero's copy and the MTP layer,
// then fan out that copy to every replica on restore.
void Engine::bank_transfer(const int* pages,int n,uint8_t* blob,int nb,bool save) {
    for (auto& c: cards_) {
        if (save && c.idx!=0) break;
        CK(cudaSetDevice(c.dev));
        CK(cudaMemcpyAsync(c.pgl,pages,sizeof(int)*(size_t)n,cudaMemcpyHostToDevice,c.st));
        Banks b=c.bank;
        for (int i=0; i<b.layers; ++i) {
            b.layer=i;
            k_bank_park<<<n,256,0,c.st>>>(b,c.pgl,reinterpret_cast<Q8Page*>(blob)+(size_t)i*nb,save);
        }
    }
    for (auto& c: cards_) { CK(cudaSetDevice(c.dev)); CK(cudaStreamSynchronize(c.st)); }
}

// Optional pre-readiness test. Fill *all* slots before reading any of them,
// check each copy against a reproducible pattern, then give the memory back.
// Uses parking RAM as a reusable transfer buffer, without reading model data.
void Engine::bank_test(uint8_t* buf, size_t cap) {
    const size_t span=kv_page_bytes()*mp_;
    if (!o_.bank_hot || cap<span) throw std::runtime_error("bank test needs a full slot of parking RAM");
    for (auto& c: cards_) {
        CK(cudaSetDevice(c.dev));
        CK(cudaMemsetAsync(c.pgl,0,sizeof(int),c.st));
        k_test_fp4_bf<<<dim3(256,256),256,0,c.st>>>(c.pgl);
        CK(cudaStreamSynchronize(c.st));
        int errors=0;
        CK(cudaMemcpy(&errors,c.pgl,sizeof(int),cudaMemcpyDeviceToHost));
        if (errors) throw std::runtime_error("MXFP4 to BF16 table mismatch");
    }
    std::fprintf(stderr,"BANK TEST: every exponent and 4-nibble combination matches BF16 reference on all cards\n");
    bank_resize(page_count());
    std::vector<int> pages(mp_);
    auto pattern=[&](int slot, size_t j) {
        return mix64((uint64_t)slot*span + j);
    };
    for (int s=0; s<S_; ++s) {
        for (int i=0;i<mp_;++i) pages[i]=i*S_+s;
        set_pages(s,pages);
        uint64_t* data=reinterpret_cast<uint64_t*>(buf);
        #pragma omp parallel for
        for (long long j=0;j<(long long)(span/8);++j) data[j]=pattern(s,j);
        kv_load(pages.data(),mp_,buf);
    }
    sync_pt();
    for (auto& c: cards_) {
        CK(cudaSetDevice(c.dev));
        for (int s=0;s<S_;++s) {
            for (int i=0;i<mp_;++i) pages[i]=i*S_+s;
            const size_t len=sizeof(Q8Page)*mp_*c.bank.layers;
            std::memset(buf,0,len);
            CK(cudaMemcpyAsync(c.pgl,pages.data(),mp_*sizeof(int),cudaMemcpyHostToDevice,c.st));
            Banks b=c.bank;
            for (int l=0;l<b.layers;++l) {
                b.layer=l;
                k_bank_park<<<mp_,256,0,c.st>>>(b,c.pgl,reinterpret_cast<Q8Page*>(buf)+(size_t)l*mp_,true);
            }
            CK(cudaStreamSynchronize(c.st));
            size_t errors=0;
            const uint64_t* data=reinterpret_cast<const uint64_t*>(buf);
            #pragma omp parallel for reduction(+:errors)
            for (long long j=0;j<(long long)(len/8);++j) errors+=data[j]!=pattern(s,j);
            if (errors) throw std::runtime_error("KV bank round trip mismatch");
        }
        std::fprintf(stderr,"BANK TEST card %d: %d x %d tokens, %d layers, all bytes match\n",c.idx,S_,o_.ctx,c.bank.layers);
    }
    bank_resize(0);
    std::fill(pt_.begin(),pt_.end(),0);
    pt_dirty_=true;
    // Compare the GPU selection, including ties, with an independent sort.
    auto& c=cards_[0]; CK(cudaSetDevice(c.dev));
    for (int n: {2048,2049,3101,4096,8193,65535,262144}) {
        if (n>o_.ctx) continue;
        for (int m: {1,7,1000000}) {
            std::vector<float> sc(n);
            std::vector<int> idx(n), out(IDX_TOPK);
            for(int i=0;i<n;++i) { idx[i]=i; sc[i]=(int)(mix64(i)%m)-m/2; }
            std::stable_sort(idx.begin(),idx.end(),[&](int i,int j){ return sc[i]>sc[j]; });
            idx.resize(IDX_TOPK); std::sort(idx.begin(),idx.end());
            CK(cudaMemcpy(c.isc,sc.data(),n*sizeof(float),cudaMemcpyHostToDevice));
            k_idx_topk<<<1,1024>>>(c.isc,n,c.isel,n-1,nullptr);
            CK(cudaMemcpy(out.data(),c.isel,IDX_TOPK*sizeof(int),cudaMemcpyDeviceToHost));
            if (idx!=out) throw std::runtime_error("indexer top-k mismatch");
        }
    }
    std::fprintf(stderr,"BANK TEST: sorted top-k and ties match CPU\n");
}
