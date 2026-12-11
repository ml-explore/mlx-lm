    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    const int IN  = dims[0];
    const int OUT = dims[1];
    const int K   = dims[2];
    const int NT  = dims[4];

    threadgroup float probe[NSG][64];

    // Each threadgroup handles one (distinct expert, 8-output tile)
    const int slot = (int)tg / NT;
    const int o0 = ((int)tg % NT) * 8;
    if (slot >= tbl[0] || o0 >= OUT) return;

    const int e   = tbl[1 + slot];
    const int cnt = tbl[65 + slot];
    int pr[8];
    for (int i = 0; i < 8; i++) pr[i] = (i < cnt) ? tbl[129 + slot * 8 + i] : 0;

    // Find which 8x8 tile elements this lane holds by loading a matrix of known values
    probe[sg][lane] = (float)lane;
    probe[sg][lane + 32] = (float)(lane + 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Pm;
    simdgroup_load(Pm, &probe[sg][0], 8);
    const int pe0 = (int)Pm.thread_elements()[0];
    const int pe1 = (int)Pm.thread_elements()[1];
    const int k0 = pe0 >> 3, n0 = pe0 & 7;
    const int k1 = pe1 >> 3, n1 = pe1 & 7;

    constexpr int  PER  = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int  WPE  = 8 / PER;
    const int WPR = IN / PER;
    const int GPR = IN / GS;
    const size_t row0 = (size_t)e * (size_t)OUT + (size_t)(o0 + n0);
    const size_t row1 = (size_t)e * (size_t)OUT + (size_t)(o0 + n1);

    threadgroup CT Cs[NSG][2][64];

    const device uint32_t* wg0 = wq_g + row0 * WPR;
    const device uint32_t* wg1 = wq_g + row1 * WPR;
    const device uint32_t* wu0 = wq_u + row0 * WPR;
    const device uint32_t* wu1 = wq_u + row1 * WPR;

    simdgroup_matrix<CT, 8, 8> Cg = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);
    simdgroup_matrix<CT, 8, 8> Cu = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);
    simdgroup_matrix<MT, 8, 8> A;
    simdgroup_matrix<MT, 8, 8> Bg;
    simdgroup_matrix<MT, 8, 8> Bu;

    const int NB = IN / 64;
    uint ng0[WPE], ng1[WPE], nu0[WPE], nu1[WPE];
    MT nsg0 = 0, nbg0 = 0, nsg1 = 0, nbg1 = 0, nsu0 = 0, nbu0 = 0, nsu1 = 0, nbu1 = 0;

    // Split-K: simdgroup sg takes 64-column blocks sg, sg + NSG, ..., starting with a prefetch of the first
    int b = (int)sg;
    if (b < NB) {
        const int c0 = b * 64 + 8 * k0;
        const int c1 = b * 64 + 8 * k1;
        for (int w = 0; w < WPE; w++) {
            ng0[w] = wg0[c0 / PER + w]; ng1[w] = wg1[c1 / PER + w];
            nu0[w] = wu0[c0 / PER + w]; nu1[w] = wu1[c1 / PER + w];
        }
        nsg0 = static_cast<MT>(s_g[row0 * GPR + c0 / GS]); nbg0 = static_cast<MT>(b_g[row0 * GPR + c0 / GS]);
        nsg1 = static_cast<MT>(s_g[row1 * GPR + c1 / GS]); nbg1 = static_cast<MT>(b_g[row1 * GPR + c1 / GS]);
        nsu0 = static_cast<MT>(s_u[row0 * GPR + c0 / GS]); nbu0 = static_cast<MT>(b_u[row0 * GPR + c0 / GS]);
        nsu1 = static_cast<MT>(s_u[row1 * GPR + c1 / GS]); nbu1 = static_cast<MT>(b_u[row1 * GPR + c1 / GS]);
    }
    for (; b < NB; b += NSG) {
        const int kc = b * 64;
        uint qg0[WPE], qg1[WPE], qu0[WPE], qu1[WPE];
        for (int w = 0; w < WPE; w++) { qg0[w] = ng0[w]; qg1[w] = ng1[w]; qu0[w] = nu0[w]; qu1[w] = nu1[w]; }
        const MT sg0 = nsg0, bg0 = nbg0, sg1 = nsg1, bg1 = nbg1;
        const MT su0 = nsu0, bu0 = nbu0, su1 = nsu1, bu1 = nbu1;

        // Load the next block's weights while this block is multiplied
        const int bn = b + NSG;
        if (bn < NB) {
            const int c0 = bn * 64 + 8 * k0;
            const int c1 = bn * 64 + 8 * k1;
            for (int w = 0; w < WPE; w++) {
                ng0[w] = wg0[c0 / PER + w]; ng1[w] = wg1[c1 / PER + w];
                nu0[w] = wu0[c0 / PER + w]; nu1[w] = wu1[c1 / PER + w];
            }
            nsg0 = static_cast<MT>(s_g[row0 * GPR + c0 / GS]); nbg0 = static_cast<MT>(b_g[row0 * GPR + c0 / GS]);
            nsg1 = static_cast<MT>(s_g[row1 * GPR + c1 / GS]); nbg1 = static_cast<MT>(b_g[row1 * GPR + c1 / GS]);
            nsu0 = static_cast<MT>(s_u[row0 * GPR + c0 / GS]); nbu0 = static_cast<MT>(b_u[row0 * GPR + c0 / GS]);
            nsu1 = static_cast<MT>(s_u[row1 * GPR + c1 / GS]); nbu1 = static_cast<MT>(b_u[row1 * GPR + c1 / GS]);
        }
        // Dequantize weights straight into tile registers and multiply-accumulate 8x8 tiles
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            Bg.thread_elements()[0] = static_cast<MT>((qg0[wi] >> sh) & MASK) * sg0 + bg0;
            Bg.thread_elements()[1] = static_cast<MT>((qg1[wi] >> sh) & MASK) * sg1 + bg1;
            Bu.thread_elements()[0] = static_cast<MT>((qu0[wi] >> sh) & MASK) * su0 + bu0;
            Bu.thread_elements()[1] = static_cast<MT>((qu1[wi] >> sh) & MASK) * su1 + bu1;
            simdgroup_load(A, xa + kc + t * 8, IN);
            simdgroup_multiply_accumulate(Cg, A, Bg, Cg);
            simdgroup_multiply_accumulate(Cu, A, Bu, Cu);
        }
    }
    simdgroup_store(Cg, &Cs[sg][0][0], 8);
    simdgroup_store(Cu, &Cs[sg][1][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sum the simdgroups' partial results, apply SiLU(gate) * up and write each routed row
    if (tid < 64) {
        float g = 0.0f, u = 0.0f;
        for (int s = 0; s < NSG; s++) { g += Cs[s][0][tid]; u += Cs[s][1][tid]; }
        const int r  = (int)tid >> 3;
        const int o  = o0 + ((int)tid & 7);
        const int op = (o & ~63) + (o & 7) * 8 + ((o & 63) >> 3);
        for (int i = 0; i < 8; i++) {
            if (i < cnt && pr[i] / K == r) {
                const size_t dst = ((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)op;
                hg[dst] = static_cast<MT>((g / (1.0f + metal::exp(-g))) * u);
            }
        }
    }
