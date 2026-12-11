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

    threadgroup CT Cs[NSG][64];

    const device uint32_t* wd0 = wq_d + row0 * WPR;
    const device uint32_t* wd1 = wq_d + row1 * WPR;
    const device MT* ha = hg + (size_t)slot * 8 * (size_t)IN;

    simdgroup_matrix<CT, 8, 8> C = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);
    simdgroup_matrix<MT, 8, 8> A;
    simdgroup_matrix<MT, 8, 8> B;

    const int NB = IN / 64;
    uint nd0[WPE], nd1[WPE];
    MT nsd0 = 0, nbd0 = 0, nsd1 = 0, nbd1 = 0;

    // Split-K: simdgroup sg takes 64-column blocks sg, sg + NSG, ..., starting with a prefetch of the first
    int b = (int)sg;
    if (b < NB) {
        const int c0 = b * 64 + 8 * k0;
        const int c1 = b * 64 + 8 * k1;
        for (int w = 0; w < WPE; w++) { nd0[w] = wd0[c0 / PER + w]; nd1[w] = wd1[c1 / PER + w]; }
        nsd0 = static_cast<MT>(s_d[row0 * GPR + c0 / GS]); nbd0 = static_cast<MT>(b_d[row0 * GPR + c0 / GS]);
        nsd1 = static_cast<MT>(s_d[row1 * GPR + c1 / GS]); nbd1 = static_cast<MT>(b_d[row1 * GPR + c1 / GS]);
    }
    for (; b < NB; b += NSG) {
        const int kc = b * 64;
        uint qd0[WPE], qd1[WPE];
        for (int w = 0; w < WPE; w++) { qd0[w] = nd0[w]; qd1[w] = nd1[w]; }
        const MT sd0 = nsd0, bd0 = nbd0, sd1 = nsd1, bd1 = nbd1;

        // Load the next block's weights while this block is multiplied
        const int bn = b + NSG;
        if (bn < NB) {
            const int c0 = bn * 64 + 8 * k0;
            const int c1 = bn * 64 + 8 * k1;
            for (int w = 0; w < WPE; w++) { nd0[w] = wd0[c0 / PER + w]; nd1[w] = wd1[c1 / PER + w]; }
            nsd0 = static_cast<MT>(s_d[row0 * GPR + c0 / GS]); nbd0 = static_cast<MT>(b_d[row0 * GPR + c0 / GS]);
            nsd1 = static_cast<MT>(s_d[row1 * GPR + c1 / GS]); nbd1 = static_cast<MT>(b_d[row1 * GPR + c1 / GS]);
        }
        // Dequantize weights straight into tile registers and multiply-accumulate 8x8 tiles
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            B.thread_elements()[0] = static_cast<MT>((qd0[wi] >> sh) & MASK) * sd0 + bd0;
            B.thread_elements()[1] = static_cast<MT>((qd1[wi] >> sh) & MASK) * sd1 + bd1;
            simdgroup_load(A, ha + kc + t * 8, IN);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }
    simdgroup_store(C, &Cs[sg][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sum the simdgroups' partial results and write each (row, expert) output
    if (tid < 64) {
        float v = 0.0f;
        for (int s = 0; s < NSG; s++) v += Cs[s][tid];
        const int i = (int)tid >> 3;
        if (i < cnt) {
            y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + ((int)tid & 7))] = static_cast<OT>(v);
        }
    }
