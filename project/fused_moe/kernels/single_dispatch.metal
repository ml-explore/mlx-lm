    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;
    const int TGS = 32 * NSG;

    const int R     = dims[0];
    const int H     = dims[1];
    const int I     = dims[2];
    const int K     = dims[3];
    const int P     = dims[4];
    const int SLOTS = dims[5];
    const int NPREP = dims[6];
    const int NP    = dims[7];
    const int NT1 = I / 8;
    const int NT2 = H / 8;
    const int N1 = NPREP;
    const int N2 = N1 + SLOTS * NT1;
    const int N3 = N2 + SLOTS * NT2;

    threadgroup float Cs[NSG * 2 * 64];
    threadgroup float probe[NSG * 64];
    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];
    threadgroup int item_sh;

    device atomic_int* ctr = (device atomic_int*)(ctr_in);
    device atomic_int* err = ctr + CTR_ERROR;

    if (VARIANT == 0) {
        // v8: claim items from a queue, gate/up waits for prep, down waits for its expert's gate/up tiles
        if (tid == 0) item_sh = atomic_fetch_add_explicit(ctr + CTR_QUEUE, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int item = item_sh;
        if (item < N1) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
            sd_publish(ctr + CTR_PREP, tid);
        } else if (item < N2) {
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            const int slot = (item - N1) / NT1;
            const int o0 = ((item - N1) % NT1) * 8;
            if (slot < tbl[0]) {
                sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, o0, tbl, K, H, I, xa,
                    wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
                sd_publish(ctr + CTR_READY + slot, tid);
            }
        } else if (item < N3) {
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            const int slot = (item - N2) / NT2;
            const int o0 = ((item - N2) % NT2) * 8;
            if (slot < tbl[0]) {
                sd_wait(ctr + CTR_READY + slot, NT1, err, tid);
                sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, o0, tbl, K, I, H, hg,
                    wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
            }
        }
    } else if (VARIANT == 2) {
        // v10: same queue, but each expert's down tiles come right after its gate/up tiles
        if (tid == 0) item_sh = atomic_fetch_add_explicit(ctr + CTR_QUEUE, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int item = item_sh;
        if (item < N1) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
            sd_publish(ctr + CTR_PREP, tid);
        } else if (item < N3) {
            int kind, slot, tile;
            const int r = item - N1;
            // Map the item to expert g's gate/up tiles followed by expert g - 1's down tiles
            const int G = NT1 + NT2;
            if (r < NT1) { kind = 0; slot = 0; tile = r; }
            else {
                const int r2 = r - NT1;
                const int g = 1 + r2 / G;
                const int t = r2 % G;
                if (g < SLOTS) {
                    if (t < NT1) { kind = 0; slot = g; tile = t; }
                    else         { kind = 1; slot = g - 1; tile = t - NT1; }
                } else { kind = 1; slot = SLOTS - 1; tile = r2 - (SLOTS - 1) * G; }
            }
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            if (slot < tbl[0]) {
                if (kind == 0) {
                    sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, tile * 8, tbl, K, H, I, xa,
                        wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
                    sd_publish(ctr + CTR_READY + slot, tid);
                } else {
                    sd_wait(ctr + CTR_READY + slot, NT1, err, tid);
                    sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, tile * 8, tbl, K, I, H, hg,
                        wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
                }
            }
        }
    } else {
        // v9: persistent threadgroups loop over each phase and meet at a grid-wide barrier
        for (int item = (int)tg; item < N1; item += NP) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
        }
        sd_publish(ctr + CTR_BARRIER, tid);
        sd_wait(ctr + CTR_BARRIER, NP, err, tid);
        const int ns = tbl[0];
        for (int item = N1 + (int)tg; item < N2; item += NP) {
            const int slot = (item - N1) / NT1;
            if (slot < ns) {
                sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, ((item - N1) % NT1) * 8, tbl, K, H, I, xa,
                    wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
            }
        }
        sd_publish(ctr + CTR_BARRIER, tid);
        sd_wait(ctr + CTR_BARRIER, 2 * NP, err, tid);
        for (int item = N2 + (int)tg; item < N3; item += NP) {
            const int slot = (item - N2) / NT2;
            if (slot < ns) {
                sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, ((item - N2) % NT2) * 8, tbl, K, I, H, hg,
                    wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
            }
        }
    }
