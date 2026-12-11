    const uint gid = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg  = threadgroup_position_in_grid.x;
    const int R = dims[0];
    const int H = dims[1];
    const int P = dims[2];
    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];

    // Pad activations to 8 rows and permute columns within each 64-column block to match the tile layout
    if ((int)gid < 8 * H) {
        const int r = (int)gid / H;
        const int c = (int)gid % H;
        const int dst = (c & ~63) + (c & 7) * 8 + ((c & 63) >> 3);
        xa[r * H + dst] = (r < R) ? static_cast<MT>(x[r * H + c]) : (MT)0;
    }

    // Threadgroup 0 builds the task table: the distinct experts and the (row, expert) pairs routed to each
    if (tg == 0) {
        if ((int)tid < P) t_e[tid] = (int)idx[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < P) {
            int e = t_e[tid];
            int f = 1;
            for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
            t_first[tid] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < P && t_first[tid] != 0) {
            int s = 0;
            for (int q = 0; q < (int)tid; q++) s += t_first[q];
            slot_e[s] = t_e[tid];
            tbl[1 + s] = t_e[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int ns = 0;
        for (int q = 0; q < P; q++) ns += t_first[q];
        if (tid == 0) tbl[0] = ns;
        if ((int)tid < ns) {
            const int e = slot_e[tid];
            int c = 0;
            for (int q = 0; q < P; q++) {
                if (t_e[q] == e && c < 8) { tbl[129 + (int)tid * 8 + c] = q; c++; }
            }
            tbl[65 + (int)tid] = c;
        }
    }
