// Structural and indexing ops for value types that F32 cannot hold: 64-bit integers as uvec2
// (v4_ops.comp) and F64 (f64_ops.comp). Before including this, define the value type T and
//   T exact_load_a(uint i), exact_load_b(uint i), exact_load_c(uint i)
//   void exact_store(uint i, T v)
//   T exact_add(T x, T y)                            // for FOLD
//   void exact_store_index(uint i, uint j)           // stores an ARGMAX or ARGMIN index
//   T exact_zero(), exact_one(), exact_fill()        // exact_fill is the PAD constant
//   void exact_reduce_step(uint op, inout T acc, inout uint acc_j, T v, uint j)
//   T exact_mean(T sum, uint n)
//   T exact_prod(T acc, uint acc_j)                  // for REDUCE_PROD, acc_j is not an index
//   bool exact_index(uint i, uint limit, out uint j) // index operand b, false if out of range

T exact_window(VkOpSpec sp, uint i, bool fold) {
    uint h = sp.dims[1].x, w = sp.dims[2].x, channels = sp.dims[3].x;
    uint kh = sp.left[0].x, kw = sp.left[1].x;
    uint sh = sp.left[2].x, ph = sp.left[3].x, sw = sh, pw = ph, dh = 1u, dw = 1u;
    if ((sp.left[4].x | sp.left[5].x | sp.left[6].x | sp.left[7].x) != 0u) {
        sw = sp.left[4].x != 0u ? sp.left[4].x : sh;
        pw = sp.left[5].x;
        dh = max(sp.left[6].x, 1u);
        dw = max(sp.left[7].x, 1u);
    }
    uint rows = sp.rows.x, cols = sp.cols.x;
    uint c = i % channels;
    i /= channels;
    if (!fold) {
        uint dx = i % kw;
        uint dy = (i / kw) % kh;
        uint patch_idx = i / (kw * kh);
        uint x = (patch_idx % cols) * sw + dx * dw;
        uint y = ((patch_idx / cols) % rows) * sh + dy * dh;
        uint batch = patch_idx / cols / rows;
        if (x < pw || y < ph || x - pw >= w || y - ph >= h) return exact_zero();
        return exact_load_a(((batch * h + (y - ph)) * w + (x - pw)) * channels + c);
    }
    uint x = i % w + pw;
    uint y = (i / w) % h + ph;
    uint batch = i / w / h;
    T sum = exact_zero();
    for (uint dy = kh; dy-- > 0u;) { // the order of the other backends
        if (dy * dh > y) continue;
        uint r = (y - dy * dh) / sh;
        if ((y - dy * dh) % sh != 0u || r >= rows) continue;
        for (uint dx = kw; dx-- > 0u;) {
            if (dx * dw > x) continue;
            uint col = (x - dx * dw) / sw;
            if ((x - dx * dw) % sw != 0u || col >= cols) continue;
            uint patch_idx = (batch * rows + r) * cols + col;
            sum = exact_add(sum, exact_load_a(((patch_idx * kh + dy) * kw + dx) * channels + c));
        }
    }
    return sum;
}

shared T s_best[256]; // each lane's best value of the slice, and its index
shared uint s_best_j[256];

// Reduces part `i % parts` of the columns of slice `i / parts`, where parts is sp.rows. Runs as one
// invocation, or (split) as a workgroup whose lanes share the columns.
void exact_reduce(VkOpSpec sp, uint op, uint i, bool split) {
    uint parts = sp.rows.x, cols = sp.cols.x, inner = sp.inner.x, start = row_start(i / parts, cols, inner);
    uint len = (cols + parts - 1u) / parts, from = i % parts * len, to = min(from + len, cols);
    uint t = split ? gl_LocalInvocationIndex : 0u, step = split ? WG_SIZE : 1u;
    from += t;
    bool is_sum = op == OP_SUM || op == OP_MEAN, is_prod = op == OP_REDUCE_PROD, is_fold = is_sum || is_prod;
    T acc = is_sum ? exact_zero() : exact_one();
    uint acc_j = is_prod ? 0u : from;
    if (!is_fold && from < to) acc = exact_load_a(start + from * inner);
    for (uint j = is_fold ? from : from + step; j < to; j += step) {
        exact_reduce_step(op, acc, acc_j, exact_load_a(start + j * inner), is_prod ? 0u : j);
    }
    if (split) {
        s_best[t] = acc;
        s_best_j[t] = acc_j;
        barrier();
        for (uint n = 1u; n < WG_SIZE; n <<= 1u) {
            if ((t & (2u * n - 1u)) == 0u && (is_fold || from + n < to)) {
                exact_reduce_step(op, acc, acc_j, s_best[t + n], s_best_j[t + n]);
                s_best[t] = acc;
                s_best_j[t] = acc_j;
            }
            barrier();
        }
        if (t != 0u) return;
    }
    if (op == OP_ARGMAX || op == OP_ARGMIN) exact_store_index(i, acc_j);
    else if (is_prod) exact_store(i, exact_prod(acc, acc_j));
    else exact_store(i, op == OP_MEAN ? exact_mean(acc, sp.right[0].x) : acc); // right[0]: the slice's length
}

// Handles one output element of the other ops.
void exact_op(VkOpSpec sp, uint op, uint i) {
    if (op == OP_UNFOLD || op == OP_FOLD) {
        exact_store(i, exact_window(sp, i, op == OP_FOLD));
        return;
    }
    uint inner = sp.inner.x, cols = sp.cols.x, axis = sp.left[0].x;
    uint k = i % inner, j = i / inner % cols, o = i / inner / cols;
    uint idx = 0u;
    if (op == OP_SLICE) {
        exact_store(i, exact_load_a((o * axis + sp.left[1].x + j * sp.left[2].x) * inner + k));
    } else if (op == OP_CONCAT) {
        exact_store(i, j < axis ? exact_load_a((o * axis + j) * inner + k)
                                : exact_load_b((o * sp.left[1].x + (j - axis)) * inner + k));
    } else if (op == OP_PAD) {
        uint before = axis, mode = sp.left[2].x, out_cols = before + cols + sp.left[1].x;
        j = i / inner % out_cols;
        o = i / inner / out_cols;
        uint src = j - before;
        if (j < before || j >= before + cols) {
            if (mode == PAD_CONSTANT) { exact_store(i, exact_fill()); return; }
            if (mode == PAD_REFLECT) src = j < before ? before - j : 2u * cols - 2u - (j - before);
            else src = j < before ? 0u : cols - 1u;
        }
        exact_store(i, exact_load_a((o * cols + src) * inner + k));
    } else if (op == OP_GATHER_AXIS || op == OP_INDEX_SELECT) {
        bool ok = exact_index(op == OP_GATHER_AXIS ? i : j, axis, idx);
        exact_store(i, ok ? exact_load_a((o * axis + idx) * inner + k) : exact_zero());
    }
}

// SCATTER_ADD / INDEX_ADD: finds the output element that update i goes to.
bool exact_target(VkOpSpec sp, uint op, uint i, out uint to) {
    uint inner = sp.inner.x, cols = sp.cols.x, axis = sp.left[0].x;
    uint j = i / inner % cols, o = i / inner / cols, idx;
    bool ok = exact_index(op == OP_SCATTER_ADD ? i : j, axis, idx);
    to = (o * axis + idx) * inner + i % inner;
    return ok;
}
