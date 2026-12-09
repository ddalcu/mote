// qsa_select (kernels/qsa_select.metal): QSA's pick for one row per workgroup of 256 threads: the BUDGET / RATIO
// best-scoring whole blocks, the lower index on a tie (torch.topk), written to sel in index order. Exact, in three
// passes over the scores, one per radix digit (11, 11 and 10 bits): the workgroup histograms a digit of the score bits
// (scores are >= 0, so their bits order as they do) among the scores still tied with the cut on the digits above, and
// steps the cut down a digit. Then every score above the cut is in, and the first few equal to it. A row with no more
// blocks than the pick attends them all and leaves sel alone. Macros: BUDGET, RATIO, SCAP.
// Buffers: 0 scores, 1 sel, 2 the control block.

@group(0) @binding(0) var<storage, read_write> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> sel: array<u32>;
@group(0) @binding(2) var<storage, read_write> ctl: array<u32>;

var<workgroup> bins: array<atomic<u32>, 2048>;
var<workgroup> found: array<u32, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let m = grp.x;
    let seen = ctl[CTL_POS] + m + 1u;
    let blocks = uniform_word(tid, seen / RATIO);
    let picked = min(blocks, BUDGET / RATIO);
    if (m >= uniform_word(tid, ctl[CTL_N]) || picked == blocks) {
        return;
    }
    let base = m * SCAP;
    // The cut: the bits of the last score in. `want` scores are still to take among those matching its digits so far.
    var cut = 0u;
    var want = picked;
    for (var radix_pass = 0u; radix_pass < 3u; radix_pass++) {
        var shift = 0u;
        // The bits settled by the passes above (a runtime shift: WGSL does not const-fold one that drops bits).
        var ones = 0xFFFFFFFFu;
        var mask = 1023u;
        var settled = ones << 10u;
        if (radix_pass == 0u) {
            shift = 21u;
            mask = 2047u;
            settled = 0u;
        } else if (radix_pass == 1u) {
            shift = 10u;
            mask = 2047u;
            settled = ones << 21u;
        }
        for (var i = 0u; i < 8u; i++) {
            atomicStore(&bins[tid * 8u + i], 0u);
        }
        workgroupBarrier();
        for (var i = tid; i < blocks; i += 256u) {
            let bits = bitcast<u32>(scores[base + i]);
            if ((bits & settled) == cut) {
                atomicAdd(&bins[(bits >> shift) & mask], 1u);
            }
        }
        workgroupBarrier();
        var mine: array<u32, 8>;
        var total = 0u;
        for (var i = 0u; i < 8u; i++) {
            mine[i] = atomicLoad(&bins[tid * 8u + i]);
            total += mine[i];
        }
        let pre = wg_prefix(tid, total);
        // The counts of the threads after this one: the scores in higher digits than this thread's bins.
        let over = pre.y - pre.x;
        if (over < want && want <= over + total) {
            var count = over;
            for (var i = 8u; i > 0u; i--) {
                if (count + mine[i - 1u] >= want) {
                    found[0] = tid * 8u + i - 1u;
                    found[1] = count;
                    break;
                }
                count += mine[i - 1u];
            }
        }
        workgroupBarrier();
        cut |= found[0] << shift;
        want -= found[1];
        workgroupBarrier();
    }

    // Slices in thread order: a thread's slice of the blocks, its picks counted over the threads before.
    let per = (blocks + 255u) / 256u;
    let lo = min(tid * per, blocks);
    let hi = min(lo + per, blocks);
    var gt = 0u;
    var eq = 0u;
    for (var i = lo; i < hi; i++) {
        let bits = bitcast<u32>(scores[base + i]);
        gt += u32(bits > cut);
        eq += u32(bits == cut);
    }
    let pg = wg_prefix(tid, gt);
    let pe = wg_prefix(tid, eq);
    var o = m * (BUDGET / RATIO) + (pg.x - gt) + min(pe.x - eq, want);
    var e = pe.x - eq;
    for (var i = lo; i < hi; i++) {
        let bits = bitcast<u32>(scores[base + i]);
        if (bits > cut || (bits == cut && e < want)) {
            sel[o] = i;
            o += 1u;
        }
        e += u32(bits == cut);
    }
}
