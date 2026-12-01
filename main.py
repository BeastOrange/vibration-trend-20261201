import bisect
import json
import math
import os


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(sorted_xs: list[float], q: float) -> float:
    n = len(sorted_xs)
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def mad_scale(xs: list[float], med: float | None = None) -> float:
    if len(xs) <= 1:
        return 0.0
    if med is None:
        med = median(xs)
    devs = [abs(x - med) for x in xs]
    return 1.4826 * median(devs)


def local_noise_scale(ys: list[float]) -> float:
    """Measure noise amplitude without trend bias via second differences."""
    n = len(ys)
    if n < 4:
        if n < 3:
            return 0.04
        diffs = [abs(ys[i + 1] - ys[i]) for i in range(n - 1)]
        return max(0.03, 1.4826 * median(diffs) / math.sqrt(2.0))
    d2 = [abs(ys[i + 1] - 2.0 * ys[i] + ys[i - 1]) for i in range(1, n - 1)]
    return max(0.03, 1.4826 * median(d2) / math.sqrt(6.0))


def detect_floor(ts: list[float], lvs: list[float]) -> list[bool]:
    """Identify low inactive floor readings via bimodal log-value separation."""
    n = len(ts)
    if n < 4:
        return [False] * n
    s = sorted(lvs)
    if s[-1] - s[0] < math.log(2.0):
        return [False] * n

    gaps = sorted(((s[k] - s[k - 1], k) for k in range(1, n)), reverse=True)
    cand_ks: set[int] = set()
    for g, k in gaps[:6]:
        if g >= math.log(1.45):
            cand_ks.add(k)

    total = sum(s)
    total_sq = sum(x * x for x in s)
    mean = total / n
    var = max(1e-12, total_sq / n - mean * mean)
    best_gain = -1.0
    best_k = -1
    lsum = 0.0
    for k in range(1, n):
        lsum += s[k - 1]
        rsum = total - lsum
        between = k * (n - k) / n * (lsum / k - rsum / (n - k)) ** 2
        if between > best_gain:
            best_gain = between
            best_k = k
    r2 = best_gain / (n * var)
    if best_k > 0:
        cand_ks.add(best_k)

    best_mask: list[bool] | None = None
    best_score = -1.0

    for k in sorted(cand_ks):
        gap = math.exp(s[k] - s[k - 1])
        thr = 0.5 * (s[k - 1] + s[k])
        lo_vals = s[:k]
        hi_vals = s[k:]
        lo_med = lo_vals[len(lo_vals) // 2]
        hi_med = hi_vals[len(hi_vals) // 2]
        med_ratio = math.exp(hi_med - lo_med)
        if med_ratio < 3.3:
            continue

        lo_max_gap = max((lo_vals[j] - lo_vals[j - 1] for j in range(1, len(lo_vals))), default=0.0)
        if lo_max_gap >= math.log(2.5) and k > 5:
            if any(c < k and math.exp(s[c] - s[c - 1]) >= 2.5 for c in cand_ks):
                continue

        is_lo = [lv < thr for lv in lvs]
        first_hi = n
        last_hi = -1
        max_hi_run = 0
        cur_hi = 0
        runs_lo_in_hi = 0
        in_lo = False
        saw_hi = False
        for i, fl in enumerate(is_lo):
            if not fl:
                if first_hi == n:
                    first_hi = i
                last_hi = i
                cur_hi += 1
                if cur_hi > max_hi_run:
                    max_hi_run = cur_hi
                if in_lo:
                    runs_lo_in_hi += 1
                    in_lo = False
                saw_hi = True
            else:
                cur_hi = 0
                if saw_hi:
                    in_lo = True
        if first_hi > last_hi:
            continue

        n_hi = n - k
        if n_hi <= 5 and max_hi_run == 1:
            continue
        if n_hi < 6 and max_hi_run < 3 and not (max_hi_run >= 2 and k <= 3 * n_hi):
            continue

        runs_between = runs_lo_in_hi

        hi_span = ts[last_hi] - ts[first_hi]
        if runs_between == 0:
            if first_hi == 0 and last_hi < n - 1:
                if gap < 2.5:
                    continue
            elif last_hi == n - 1 and first_hi > 0 and hi_span < 14.0 and n_hi > 5:
                if gap < 2.5:
                    continue
            elif first_hi > 0 and last_hi < n - 1 and hi_span < 14.0 and med_ratio >= 10.0:
                lo_spread = lo_vals[-1] - lo_vals[0]
                hi_spread = hi_vals[-1] - hi_vals[0]
                if not (lo_spread < 0.8 and hi_spread < 0.8):
                    continue
            else:
                continue
        else:
            if gap < 2.5 and not (r2 >= 0.85 and runs_between >= 3 and med_ratio >= 3.5):
                continue

        score = math.log(gap) + 0.5 * math.log(med_ratio) + (0.5 if runs_between >= 3 else 0.0)
        if score > best_score:
            best_score = score
            best_mask = is_lo

    return best_mask if best_mask is not None else [False] * n


def detect_glitches(act_lv: list[float]) -> list[bool]:
    """Flag isolated single-point active sensor glitches without touching 2+ point tails."""
    m = len(act_lv)
    is_glitch = [False] * m
    if m < 5:
        return is_glitch

    diffs = [abs(act_lv[i + 1] - act_lv[i]) for i in range(m - 1)]
    diff_med = median(diffs)
    thr = max(math.log(2.2), 5.0 * max(diff_med, 0.08))

    for i in range(1, m - 1):
        jl = act_lv[i] - act_lv[i - 1]
        jr = act_lv[i] - act_lv[i + 1]
        if jl * jr > 0.0:
            jump = min(abs(jl), abs(jr))
            neighbor_diff = abs(act_lv[i + 1] - act_lv[i - 1])
            if jump > thr and jump > 2.5 * max(neighbor_diff, 0.05):
                lo = max(0, i - 3)
                hi = min(m, i + 4)
                nbrs = [act_lv[j] for j in range(lo, hi) if j != i]
                nmed = median(nbrs)
                if abs(act_lv[i] - nmed) > thr:
                    is_glitch[i] = True

    med_head = median(act_lv[1:min(m, 6)])
    mad_head = max(mad_scale(act_lv[1:min(m, 6)], med_head), 0.06)
    if abs(act_lv[0] - med_head) > max(thr, 5.0 * mad_head):
        is_glitch[0] = True

    med_tail = median(act_lv[max(0, m - 6):m - 1])
    mad_tail = max(mad_scale(act_lv[max(0, m - 6):m - 1], med_tail), 0.06)
    if abs(act_lv[-1] - med_tail) > max(thr, 5.0 * mad_tail) and abs(act_lv[-2] - med_tail) <= 2.5 * mad_tail:
        is_glitch[-1] = True

    return is_glitch


def build_bins(ct: list[float], clv: list[float], max_bins: int = 100) -> list[tuple[float, float, int]]:
    """Aggregate clean active points into time bins using medians."""
    span = ct[-1] - ct[0]
    bin_w = max(1.0, span / max_bins)
    t0 = ct[0]
    bins: list[tuple[float, float, int]] = []
    cur_b = int((ct[0] - t0) / bin_w)
    ts_buf: list[float] = []
    ys_buf: list[float] = []
    for t, y in zip(ct, clv):
        b = int((t - t0) / bin_w)
        if b != cur_b:
            bins.append((median(ts_buf), median(ys_buf), len(ts_buf)))
            cur_b = b
            ts_buf = [t]
            ys_buf = [y]
        else:
            ts_buf.append(t)
            ys_buf.append(y)
    if ts_buf:
        bins.append((median(ts_buf), median(ys_buf), len(ts_buf)))
    return bins


def build_smooth_blocks(bins: list[tuple[float, float, int]], block_days: float = 7.0) -> list[tuple[float, float]]:
    """Aggregate bins into multi-day block means to average out weekly cycles and fast switching."""
    if not bins:
        return []
    t0 = bins[0][0]
    blocks: list[tuple[float, float]] = []
    cur_b = int((bins[0][0] - t0) / block_days)
    ts_buf: list[float] = []
    ys_buf: list[float] = []
    for t, y, _ in bins:
        b = int((t - t0) / block_days)
        if b != cur_b:
            blocks.append((sum(ts_buf) / len(ts_buf), sum(ys_buf) / len(ys_buf)))
            cur_b = b
            ts_buf = [t]
            ys_buf = [y]
        else:
            ts_buf.append(t)
            ys_buf.append(y)
    if ts_buf:
        if blocks and (ts_buf[-1] - ts_buf[0]) < 0.5 * block_days and len(ts_buf) <= 2:
            # Avoid partial trailing block aliasing a weekly cycle
            prev_t, prev_y = blocks[-1]
            # Weighted merge using approximate equal weight per bin
            blocks[-1] = (0.5 * (prev_t + sum(ts_buf) / len(ts_buf)), (prev_y * 4.0 + sum(ys_buf)) / (4.0 + len(ys_buf)))
        else:
            blocks.append((sum(ts_buf) / len(ts_buf), sum(ys_buf) / len(ys_buf)))
    return blocks


def check_confirmation(act_t: list[float], t_cut: float) -> bool:
    """Check RULES.txt pre/post counts and spans on full active timestamps."""
    idx = bisect.bisect_left(act_t, t_cut)
    if idx < 6 or (len(act_t) - idx) < 7:
        return False
    if act_t[idx - 1] - act_t[0] < 10.0:
        return False
    if act_t[-1] - act_t[idx] < 14.0:
        return False
    return True


def is_recurring_regime_mimic(bins: list[tuple[float, float, int]], bi: int, m1: float, m2: float, s2: float) -> bool:
    """Detect slow recurring level A->B->A->B where post merely revisits an earlier regime."""
    dy = m2 - m1
    if dy < 0.25:
        return False
    pre = bins[:bi]
    post = bins[bi:]

    high_thr = max(m1 + 0.65 * dy, m2 - max(0.12, 1.0 * s2))
    low_thr = min(m1 + 0.35 * dy, m2 - 0.25)

    earliest_high_end = -1
    j = 0
    for i in range(len(pre)):
        while j < len(pre) and pre[j][0] - pre[i][0] <= 7.0:
            j += 1
        win = [pre[u][1] for u in range(i, j)]
        if len(win) >= 4 and (pre[j - 1][0] - pre[i][0]) >= 3.5 and median(win) >= high_thr:
            earliest_high_end = j - 1
            break

    if earliest_high_end >= 0:
        low_after = [t for t, y, _ in pre[earliest_high_end + 1:] if y <= low_thr]
        if len(low_after) >= 4 and (low_after[-1] - low_after[0]) >= 3.5:
            return True

    revisit_thr = m1 + min(0.18, 0.35 * dy)
    low_end_idx = -1
    j = 0
    for i in range(len(post)):
        while j < len(post) and post[j][0] - post[i][0] <= 7.0:
            j += 1
        win = [post[u][1] for u in range(i, j)]
        if len(win) >= 4 and (post[j - 1][0] - post[i][0]) >= 3.5 and median(win) <= revisit_thr:
            low_end_idx = max(low_end_idx, j - 1)

    if low_end_idx >= 0 and low_end_idx + 2 < len(post):
        tail_high = [y for _, y, _ in post[low_end_idx + 1:]]
        if len(tail_high) >= 3 and median(tail_high) >= high_thr:
            return True

    return False


def is_smooth_recurring_mimic(bins: list[tuple[float, float, int]], t_cut: float, mb1: float, mb2: float, sb2: float) -> bool:
    """Check whether split t_cut on 7-day blocks merely revisits an earlier >=4-day plateau."""
    dy = mb2 - mb1
    if dy < 0.25:
        return False
    high_thr = max(mb1 + 0.60 * dy, mb2 - max(0.15, 1.0 * sb2))
    low_thr = mb1 + 0.35 * dy

    bi = bisect.bisect_left([b[0] for b in bins], t_cut)
    # Require >=4 consecutive 1-day bins (distinguishes 10+ day regimes from 1-2d fast mode switching)
    hi_run = 0
    saw_hi4 = False
    lo_run = 0
    for _, y, _ in bins[:bi]:
        if y >= high_thr:
            hi_run += 1
            lo_run = 0
            if hi_run >= 4:
                saw_hi4 = True
        elif saw_hi4 and y <= low_thr:
            lo_run += 1
            hi_run = 0
            if lo_run >= 4:
                return True
        else:
            hi_run = 0
            lo_run = 0

    lo_run = 0
    hi_run = 0
    saw_lo4 = False
    for _, y, _ in bins[bi:]:
        if y <= low_thr:
            lo_run += 1
            hi_run = 0
            if lo_run >= 4:
                saw_lo4 = True
        elif saw_lo4 and y >= high_thr:
            hi_run += 1
            lo_run = 0
            if hi_run >= 4:
                return True
        else:
            lo_run = 0
            hi_run = 0
    return False


def check_rule_c(
    timestamps: list[float],
    floor_mask: list[bool],
    act_t: list[float],
    ct: list[float],
    clv: list[float],
    clean_to_act: list[int],
) -> bool:
    """Apply Rule C: 2..5 elevated active readings at very end with <7d span."""
    mc = len(ct)
    if mc < 8:
        return False

    for k in range(min(5, mc - 6), 1, -1):
        pre = clv[:-k]
        tail = clv[-k:]
        s_pre = sorted(pre)
        pre_med = quantile(s_pre, 0.5)
        pre_mad = max(mad_scale(pre, pre_med), 0.06)
        pre_q90 = quantile(s_pre, 0.90)
        min_tail = min(tail)
        med_tail = median(tail)

        if min_tail <= pre_med + max(0.35, 3.5 * pre_mad):
            continue
        if pre_q90 >= med_tail - 0.15:
            continue
        if sum(1 for x in pre if x >= min_tail - 0.15) >= 2:
            continue
        if clv[-k - 1] > pre_med + max(0.25, 2.5 * pre_mad) and clv[-k - 1] >= min_tail - 0.25:
            continue

        orig_first = clean_to_act[mc - k]
        if orig_first <= 0:
            continue
        t_first_tail = act_t[orig_first]
        t_last_pre = act_t[orig_first - 1]
        midpoint = 0.5 * (t_last_pre + t_first_tail)
        if act_t[-1] - midpoint >= 7.0:
            continue

        gap_before = t_first_tail - t_last_pre
        had_floor_before = any(
            fl and t_last_pre < t < t_first_tail
            for t, fl in zip(timestamps, floor_mask)
        )
        is_decaying = tail[0] > tail[-1] + 0.05
        if (gap_before >= 1.5 or had_floor_before) and is_decaying:
            continue

        return True

    return False


def estimate_step_onset(ct: list[float], clv: list[float], t_rough: float, bin_w: float = 1.0) -> float:
    """Refine step_stable onset using local time-weighted piecewise constant / ramp start."""
    half_win = max(25.0, 2.2 * bin_w)
    lo_idx = max(0, bisect.bisect_left(ct, t_rough - half_win))
    hi_idx = min(len(ct), bisect.bisect_right(ct, t_rough + half_win))
    if hi_idx - lo_idx < 4:
        lo_idx, hi_idx = 0, len(ct)

    lt = ct[lo_idx:hi_idx]
    ly = clv[lo_idx:hi_idx]
    m = len(lt)

    w = []
    for i in range(m):
        dl = lt[i] - lt[i - 1] if i > 0 else (lt[1] - lt[0] if m > 1 else 1.0)
        dr = lt[i + 1] - lt[i] if i + 1 < m else (lt[-1] - lt[-2] if m > 1 else 1.0)
        w.append(min(3.0, max(0.02, 0.5 * (dl + dr))))

    pw = [0.0] * (m + 1)
    pwy = [0.0] * (m + 1)
    pwy2 = [0.0] * (m + 1)
    for i in range(m):
        pw[i + 1] = pw[i] + w[i]
        pwy[i + 1] = pwy[i] + w[i] * ly[i]
        pwy2[i + 1] = pwy2[i] + w[i] * ly[i] * ly[i]

    best_sse = 1e30
    best_i = m // 2
    tot_w = pw[m]
    tot_wy = pwy[m]
    tot_wy2 = pwy2[m]
    for i in range(2, m - 1):
        wl = pw[i]
        wr = tot_w - wl
        if wl <= 0 or wr <= 0:
            continue
        ml = pwy[i] / wl
        mr = (tot_wy - pwy[i]) / wr
        if mr <= ml:
            continue
        sse = tot_wy2 - wl * ml * ml - wr * mr * mr
        if sse < best_sse:
            best_sse = sse
            best_i = i

    t_mid = 0.5 * (lt[best_i - 1] + lt[best_i])
    pre_y = ly[:best_i]
    post_y = ly[best_i:]
    b_pre = median(pre_y[:max(1, len(pre_y) // 2)]) if len(pre_y) >= 4 else median(pre_y)
    b_post = median(post_y[len(post_y) // 2:]) if len(post_y) >= 4 else median(post_y)
    jump = b_post - b_pre
    if jump > 0.15:
        lo_band = b_pre + 0.20 * jump
        hi_band = b_pre + 0.80 * jump
        ramp_pts = [lt[j] for j in range(m) if lo_band < ly[j] < hi_band and abs(lt[j] - t_mid) < 15.0]
        if len(ramp_pts) >= 3 and (ramp_pts[-1] - ramp_pts[0]) > 2.5:
            pre_mad = max(mad_scale(pre_y, b_pre), 0.04)
            enter_thr = b_pre + max(0.15 * jump, 1.2 * pre_mad)
            j = best_i
            while j > 1 and ly[j - 1] > enter_thr:
                j -= 1
            return 0.5 * (lt[j - 1] + lt[j])

    return t_mid


def estimate_rise_onset(
    ct: list[float],
    clv: list[float],
    bins: list[tuple[float, float, int]],
    t_rough: float,
    is_spike: bool = False,
) -> float:
    """Estimate onset where sustained_rise or spike_recovery first departs from pre-baseline."""
    early_end = bisect.bisect_left(ct, t_rough)
    k_init = max(6, int(0.6 * early_end))
    b0 = median(clv[:k_init])
    sig0 = max(mad_scale(clv[:k_init], b0), 0.04)

    # If strong periodic cycle (e.g. weekly) makes 1-day bin spread large while 7-day blocks are smooth,
    # fit a linear hinge on 7-day blocks.
    blocks = build_smooth_blocks(bins, block_days=7.0)
    if not is_spike and len(blocks) >= 6:
        early_blk = [y for t, y in blocks if t < t_rough]
        early_bins = [y for t, y, _ in bins if t < t_rough]
        if len(early_blk) >= 4 and len(early_bins) >= 6:
            sb0 = mad_scale(early_blk[:max(3, len(early_blk) // 2)])
            amp_1d = mad_scale(early_bins[:max(6, (len(early_bins) * 2) // 3)])
            if amp_1d > 0.12 and sb0 < 0.45 * amp_1d:
                b_blk = median(early_blk[:max(3, len(early_blk) // 2)])
                b_blk_lin = math.exp(b_blk)
                best_sse = 1e30
                best_t0 = t_rough
                vs_b = [math.exp(y) for _, y in blocks]
                for ki in range(1, len(blocks) - 2):
                    t0 = blocks[ki][0]
                    xs = [max(0.0, t - t0) for t, _ in blocks]
                    den = sum(x * x for x in xs)
                    if den <= 0:
                        continue
                    slope = sum(x * (v - b_blk_lin) for x, v in zip(xs, vs_b)) / den
                    if slope <= 0:
                        continue
                    sse = sum((v - (b_blk_lin + slope * x)) ** 2 for x, v in zip(xs, vs_b))
                    if sse < best_sse:
                        best_sse = sse
                        best_t0 = t0
                return best_t0

    high_thr = b0 + max(0.22, 2.5 * sig0)
    first_high = -1
    for i in range(6, len(ct) - 3):
        if clv[i] > high_thr and median(clv[i:min(len(ct), i + 4)]) > high_thr:
            first_high = i
            break
    if first_high < 0:
        return t_rough

    ref_end = bisect.bisect_left(ct, ct[first_high] - 2.0)
    if ref_end >= 6:
        b0 = median(clv[:ref_end])
        sig0 = max(mad_scale(clv[:ref_end], b0), 0.04)

    if is_spike:
        peak_val = max(clv[first_high:min(len(clv), first_high + 10)])
        dep_thr = b0 + max(0.15, 0.25 * (peak_val - b0), 1.3 * sig0)
        j = first_high
        while j > 6 and clv[j - 1] > dep_thr:
            j -= 1
        return 0.5 * (ct[j - 1] + ct[j])

    # Walk back cleanly to baseline departure
    dep_thr = b0 + max(0.06, 0.75 * sig0)
    j = first_high
    while j > 6:
        if clv[j - 1] > dep_thr:
            j -= 1
        elif j > 7 and clv[j - 2] > dep_thr and clv[j - 1] > b0:
            j -= 1
        else:
            break
    t_walk = 0.5 * (ct[j - 1] + ct[j])

    # For accelerating rises (concave-up in linear value), refine via local quadratic hinge
    win_end = min(len(ct), bisect.bisect_right(ct, t_walk + 25.0))
    if win_end - j >= 8:
        wt = ct[:win_end]
        wv = [math.exp(y) for y in clv[:win_end]]
        b0_lin = math.exp(b0)
        # Compare linear vs quadratic hinge in linear amplitude on local window
        best_lin = (1e30, t_walk)
        best_quad = (1e30, t_walk)
        step_idx = max(1, (j - 4) // 25)
        for ci in range(max(4, j - 15), min(win_end - 4, j + 6), step_idx):
            t0 = wt[ci]
            # Linear hinge
            xs1 = [max(0.0, t - t0) for t in wt]
            den1 = sum(x * x for x in xs1)
            if den1 > 0:
                b1 = sum(x * (v - b0_lin) for x, v in zip(xs1, wv)) / den1
                if b1 > 0:
                    sse1 = sum((v - (b0_lin + b1 * x)) ** 2 for x, v in zip(xs1, wv))
                    if sse1 < best_lin[0]:
                        best_lin = (sse1, t0)
            # Quadratic hinge
            xs2 = [max(0.0, t - t0) ** 2 for t in wt]
            den2 = sum(x * x for x in xs2)
            if den2 > 0:
                b2 = sum(x * (v - b0_lin) for x, v in zip(xs2, wv)) / den2
                if b2 > 0:
                    sse2 = sum((v - (b0_lin + b2 * x)) ** 2 for x, v in zip(xs2, wv))
                    if sse2 < best_quad[0]:
                        best_quad = (sse2, t0)
        if best_quad[0] < 0.70 * best_lin[0] and abs(best_quad[1] - t_walk) < 8.0:
            return best_quad[1]

    return t_walk


def analyze(timestamps: list[float], values: list[float]) -> tuple[str, float | None]:
    lvs = [math.log(v) for v in values]

    floor_mask = detect_floor(timestamps, lvs)
    act_t = [t for t, fl in zip(timestamps, floor_mask) if not fl]
    act_lv = [lv for lv, fl in zip(lvs, floor_mask) if not fl]

    if len(act_t) < 15 or act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    glitch_mask = detect_glitches(act_lv)
    ct = [t for t, g in zip(act_t, glitch_mask) if not g]
    clv = [lv for lv, g in zip(act_lv, glitch_mask) if not g]
    clean_to_act = [i for i, g in enumerate(glitch_mask) if not g]
    if len(ct) < 4:
        return "insufficient_data", None

    bins = build_bins(ct, clv, max_bins=80)
    nb = len(bins)

    # 1. Scan 1-day bins for best confirmed upward shift (using L1 gain + MAD z-gate)
    best_step = (0.0, 0.0, 0.0, 0.0, -1)  # (z, t_cut, dy, pooled, bi)
    best_step_l1 = (0.0, 0.0, 0.0, 0.0, -1)  # (l1_gain, z, t_cut, dy, bi)
    if nb >= 4:
        all_y = [y for _, y, _ in bins]
        m_all = median(all_y)
        tot_l1 = sum(abs(y - m_all) for y in all_y)
        for bi in range(1, nb):
            t_cut = 0.5 * (bins[bi - 1][0] + bins[bi][0])
            if not check_confirmation(act_t, t_cut):
                continue
            y_pre = [y for _, y, _ in bins[:bi]]
            y_post = [y for _, y, _ in bins[bi:]]
            m1 = median(y_pre)
            m2 = median(y_post)
            dy = m2 - m1
            if dy < 0.14:
                continue
            s1 = max(0.03, mad_scale(y_pre, m1))
            s2 = max(0.03, mad_scale(y_post, m2))
            pooled = math.sqrt(0.5 * (s1 * s1 + s2 * s2))
            z = dy / pooled
            if z < 3.0 or is_recurring_regime_mimic(bins, bi, m1, m2, s2):
                continue
            l1_split = sum(abs(y - m1) for y in y_pre) + sum(abs(y - m2) for y in y_post)
            l1_gain = tot_l1 - l1_split
            if z > best_step[0]:
                best_step = (z, t_cut, dy, pooled, bi)
            if l1_gain > best_step_l1[0]:
                best_step_l1 = (l1_gain, z, t_cut, dy, bi)
    if best_step_l1[4] >= 0:
        best_step = (best_step_l1[1], best_step_l1[2], best_step_l1[3], best_step[3], best_step_l1[4])

    # 1b. Secondary scan on 7-day smooth block means (requires >=3 blocks on each side)
    best_smooth = (0.0, 0.0, 0.0, 0.0)  # (zb, t_cut, dyb, tb)
    best_quantile_shift = (0.0, 0.0)  # (tb, t_cut) when both Q25 and Q75 shift up
    blocks = build_smooth_blocks(bins, block_days=7.0)
    if len(blocks) >= 6:
        for ki in range(3, len(blocks) - 2):
            t_cut = 0.5 * (blocks[ki - 1][0] + blocks[ki][0])
            if not check_confirmation(act_t, t_cut):
                continue
            yb1 = [y for _, y in blocks[:ki]]
            yb2 = [y for _, y in blocks[ki:]]
            mb1 = median(yb1)
            mb2 = median(yb2)
            dyb = mb2 - mb1
            if dyb < 0.18:
                continue
            sb1 = max(0.04, mad_scale(yb1, mb1))
            sb2 = max(0.04, mad_scale(yb2, mb2))
            zb = dyb / math.sqrt(0.5 * (sb1 * sb1 + sb2 * sb2))
            tb = dyb / math.sqrt(sb1 * sb1 / len(yb1) + sb2 * sb2 / len(yb2))
            if is_smooth_recurring_mimic(bins, t_cut, mb1, mb2, sb2):
                continue
            if zb > best_smooth[0]:
                best_smooth = (zb, t_cut, dyb, tb)
            if dyb >= 0.25 and tb >= 3.5 and tb > best_quantile_shift[0]:
                bi_eq = bisect.bisect_left([b[0] for b in bins], t_cut)
                if 6 <= bi_eq <= nb - 6:
                    sy1 = sorted(y for _, y, _ in bins[:bi_eq])
                    sy2 = sorted(y for _, y, _ in bins[bi_eq:])
                    if (quantile(sy2, 0.25) - quantile(sy1, 0.25)) >= 0.22 and (quantile(sy2, 0.75) - quantile(sy1, 0.75)) >= 0.22:
                        best_quantile_shift = (tb, t_cut)

    # 2. Fast scan for spike_recovery
    best_spike = (0.0, 0.0, 0.0, 0.0, 0.0)
    if nb >= 6:
        pre_meds: list[float] = [0.0] * nb
        pre_iqrs: list[float] = [0.03] * nb
        pre_means: list[float] = [0.0] * nb
        sorted_pre: list[float] = []
        psum = 0.0
        for idx in range(nb - 1):
            v_b = bins[idx][1]
            psum += v_b
            bisect.insort(sorted_pre, v_b)
            m = sorted_pre[len(sorted_pre) // 2]
            pre_meds[idx + 1] = m
            pre_means[idx + 1] = psum / (idx + 1)
            if idx >= 2:
                iqr = quantile(sorted_pre, 0.80) - quantile(sorted_pre, 0.20)
                pre_iqrs[idx + 1] = max(0.03, mad_scale(sorted_pre, m), 0.75 * iqr)

        # Suffix prefix sums for O(1) tail mean
        suf_sum = [0.0] * (nb + 1)
        for idx in range(nb - 1, -1, -1):
            suf_sum[idx] = suf_sum[idx + 1] + bins[idx][1]

        for bi in range(3, nb - 3):
            m_pre = pre_meds[bi]
            if bins[bi][1] < m_pre + 0.16 and bins[bi + 1][1] < m_pre + 0.16:
                continue
            t_a = 0.5 * (bins[bi - 1][0] + bins[bi][0])
            if not check_confirmation(act_t, t_a):
                continue
            s_pre = pre_iqrs[bi]
            mu_pre = pre_means[bi]
            mid_sum = bins[bi][1]
            for bj in range(bi + 2, nb - 2):
                mid_sum += bins[bj - 1][1]
                # Require spike end transition: bj-1 still above baseline, bj dropping toward baseline
                if bins[bj - 1][1] <= m_pre + 0.15:
                    continue
                if bins[bj][1] > m_pre + 0.45 and bins[bj + 1][1] > m_pre + 0.45:
                    continue
                if bins[bj - 1][0] - bins[bi][0] < 1.0 and sum(c for _, _, c in bins[bi:bj]) < 3:
                    continue
                mu_mid = mid_sum / (bj - bi)
                mu_tail = suf_sum[bj] / (nb - bj)
                if (mu_mid - mu_pre) < 0.22 or (mu_mid - mu_tail) < 0.50 * (mu_mid - mu_pre):
                    continue
                y_mid = [y for _, y, _ in bins[bi:bj]]
                y_tail = [y for _, y, _ in bins[bj:]]
                m_mid = median(y_mid)
                m_tail = median(y_tail)
                rise = m_mid - m_pre
                recov = m_mid - m_tail
                if rise < 0.25 or recov < 0.58 * rise:
                    continue
                s_tail_sorted = sorted(y_tail)
                q75_tail = quantile(s_tail_sorted, 0.75)
                if q75_tail > m_mid - 0.30 * rise:
                    continue
                iqr_t = quantile(s_tail_sorted, 0.80) - quantile(s_tail_sorted, 0.20)
                s_tail = max(0.03, mad_scale(y_tail, m_tail), 0.75 * iqr_t)
                pooled = math.sqrt(0.5 * (s_pre * s_pre + s_tail * s_tail))
                sc = min(rise, recov) / pooled
                if sc > best_spike[0]:
                    best_spike = (sc, t_a, bins[bj][0], rise, recov / rise)

    smooth_ok = (best_smooth[0] >= 3.8 and best_smooth[2] >= 0.18) or (
        best_smooth[0] >= 2.5 and best_smooth[3] >= 4.5 and best_smooth[2] >= 0.28
    ) or (best_quantile_shift[0] >= 4.2)
    has_step = (best_step[0] >= 3.0 and best_step[2] >= 0.14) or smooth_ok
    has_spike = best_spike[0] >= 3.0 and best_spike[3] >= 0.25

    step_z = max(best_step[0], best_smooth[0] if (smooth_ok and not has_spike) else 0.0)
    use_smooth = smooth_ok and best_smooth[0] > best_step[0] * 1.15
    t_cp_step = (best_quantile_shift[1] if (best_quantile_shift[0] >= 4.2 and best_smooth[0] < 3.8) else best_smooth[1]) if use_smooth else best_step[1]

    if has_spike and (not has_step or best_spike[0] >= step_z * 0.85):
        t_a = best_spike[1]
        t_b = best_spike[2]
        spike_dur = t_b - t_a
        tail_dur = ct[-1] - t_b
        y_pre_tail_diff = median([y for t, y, _ in bins if t >= t_b]) - median([y for t, y, _ in bins if t < t_a])
        s_pre_tail = max(0.04, mad_scale([y for t, y, _ in bins if t < t_a]))
        is_overshoot_step = (
            best_spike[4] < 0.65
            and spike_dur < 5.0
            and tail_dur > 15.0
            and y_pre_tail_diff > max(0.30, 3.5 * s_pre_tail)
        )
        if not is_overshoot_step:
            onset = estimate_rise_onset(ct, clv, bins, t_a, is_spike=True)
            onset = max(timestamps[0], min(timestamps[-1], onset))
            return "spike_recovery", onset

    if has_step:
        bi_cp = bisect.bisect_left([b[0] for b in bins], t_cp_step)
        earlier_t = t_cp_step
        if bi_cp >= 6:
            best_early_z = 0.0
            for bi in range(2, bi_cp - 1):
                t_e = 0.5 * (bins[bi - 1][0] + bins[bi][0])
                idx_e = bisect.bisect_left(act_t, t_e)
                if idx_e < 6 or act_t[idx_e - 1] - act_t[0] < 10.0:
                    continue
                if bins[bi_cp - 1][0] - t_e < 5.0:
                    continue
                y1 = [y for _, y, _ in bins[:bi]]
                y2 = [y for _, y, _ in bins[bi:bi_cp]]
                if len(y2) < 3:
                    continue
                m1e, m2e = median(y1), median(y2)
                dye = m2e - m1e
                if dye < 0.22:
                    continue
                pe = math.sqrt(0.5 * (max(0.03, mad_scale(y1, m1e)) ** 2 + max(0.03, mad_scale(y2, m2e)) ** 2))
                ze = dye / pe
                if ze >= 3.5 and ze > best_early_z:
                    best_early_z = ze
                    earlier_t = t_e

        rise_onset = estimate_rise_onset(ct, clv, bins, earlier_t, is_spike=False)
        bin_w = max(1.0, (ct[-1] - ct[0]) / 80.0)
        step_onset = estimate_step_onset(ct, clv, t_cp_step, bin_w=bin_w)

        # Evaluate sustained_rise vs step_stable on bins (or smooth blocks if strong cycles)
        t_eval = min(rise_onset, step_onset)
        pb = [(t, y) for t, y, _ in bins if t >= t_eval]
        p_blocks = build_smooth_blocks([(t, y, 1) for t, y in pb], block_days=7.0)
        # Use raw bins if we don't have many smooth blocks, else use whichever has cleaner second-diff noise
        use_pts = pb
        if len(p_blocks) >= 4 and local_noise_scale([y for _, y in p_blocks]) < 0.7 * local_noise_scale([y for _, y in pb]):
            use_pts = p_blocks

        if len(use_pts) >= 6:
            t_span_p = use_pts[-1][0] - use_pts[0][0]
            p1 = [y for t, y in use_pts if t <= use_pts[0][0] + 0.34 * t_span_p]
            p2 = [y for t, y in use_pts if use_pts[0][0] + 0.34 * t_span_p < t <= use_pts[0][0] + 0.67 * t_span_p]
            p3 = [y for t, y in use_pts if t > use_pts[0][0] + 0.67 * t_span_p]
            if p1 and p2 and p3:
                m1, m2, m3 = median(p1), median(p2), median(p3)
                sig_local = local_noise_scale([y for _, y in use_pts])
                pb2 = [(t, y) for t, y in use_pts if t >= use_pts[0][0] + 0.35 * t_span_p]
                if len(pb2) >= 3:
                    mt2 = sum(t for t, _ in pb2) / len(pb2)
                    my2 = sum(y for _, y in pb2) / len(pb2)
                    den2 = sum((t - mt2) ** 2 for t, _ in pb2)
                    slope2 = sum((t - mt2) * (y - my2) for t, y in pb2) / den2 if den2 > 0 else 0.0
                    rise2 = slope2 * (pb2[-1][0] - pb2[0][0])
                else:
                    rise2 = 0.0

                if (
                    m3 > m1 + max(0.25, 2.5 * sig_local)
                    and m3 > m2 + 0.07
                    and rise2 > max(0.14, 1.8 * sig_local)
                ):
                    onset = max(timestamps[0], min(timestamps[-1], rise_onset))
                    return "sustained_rise", onset

        onset = max(timestamps[0], min(timestamps[-1], step_onset))
        return "step_stable", onset

    if check_rule_c(timestamps, floor_mask, act_t, ct, clv, clean_to_act):
        return "insufficient_data", None

    return "no_change", None


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".in"):
            continue
        stem = fname[:-3]
        in_path = os.path.join(in_dir, fname)
        out_path = os.path.join(out_dir, stem + ".out")
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = analyze(data["timestamps"], data["values"])
        out_obj = {"label": label, "onset_time": onset}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(out_obj, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
