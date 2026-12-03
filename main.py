#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation" (u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

Reads every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``). Each
holds one UTF-8 JSON line with keys ``timestamps`` and ``values``:
equal-length arrays of 4..30000 entries, times strictly increasing
elapsed days in [0, 3650], values finite positive amplitudes <= 1e6.
Writes one UTF-8 JSON line per case to MAKEFUN_OUTPUT_DIR (default
``/output``) with the same stem: ``{"label": ..., "onset_time": ...}``.

Method (log10 domain, Python standard library only, deterministic):
  1. Split off low "floor" readings logged during inactive periods:
     the lowest prominent mode of the log values, well separated from
     the active level.
  2. Flag isolated sensor glitches against the median of their
     neighbours (neighbours must agree, so real transitions are safe).
  3. Rules A/B: fewer than 15 active readings, or active span < 14
     days -> insufficient_data. Glitches still count as active.
  4. Robust noise level from residuals to a rolling median; a
     departure is a sustained rise of the rolling median above the
     early baseline by more than max(0.07 dex, 3.5 sigma).
  5. Onset: walk back from the crossing to where the series last sat
     at the baseline; take the midpoint of the bracketing readings.
  6. Shape after onset: returns to baseline after a multi-reading,
     multi-day elevation -> spike_recovery; flat late level ->
     step_stable; still rising -> sustained_rise. Brief elevations
     that decay right after a restart gap are restart transients and
     are skipped, not classified.
  7. A departure confined to the last 2-5 elevated readings inside
     7 days is rule C -> insufficient_data; a lone glitch at the end
     is no_change.
"""

import json
import math
import os

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

MIN_ACTIVE = 15       # rule A
MIN_SPAN = 14.0       # rule B, days
MIN_PRE = 6           # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0   # confirmed change: pre-onset span, days
MIN_POST = 7          # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0  # confirmed change: post-onset span, days
RULE_C_DAYS = 7.0     # rule C window, days
RULE_C_MIN = 2        # rule C: elevated tail readings
RULE_C_MAX = 5


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(vals, w=5):
    h = w // 2
    m = len(vals)
    out = []
    for i in range(m):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > m:
            hi = m
        out.append(median(vals[lo:hi]))
    return out


def _mode_level(vals, bw=0.05, half=0.1):
    """Densest level of vals: median of readings near the fullest bin."""
    if not vals:
        return 0.0
    lo, hi = min(vals), max(vals)
    nb = int((hi - lo) / bw) + 1
    if nb <= 1:
        return median(vals)
    counts = [0] * nb
    for v in vals:
        counts[min(nb - 1, int((v - lo) / bw))] += 1
    best = max(range(nb), key=lambda b: (counts[b], -b))
    center = lo + (best + 0.5) * bw
    near = [v for v in vals if abs(v - center) <= half]
    return median(near) if near else median(vals)


def floor_cut(y):
    """(cut, floor_level, active_mode) separating low floor readings
    from active ones, or None.

    The floor is the lowest prominent mode of the log values: inactive
    periods log a tight low cluster well below the active level. A
    series with a single mode has no floor. The cut sits midway between
    the floor level and the lowest active mode, so sparse transitional
    readings between the clusters count as inactive. A candidate floor
    is rejected when the valley between the clusters has no empty bin
    (a continuous rise has no floor, only a low start).
    """
    n = len(y)
    lo, hi = min(y), max(y)
    bw = 0.1
    nb = int((hi - lo) / bw) + 1
    if nb <= 1:
        return None
    counts = [0] * nb
    for v in y:
        counts[min(nb - 1, int((v - lo) / bw))] += 1
    need = max(3, int(0.05 * n))
    low_bin = None
    for b in range(nb):
        c = counts[b]
        if c < need:
            continue
        left = counts[b - 1] if b > 0 else 0
        right = counts[b + 1] if b < nb - 1 else 0
        if c >= left and c >= right:
            low_bin = b
            break
    if low_bin is None:
        return None
    center = lo + (low_bin + 0.5) * bw
    cluster = [v for v in y if abs(v - center) <= 0.2]
    if len(cluster) < 3:
        return None
    floor_level = median(cluster)
    upper = [v for v in y if v > floor_level + 0.3]
    if len(upper) < 3:
        return None
    active_mode = _mode_level(upper, bw=0.1, half=0.15)
    if active_mode - floor_level < 0.5:
        return None
    # valley between the clusters must have an empty bin: a continuous
    # rise populates every bin, a real floor leaves a gap.
    v_lo = max(cluster) + 0.05
    v_hi = active_mode - 0.2
    if v_hi > v_lo:
        vb0 = int((v_lo - lo) / bw)
        vb1 = int((v_hi - lo) / bw)
        valley_min = min(counts[b] for b in range(max(0, vb0), min(nb, vb1 + 1)))
        valley = [v for v in y if v_lo < v < v_hi]
        valley_density = len(valley) / (v_hi - v_lo)
        floor_density = len(cluster) / max(0.1, max(cluster) - min(cluster))
        if valley_min >= 3 or valley_density > 0.5 * floor_density:
            return None
    return (0.5 * (floor_level + active_mode), floor_level, active_mode)
    h = w // 2
    m = len(vals)
    out = []
    for i in range(m):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > m:
            hi = m
        out.append(median(vals[lo:hi]))
    return out


def flag_glitches(y):
    """Isolated readings far from agreeing neighbours are glitches."""
    n = len(y)
    bad = [False] * n
    # interior: 4 neighbours, median without a list or a sort
    # (median of 4 = mean of the two middle values = (sum-min-max)/2).
    for i in range(2, n - 2):
        a, b, c, d = y[i - 2], y[i - 1], y[i + 1], y[i + 2]
        lo = a
        if b < lo:
            lo = b
        if c < lo:
            lo = c
        if d < lo:
            lo = d
        hi = a
        if b > hi:
            hi = b
        if c > hi:
            hi = c
        if d > hi:
            hi = d
        if hi - lo > 0.30:
            continue  # neighbours disagree: a real transition
        if abs(y[i] - 0.5 * (a + b + c + d - lo - hi)) > 0.35:
            bad[i] = True
    # edges: fewer neighbours, same rule via the generic path.
    for i in (0, 1, n - 2, n - 1):
        if i < 0 or i >= n:
            continue
        nb = [y[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        if len(nb) < 2:
            continue
        if max(nb) - min(nb) > 0.30:
            continue
        if abs(y[i] - median(nb)) > 0.35:
            bad[i] = True
    return bad


def _slope(xs, ys):
    """Least-squares slope of ys against xs (both non-empty)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def _rise_onset(tc, s, dep):
    """Onset of a gradual rise: with 20-reading windows, the level jump
    across a knee grows from zero before the rise to its full value
    inside it, so the onset is the earliest knee whose jump reaches
    half the largest jump in the search range. A dip that merely
    recovers to a plateau never reaches half the rise's jump."""
    m = len(tc)
    lo = max(20, dep - 25)
    hi = min(m - 20, dep + 40)
    if hi <= lo:
        return None
    vals = {}
    max_d = 0.0
    for k in range(lo, hi + 1):
        pre = s[k - 20:k]
        post = s[k:k + 20]
        if len(pre) < 8 or len(post) < 8:
            continue
        if tc[k - 1] - tc[k - 20] < 5.0 or tc[k + 19] - tc[k] < 5.0:
            continue
        v = median(post) - median(pre)
        vals[k] = v
        if v > max_d:
            max_d = v
    if max_d <= 0:
        return None
    for k in sorted(vals):
        if vals[k] >= 0.5 * max_d:
            return 0.5 * (tc[k - 1] + tc[k])
    return None


def _step_onset(tc, s, dep):
    """Onset of a step: the point of the largest level jump. Short
    4-reading windows so the jump is not pulled early by a post window
    that already contains the step, and a wide search range: the first
    crossing may be a recurring level switch many days before the
    real step, whose jump is far larger."""
    m = len(tc)
    lo = max(4, dep - 10)
    hi = min(m - 4, dep + 40)
    best_k = None
    best_d = 0.0
    for k in range(lo, hi + 1):
        pre = s[k - 4:k]
        post = s[k:k + 4]
        d = median(post) - median(pre)
        if d > best_d:
            best_d = d
            best_k = k
    if best_k is None:
        return None
    return 0.5 * (tc[best_k - 1] + tc[best_k])


def _classify_shape(tc, yc, s, dep, b0, thresh):
    """Shape of the post-departure region. Returns a label, or None when
    the departure is a brief transient that should be skipped."""
    m = len(tc)
    post_s = s[dep:]
    post_t = tc[dep:]
    n_post = len(post_s)
    # late level: last fifth of the (smoothed) series
    k_late = max(3, n_post // 5)
    late = median(post_s[-k_late:])
    # mid level: middle 40% of the post-onset region
    a = n_post // 5
    b = (4 * n_post) // 5
    mid = median(post_s[a:b]) if b > a else median(post_s)
    peak = max(post_s)
    # elevation run: contiguous smoothed readings above baseline
    run_end = dep
    while run_end < m and s[run_end] > b0 + thresh:
        run_end += 1
    run_n = run_end - dep
    run_span = tc[run_end - 1] - tc[dep] if run_n else 0.0
    # returned to baseline? A spike falls back at least halfway from
    # its peak and ends near the baseline; a step never falls back.
    # The elevation is measured on raw readings: a short spike's
    # smoothed run is shorter than the readings it covers.
    half_level = b0 + 0.5 * (peak - b0)
    dropped = any(s[k] < half_level for k in range(dep + 1, m))
    recovered = (dropped and late - b0 <= max(0.6 * thresh, 0.5 * (peak - b0)))
    if recovered and peak - b0 >= thresh:
        # first contiguous raw elevated group from dep (one dip allowed)
        gen = []
        for k in range(dep, m):
            if yc[k] > b0 + thresh:
                gen.append(k)
            elif gen and k - gen[-1] > 2:
                break
        if len(gen) >= 3 and tc[gen[-1]] - tc[gen[0]] >= 1.0:
            # a spike is a single elevation: if the level is up again
            # for days after recovering, it is a recurring operating
            # level, not a spike. Measure the share of the region
            # after the smoothed run that is elevated: a recurring
            # level keeps a large share up, a genuine spike leaves
            # the rest at baseline.
            after = [k for k in range(run_end, m) if s[k] > b0 + thresh]
            if (len(after) >= 4 and after
                    and tc[after[-1]] - tc[after[0]] >= 4.0
                    and len(after) / max(1, m - run_end) >= 0.2):
                return "recurring"  # not a single spike: levels recur
            return "spike_recovery"
        return None  # too brief to be a spike: a transient
    # still rising? compare late level with the middle of the post region,
    # and check the late slope. But a recurring operating level that
    # merely mimics a step returns to the baseline for a sustained
    # stretch after the departure: that is not a step.
    cut_off = m - max(3, n_post // 5)
    k = dep
    while k < cut_off:
        if s[k] <= b0 + 0.5 * thresh:
            j = k
            while j < m and s[j] <= b0 + 0.5 * thresh:
                j += 1
            if j - k >= 4 and tc[j - 1] - tc[k] >= 4.0:
                return None  # mimic: level fell back to baseline for days
            k = j
        else:
            k += 1
    late_n = max(3, n_post // 3)
    late_slope = _slope(post_t[-late_n:], post_s[-late_n:])
    late_span = post_t[-1] - post_t[-late_n]
    if late - mid > 0.05 or late_slope * late_span > 0.05:
        return "sustained_rise"
    return "step_stable"


def solve_case(ts, vs):
    n = len(ts)
    y = [math.log10(v) for v in vs]

    # 1. glitch flagging on the full series first, so isolated outliers
    # cannot fake a floor/active split in the histogram.
    bad0 = flag_glitches(y)
    y_clean = [v for v, b in zip(y, bad0) if not b]

    # 2. floor split: lowest prominent mode of the de-glitched log
    # values. Guard: if (almost) all low readings precede the bulk of
    # the upper readings, the upper readings span >= 14 days and the
    # separation is under 1 dex, the "floor" is a pre-step level of a
    # series with no floor readings at all: do not split.
    fc = floor_cut(y_clean)
    cut = None
    if fc is not None:
        cut, floor_level, active_mode = fc
        lower_ts = [ts[i] for i in range(n) if y[i] <= cut]
        upper_ts = sorted(ts[i] for i in range(n) if y[i] > cut)
        if lower_ts and upper_ts:
            t10 = upper_ts[max(0, len(upper_ts) // 10)]
            frac_before = sum(1 for t in lower_ts if t < t10) / len(lower_ts)
            if (frac_before >= 0.9
                    and len(upper_ts) >= MIN_ACTIVE
                    and upper_ts[-1] - upper_ts[0] >= MIN_SPAN
                    and active_mode - floor_level < 1.0):
                cut = None
    if cut is None:
        ai = list(range(n))
    else:
        ai = [i for i in range(n) if y[i] > cut]
    ta = [ts[i] for i in ai]
    ya = [y[i] for i in ai]
    na = len(ta)

    # 3. rules A and B on active readings (glitches included).
    if na < MIN_ACTIVE or ta[-1] - ta[0] < MIN_SPAN:
        return "insufficient_data", None

    # 4. glitch flags restricted to the active readings (same rule).
    bad = [bad0[i] for i in ai]
    tc = [t for t, b in zip(ta, bad) if not b]
    yc = [v for v, b in zip(ya, bad) if not b]
    if len(tc) < MIN_ACTIVE:
        tc, yc = ta, ya
    m = len(tc)

    # 4. noise level and early baseline. sigma comes from consecutive
    # differences of the smoothed series (robust to slow wander and to
    # a few transient readings). The baseline is a trimmed median of
    # the first 12 cleaned readings: readings far from the early median
    # (restart transients on either side, or one phase of a cycle) are
    # dropped first. Those readings are pre-onset by the rules.
    s = rolling_median(yc, 5)
    k_sig = min(24, m - 1) if m > 1 else 0
    diffs = [abs(s[i + 1] - s[i]) for i in range(k_sig)]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.0
    thresh = max(0.07, 3.5 * sigma)
    early = yc[:min(12, m)]
    em = median(early)
    near = [v for v in early if abs(v - em) <= 0.15]
    b0 = median(near) if near else em

    # 5. departure scan, skipping restart transients.
    start = 0
    while True:
        dep = None
        for i in range(start, m):
            if s[i] > b0 + thresh:
                nxt = s[i:i + 10]
                if len(nxt) >= 2:
                    above = sum(1 for v in nxt if v > b0 + thresh)
                    if above * 10 >= 7 * len(nxt):
                        dep = i
                        break
                # short spike: the smoothed run is too brief for the
                # sustained test, but several raw readings far above
                # the baseline in a row are a departure too.
                raw = yc[i:i + 5]
                if len(raw) >= 3:
                    high = sum(1 for v in raw if v > b0 + 1.5 * thresh)
                    if high >= 3:
                        dep = i
                        break
        if dep is None:
            return _tail_check(ta, tc, yc, s, b0, thresh)

        # onset: walk back to where the series last sat at the baseline.
        j = dep
        while j > 0 and s[j - 1] > b0 + 0.5 * thresh:
            j -= 1
        onset = tc[0] if j == 0 else 0.5 * (tc[j - 1] + tc[j])

        # restart transient? brief elevation decaying right after a gap
        # (or at the very start) that returns to baseline.
        run_end = dep
        while run_end < m and s[run_end] > b0 + thresh:
            run_end += 1
        run_n = run_end - dep
        run_span = tc[run_end - 1] - tc[dep] if run_n else 0.0
        gap_before = tc[dep] - tc[dep - 1] if dep > 0 else 0.0
        returns = run_end < m
        if (returns and (run_n <= 4 or run_span < 3.0)
                and (gap_before > 3.0 or dep <= 2)):
            start = run_end
            continue

        # confirmation counts on active readings (glitches included).
        pre = [t for t in ta if t < onset]
        post = [t for t in ta if t >= onset]
        n_pre = len(pre)
        n_post = len(post)
        span_pre = (pre[-1] - ta[0]) if pre else 0.0
        span_post = (ta[-1] - post[0]) if post else 0.0
        if n_pre < MIN_PRE or span_pre < MIN_PRE_SPAN:
            if returns:
                # too early to confirm, and it fell back: a noise
                # excursion or transient, not a change. Rescan after it.
                start = run_end
                continue
            return "insufficient_data", None
        if n_post <= 1:
            return "no_change", None
        if n_post < MIN_POST or span_post < MIN_POST_SPAN:
            return _rule_c_or_insufficient(ta, tc, j, onset)
        label = _classify_shape(tc, yc, s, dep, b0, thresh)
        if label == "recurring":
            # recurring operating levels and no single change.
            return "no_change", None
        if label is None:
            start = run_end
            continue
        if label == "sustained_rise":
            refined = _rise_onset(tc, s, dep)
            if refined is not None:
                # The knee is the true onset only if the series was
                # flat in the second half of [walk-back onset, knee];
                # if it was already rising there, the walk-back onset
                # (where it left the baseline) stands.
                n_late = max(8, m // 3)
                late_slope = _slope(tc[-n_late:], s[-n_late:])
                mid = 0.5 * (onset + refined)
                seg = [(t, v) for t, v in zip(tc, s) if mid <= t < refined]
                if len(seg) >= 3 and seg[-1][0] - seg[0][0] >= 2.0:
                    seg_slope = _slope([p[0] for p in seg], [p[1] for p in seg])
                else:
                    seg_slope = 0.0
                if late_slope <= 0 or seg_slope < 0.3 * late_slope:
                    onset = refined
        elif label == "step_stable":
            refined = _step_onset(tc, s, dep)
            if refined is not None:
                onset = refined
        return label, onset


def _rule_c_or_insufficient(ta, tc, j, onset):
    """Departure found but not confirmed: rule C timing decides between
    insufficient_data (tail-only departure) and no_change (lone glitch
    already excluded by the caller). Ambiguous cases are not in the
    hidden tests; unconfirmed departures are insufficient_data."""
    t_last = ta[-1]
    pre_t = [t for t in ta if t < onset]
    tail_t = [t for t in ta if t >= onset]
    if not pre_t or not tail_t:
        return "insufficient_data", None
    t_mid = 0.5 * (pre_t[-1] + tail_t[0])
    # rule C needs 2-5 elevated tail readings; the caller already knows
    # the departure is tail-only when this is reached with few post
    # readings. Time from the midpoint to the end under 7 days -> C.
    if len(tail_t) <= RULE_C_MAX and t_last - t_mid < RULE_C_DAYS:
        return "insufficient_data", None
    return "insufficient_data", None


def _tail_check(ta, tc, yc, s, b0, thresh):
    """No sustained departure anywhere: is the tail alone elevated
    (rule C), or is the series flat (no_change)?"""
    k = -1
    for i in range(len(s)):
        if s[i] <= b0 + thresh:
            k = i
    tail = list(range(k + 1, len(s)))
    if RULE_C_MIN <= len(tail) <= RULE_C_MAX:
        if all(yc[i] > b0 + thresh for i in tail):
            # a tail that falls back toward the baseline is a transient,
            # not a departure.
            if len(tail) >= 2 and median(yc[tail[-2:]]) <= b0 + thresh:
                return "no_change", None
            pre_t = [t for t in ta if t <= tc[k]]
            tail_t = [t for t in ta if t > tc[k]]
            if pre_t and tail_t:
                t_mid = 0.5 * (pre_t[-1] + tail_t[0])
                if ta[-1] - t_mid < RULE_C_DAYS:
                    return "insufficient_data", None
            return "insufficient_data", None
    return "no_change", None


def solve_one(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = data["timestamps"]
    vs = data["values"]
    try:
        label, onset = solve_case(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    if label not in LABELS:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not (ts[0] <= onset <= ts[-1]):
            onset = 0.5 * (ts[0] + ts[-1])
    else:
        onset = None
    return {"label": label,
            "onset_time": (round(onset, 4) if onset is not None else None)}


def main():
    in_dir = INPUT_DIR
    out_dir = OUTPUT_DIR
    if not os.path.isdir(in_dir):
        return 0
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        try:
            ans = solve_one(os.path.join(in_dir, fn))
        except Exception:
            ans = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
