"""Vibration trend classification and onset estimation.

Reads each .in file in MAKEFUN_INPUT_DIR (a JSON line with timestamps and
values), classifies the baseline trend of the active readings, and writes
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR.  Python standard library only; deterministic.
"""

import json
import math
import os
from bisect import bisect_left, insort

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

FLOOR_GAP = 0.18        # dex gap that can separate floor from active readings
STEP_GAP = 1.0          # separated clusters closer than this stay one series
DEPART = 0.05           # minimum baseline departure, in dex
CLEAR = 0.08            # a departure at least this large is "clear"
SPIKE_MIN = 0.09        # minimum spike peak elevation, in dex
SPIKE_DAYS = 2.0        # a spike elevation spans at least this many days


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(ys, w):
    """Centred rolling median with an odd window w (shrinks at the edges)."""
    n = len(ys)
    if w <= 1 or n == 0:
        return list(ys)
    h = w // 2
    out = []
    win = []  # sorted window ys[cur_lo:cur_hi]
    cur_lo = 0
    cur_hi = 0
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        while cur_hi < hi:
            insort(win, ys[cur_hi])
            cur_hi += 1
        while cur_lo < lo:
            del win[bisect_left(win, ys[cur_lo])]
            cur_lo += 1
        m = len(win)
        mid = m // 2
        if m % 2:
            out.append(win[mid])
        else:
            out.append(0.5 * (win[mid - 1] + win[mid]))
    return out


def active_readings(ts, ys):
    """Drop low inactive (floor) readings.

    Floor readings sit in a low cluster of log-values separated from the
    active cluster by a wide gap.  The split is refused when the low cluster
    surrounds the high one in time (that is an excursion, not a floor) and
    when two time-separated clusters are close enough to be one series with
    a step or a rise.
    """
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    sv = [ys[i] for i in order]
    gaps = []
    for i in range(n - 1):
        g = sv[i + 1] - sv[i]
        if g >= FLOOR_GAP:
            gaps.append((g, i))
    gaps.sort(reverse=True)
    for g, i in gaps:
        low_idx = set(order[:i + 1])
        low_t = [ts[j] for j in range(n) if j in low_idx]
        high_t = [ts[j] for j in range(n) if j not in low_idx]
        if not low_t or not high_t:
            continue
        if min(low_t) < min(high_t) and max(low_t) > max(high_t):
            continue  # low readings surround the high ones: an excursion
        separated = max(low_t) <= min(high_t)
        if separated and g < STEP_GAP:
            low_span = max(low_t) - min(low_t)
            if len(low_t) >= 6 and low_span >= 10.0 and len(high_t) >= 7:
                continue  # one series: a step or rise, not a floor
        thr = 0.5 * (sv[i] + sv[i + 1])
        return [(ts[j], ys[j]) for j in range(n) if ys[j] >= thr]
    return list(zip(ts, ys))


def crossing(ts, ss, start, target):
    """First time the smoothed series crosses target at or after start."""
    for j in range(max(start, 1), len(ss)):
        if ss[j] >= target:
            t0, t1 = ts[j - 1], ts[j]
            s0, s1 = ss[j - 1], ss[j]
            if s1 > s0:
                f = (target - s0) / (s1 - s0)
                if f < 0.0:
                    f = 0.0
                elif f > 1.0:
                    f = 1.0
                return t0 + f * (t1 - t0)
            return t1
    return ts[-1]


def classify(ts, vs):
    n = len(ts)
    ys = [math.log10(v) for v in vs]
    act = active_readings(ts, ys)
    at = [p[0] for p in act]
    ay = [p[1] for p in act]
    na = len(act)

    # insufficient_data rules A and B, on the active readings
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    w = max(5, (na // 150) * 2 + 1)
    if w > 201:
        w = 201
    ss = rolling_median(ay, w)

    # baseline level from the head of the series, then refined once
    head = max(8, min(40, na // 4))
    base = median(ss[:head])

    # Departure threshold: at least DEPART dex, scaled by the head's own
    # dispersion (operating levels widen it), capped so a genuine change
    # in the head cannot hide the rest of the series.
    head_dev = [abs(x - base) for x in ss[:head]]
    sigma_head = 1.4826 * median(head_dev)
    diffs = [abs(ss[i + 1] - ss[i]) for i in range(na - 1)]
    sigma_diff = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.0
    delta = max(DEPART, min(0.12, max(1.7 * sigma_head, 4.0 * sigma_diff)))

    def find_departure(base_level):
        """First sustained departure from base_level, or None.

        A crossing whose excursion falls back within a few readings and a
        couple of days is a temporary effect (a transient or a glitch
        cluster), not a departure: scanning resumes after it.
        """
        thr = base_level + delta
        half = base_level + 0.5 * delta
        k = 0
        while k < na:
            if ss[k] > thr and all(ss[j] > half
                                   for j in range(k, min(k + 3, na))):
                e = k + 1
                while e < na and ss[e] > half:
                    e += 1
                # Effective elevated span: gaps (inactive periods) do not
                # count toward it.
                eff_span = 0.0
                for j in range(k, e - 1):
                    d = at[j + 1] - at[j]
                    if d <= 3.0:
                        eff_span += d
                if e >= na or e - k >= 7 or eff_span >= 7.0:
                    return k
                k = e  # brief excursion: skip past it
            else:
                k += 1
        return None

    k = find_departure(base)
    if k is not None and k >= 6:
        base = median(ss[:k])
        k = find_departure(base)
    if k is None:
        return "no_change", None

    pre_t, pre_s = at[:k], ss[:k]
    post_t, post_s = at[k:], ss[k:]
    peak = max(post_s)
    if peak - base < max(CLEAR, 1.6 * delta):
        return "no_change", None  # a graze, not a clear departure

    confirmable = (len(pre_t) >= 6 and pre_t[-1] - pre_t[0] >= 10.0
                   and len(post_t) >= 7 and post_t[-1] - post_t[0] >= 14.0)
    if not confirmable:
        # A clear departure that cannot be confirmed: an end-of-series
        # departure (rule C or the ambiguous zone) or one too early.
        # A level the series already visited is a recurring regime, though.
        if pre_s and max(pre_s) >= peak - 0.02:
            return "no_change", None
        return "insufficient_data", None

    tail = post_s[-max(1, len(post_s) // 3):]
    end_level = median(tail)
    span_elev = peak - base
    if end_level - base <= 0.45 * span_elev:
        # The series gave back most of the elevation: a spike that meets
        # the size minimums, else a transient (no change).
        elev = [post_t[i] for i in range(len(post_t))
                if post_s[i] > base + max(SPIKE_MIN, 0.45 * span_elev)]
        if (len(elev) >= 3 and elev[-1] - elev[0] >= SPIKE_DAYS
                and span_elev >= SPIKE_MIN):
            onset = crossing(at, ss, k, base + 0.5 * span_elev)
            return "spike_recovery", onset
        return "no_change", None

    # Ends elevated: a rise keeps rising through the end; a step levels off.
    third = max(1, len(post_s) // 3)
    mid_level = median(post_s[third:2 * third])
    rise_total = end_level - post_s[0]
    if end_level - mid_level >= 0.03 and rise_total >= CLEAR:
        onset = crossing(at, ss, k, base + delta)
        return "sustained_rise", onset
    onset = crossing(at, ss, k, base + 0.5 * (end_level - base))
    return "step_stable", onset


def solve(ts, vs):
    label, onset = classify(ts, vs)
    if label in CHANGES:
        if onset is None or not math.isfinite(onset):
            onset = ts[0]
        if onset < ts[0]:
            onset = ts[0]
        elif onset > ts[-1]:
            onset = ts[-1]
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    try:
        os.umask(0o022)
    except Exception:
        pass
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ans = solve(data["timestamps"], data["values"])
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
