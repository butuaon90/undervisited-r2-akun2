"""Undervisited Radar: percentile-fusion breakout radar (round 2).

Ranks the eligible games (under 25,000 total visits) in a snapshot by
how likely each is to pass 100,000 visits within the next 30 days, and
writes a ranked shortlist of at most 10 ids. Scoring is relative within
the week: each game gets the average of its percentile ranks on six
signals (trend consistency, recency, breadth, quality, projection),
and only games above a fusion bar that moves with the week's kind
(platform drift) are emitted. Quiet weeks stay short, viral weeks run
long, dead weeks need an extreme score or stay empty. No network, no
randomness, standard library only; two runs write the same bytes.

Duel winner on unseen practice weeks (p03/p06/p09/p12, mean DCG 0.610)
against a Bayesian posterior variant (0.500). Both variants were tuned
on train weeks only. Snapshots with fewer than 5 eligible games use
fixed-scale normalization instead of percentile ranks.
"""
import glob
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000

# Fusion bar by week kind (0..1 units). Tuned coarsely on train weeks.
BAR = {"dead": 0.90, "quiet": 0.75, "normal": 0.75, "viral": 0.55}
# Max picks by week kind.
CAP = {"dead": 2, "quiet": 3, "normal": 6, "viral": 10}
# Fusion weights over [r2, last3, breadth, fav, sess, log_proj].
W = [0.25, 0.10, 0.30, 0.10, 0.05, 0.20]


def _median(xs):
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return 0.0
    if n % 2:
        return ys[n // 2]
    return 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _week_kind(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        half = len(d) // 2
        first = sum(d[:half])
        second = sum(d[half:])
        if first > 0:
            ratios.append(second / first)
    drift = _median(ratios) if ratios else 1.0
    if drift < 0.90:
        return "dead", drift
    if drift < 0.98:
        return "quiet", drift
    if drift < 1.08:
        return "normal", drift
    return "viral", drift


def _features(g):
    d = g["daily_visits"]
    n = len(d)
    half = n // 2
    first = sum(d[:half])
    second = sum(d[half:])
    growth = second / first if first > 0 else 0.0
    ys = [math.log(x + 1.0) for x in d]
    mx = sum(range(n)) / n if n else 0.0
    my = sum(ys) / n if n else 0.0
    den = sum((x - mx) ** 2 for x in range(n))
    slope = 0.0
    if den:
        slope = sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(range(n), ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    tot = sum(d)
    last3 = sum(d[-3:]) / tot if tot > 0 else 0.0
    med = _median(d)
    breadth = sum(1 for x in d[half:] if x >= med) / max(1, n - half)
    fav_rate = g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0
    sess = g["avg_session_min"]
    m = _clip(growth, 0.7, 1.6)
    weekly = float(second)
    proj = float(g["visits"])
    mult = m
    for decay in (1.0, 0.85, 0.70, 0.60):
        proj += weekly * mult * decay
        mult *= m
    log_proj = math.log(_clip(proj, 1000.0, 400000.0) / 100000.0)
    return [r2, min(last3, 0.8), breadth, min(fav_rate, 0.25),
            min(sess, 40.0), log_proj]


def _percentiles(values):
    """Fraction of values strictly below each value (ties share a rank)."""
    ordered = sorted(values)
    n = len(values)
    out = []
    for v in values:
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if ordered[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo / (n - 1) if n > 1 else 0.0)
    return out


def rank_games(snap, bar=None, cap=None):
    games = snap["games"]
    kind, _drift = _week_kind(games)
    bar = BAR[kind] if bar is None else bar
    cap = CAP[kind] if cap is None else cap
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not elig:
        return []
    feats = [_features(g) for g in elig]
    if len(elig) < 5:
        # Too few games for percentile ranks to mean anything (the brief's
        # 2-game example has one eligible game): normalize the same six
        # features to fixed [0, 1] scales instead, then apply the same
        # bar and cap. Never taken on real snapshots (80+ eligible games).
        scored = []
        for i, g in enumerate(elig):
            f = feats[i]
            norm = [
                _clip(f[0], 0.0, 1.0),
                _clip(f[1] / 0.8, 0.0, 1.0),
                f[2],
                _clip(f[3] / 0.25, 0.0, 1.0),
                _clip(f[4] / 40.0, 0.0, 1.0),
                1.0 / (1.0 + math.exp(-f[5])),
            ]
            score = sum(W[k] * norm[k] for k in range(6))
            if score >= bar:
                scored.append((score, g["id"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [gid for _, gid in scored[:cap]]
    cols = [[f[k] for f in feats] for k in range(6)]
    pcts = [_percentiles(col) for col in cols]
    scored = []
    for i, g in enumerate(elig):
        score = sum(W[k] * pcts[k][i] for k in range(6))
        if score >= bar:
            scored.append((score, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:cap]]


def _process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_games(snap)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) > 1:
        for arg in argv[1:]:
            if os.path.isfile(arg):
                in_path = arg
                stem = os.path.splitext(os.path.basename(arg))[0]
            else:
                stem = arg[:-3] if arg.endswith(".in") else arg
                in_path = os.path.join("/input", stem + ".in")
            _process(in_path, os.path.join("/output", stem + ".out"))
        return 0
    in_dir = "/input"
    if os.path.isdir(in_dir):
        paths = sorted(glob.glob(os.path.join(in_dir, "*.in")))
        if paths:
            for in_path in paths:
                stem = os.path.splitext(os.path.basename(in_path))[0]
                _process(in_path, os.path.join("/output", stem + ".out"))
            return 0
    data = sys.stdin.read()
    if not data.strip():
        return 0
    snap = json.loads(data)
    sys.stdout.write(json.dumps({"ranked": rank_games(snap)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

# entry: percentile-fusion radar, round 2 duel winner
