#!/usr/bin/env python3
"""Undervisited Radar v1.1 — fitted logistic forecaster for Roblox breakouts.

Reads one simulated snapshot (/input/<id>.in) and writes a ranked shortlist
of at most 10 eligible game ids (/output/<id>.out).

Method (fitted on the 12 public practice snapshots, dev 76/100,
leave-one-snapshot-out validated at 72/96 dev points, bar 0.4;
v1.1: viral cap 10, LOSO-validated, no regression):
  1. Platform-drift gate: when established games (>=25k visits) drift down
     (last-day / first-day daily visits < 0.88), the week almost certainly
     has no breakout, so answer with an empty list.
  2. Per eligible game, 12 features: robust recent rate, log-linear slopes,
     30-day geometric projection vs the visits still needed, favorites
     ratio, session length, spike measures, age, history length, growth
     ratio and a new-launch flag.
  3. Logistic regression (weights fitted offline, shipped in weights.json)
     scores each game; picks above a probability threshold, with the list
     length capped by the week's drift (2 / 4 / 8).

Stdlib only. Fully deterministic: no randomness, ties broken by game id.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "weights.json")

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
GATE = 0.88
THRESHOLD = 0.03
# Viral cap is 10, not 8: when a week has >10 breakouts the nDCG denominator
# is already maxed at 10 terms, so picks 9-10 can only add gain, never dilute.
CAPS = (2, 4, 10)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(xs[n // 2])
    return (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def log_slope_vals(vals):
    """Per-day log-linear slope over the given daily values (oldest first)."""
    if len(vals) < 2:
        return 0.0
    ys = [math.log(max(v, 1)) for v in vals]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def game_features(g):
    """The 12 fitted features, in the order weights.json lists them."""
    dv = g["daily_visits"]
    visits = g["visits"]
    nz = [v for v in dv if v > 0]
    n_hist = len(nz)
    med = median(nz) if nz else 0.0
    rate = median(nz[-3:]) if nz else 0.0
    slope7 = log_slope_vals(nz[-7:])
    slope7_c = max(-0.10, min(0.18, slope7))
    slope3 = log_slope_vals(nz[-3:])
    slope3_c = max(-0.10, min(0.18, slope3))
    if slope7_c > 0.005:
        proj = rate * (((1.0 + slope7_c) ** 30 - 1.0) / slope7_c)
    else:
        proj = rate * 30.0
    needed = max(BREAKOUT_TARGET - visits, 1)
    log_proj_need = math.log(max(proj, 1.0) / needed)
    fav_ratio = g["favorites"] / max(visits, 1)
    session = float(g["avg_session_min"])
    spike = (max(dv) / med) if med > 0 else 1.0
    log_spike = math.log(max(spike, 1.0))
    last_spike = (dv[-1] / med) if med > 0 else 1.0
    log_last_spike = math.log(max(last_spike, 1.0))
    log_age = math.log(max(g["days_since_release"], 1))
    log_rate = math.log1p(rate)
    first7 = dv[:7]
    last7 = dv[-7:]
    growth = math.log((sum(last7) / len(last7) + 1.0) /
                      (sum(first7) / len(first7) + 1.0))
    is_new = 1.0 if g["days_since_release"] <= 14 else 0.0
    return [
        log_rate,
        slope7_c,
        slope3_c,
        log_proj_need,
        fav_ratio,
        session,
        log_spike,
        log_last_spike,
        log_age,
        float(min(n_hist, 14)),
        growth,
        is_new,
    ]


def platform_drift(games):
    """Last-day / first-day daily visits summed over established games."""
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if not est:
        return 1.0
    first = sum(g["daily_visits"][0] for g in est)
    last = sum(g["daily_visits"][-1] for g in est)
    if first <= 0:
        return 1.0
    return last / first


def load_weights():
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank_snapshot(snap, cfg):
    games = snap["games"]
    drift = platform_drift(games)
    if drift < cfg["gate"]:
        return []
    weights = cfg["weights"]
    intercept = cfg["intercept"]
    mean = cfg["mean"]
    std = cfg["std"]
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        feats = game_features(g)
        z = intercept
        for w, x, m, s in zip(weights, feats, mean, std):
            z += w * (x - m) / s
        scored.append((sigmoid(z), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift < 1.0:
        cap = cfg["caps"][0]
    elif drift < 1.3:
        cap = cfg["caps"][1]
    else:
        cap = cfg["caps"][2]
    return [gid for p, gid in scored if p >= cfg["threshold"]][:cap]


def process_file(in_path, out_path, cfg):
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    ranked = rank_snapshot(snap, cfg)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    cfg = load_weights()
    cfg.setdefault("gate", GATE)
    cfg.setdefault("threshold", THRESHOLD)
    cfg.setdefault("caps", list(CAPS))
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"), cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
