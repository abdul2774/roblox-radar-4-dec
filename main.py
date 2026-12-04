#!/usr/bin/env python3
"""Undervisited Radar v1.3 — fitted logistic forecaster for Roblox breakouts.

Reads one simulated snapshot (/input/<id>.in) and writes a ranked shortlist
of at most 10 eligible game ids (/output/<id>.out).

Method (fitted on the 12 public practice snapshots, dev 92/100,
leave-one-snapshot-out validated at 88/96 dev points, bar 0.4):
  1. Platform-drift gate: when established games (>=25k visits) drift down
     (last-day / first-day daily visits < 0.88), the week almost certainly
     has no breakout, so answer with an empty list.
  2. Per eligible game, 17 features: robust recent rate, log-linear slopes,
     30-day geometric projection vs the visits still needed, favorites
     ratio, session length, spike measures, age, history length, growth
     ratio, a new-launch flag, plus trend-quality signals — R^2 of the
     log-linear fit over the full history, slope minus platform drift
     slope, recent-5-day slope, a spike cap ratio, and a spike-capped
     projection.
  3. Ranking gates: single-day-spike games (capped level < 0.30 of the
     recent rate) are dropped, and in quiet weeks (drift < 1.3) games with
     four or fewer nonzero days are dropped — two days of data cannot
     establish a trend, and such launches are mostly noise there.
  4. Logistic regression (weights fitted offline, shipped in weights.json)
     scores each game; the shortlist takes every game within half of the
     top probability (and above the threshold), so list length follows how
     many games clear the bar instead of a fixed cap.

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
# At most 10 picks: the nDCG denominator is already maxed at 10 terms, so
# picks beyond 10 can only dilute. List length below 10 follows the
# relative bar in rank_snapshot, not a fixed cap.
MAX_PICKS = 10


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


def log_fit_r2(vals):
    """Least-squares fit of log values vs day index; returns (slope, r2)."""
    if len(vals) < 2:
        return 0.0, 0.0
    ys = [math.log(max(v, 1)) for v in vals]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    sst = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
        sst += (y - my) ** 2
    if den == 0.0 or sst == 0.0:
        return 0.0, 0.0
    slope = num / den
    icept = my - slope * mx
    ssr = 0.0
    for i, y in enumerate(ys):
        ssr += (y - (icept + slope * i)) ** 2
    return slope, max(0.0, 1.0 - ssr / sst)


def game_features(g, dslope):
    """The 17 fitted features, in the order weights.json lists them.

    Returns (features, aux): aux carries the per-game signals the ranking
    gates need (history length, recent rate, favorites share, spike cap).
    """
    dv = g["daily_visits"]
    visits = g["visits"]
    nz = [v for v in dv if v > 0]
    n_hist = len(nz)
    med = median(nz) if nz else 0.0
    rate = median(nz[-3:]) if nz else 0.0
    med5 = median(nz[-5:]) if nz else 0.0
    cap_ratio = (min(rate, 3.0 * med5) / rate) if rate > 0 else 1.0
    capped_rate = min(rate, 3.0 * med5)
    slope7 = log_slope_vals(nz[-7:])
    slope7_c = max(-0.10, min(0.18, slope7))
    slope3 = log_slope_vals(nz[-3:])
    slope3_c = max(-0.10, min(0.18, slope3))
    slope_drift = max(-0.10, min(0.18, slope7 - dslope))
    recent5 = max(-0.10, min(0.18, log_slope_vals(nz[-5:])))
    if slope7_c > 0.005:
        proj = rate * (((1.0 + slope7_c) ** 30 - 1.0) / slope7_c)
        proj_c = capped_rate * (((1.0 + slope7_c) ** 30 - 1.0) / slope7_c)
    else:
        proj = rate * 30.0
        proj_c = capped_rate * 30.0
    needed = max(BREAKOUT_TARGET - visits, 1)
    log_proj_need = math.log(max(proj, 1.0) / needed)
    log_proj_need_capped = math.log(max(proj_c, 1.0) / needed)
    _, r2_full = log_fit_r2(dv)
    log_cap = math.log(max(cap_ratio, 1e-6))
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
        r2_full,
        slope_drift,
        recent5,
        log_cap,
        log_proj_need_capped,
    ], {
        "n_hist": n_hist,
        "rate": rate,
        "fav": fav_ratio,
        "cap_ratio": cap_ratio,
    }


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


def platform_drift_slope(games):
    """Log-linear slope of summed daily visits of established games."""
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if not est:
        return 0.0
    n = max(len(g["daily_visits"]) for g in est)
    totals = [0.0] * n
    for g in est:
        for d, v in enumerate(g["daily_visits"]):
            totals[d] += v
    slope, _ = log_fit_r2([max(t, 1) for t in totals])
    return slope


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
    dslope = platform_drift_slope(games)
    med_fav = median([g["favorites"] / max(g["visits"], 1)
                      for g in games
                      if g["visits"] < ELIGIBLE_MAX_VISITS])
    weights = cfg["weights"]
    intercept = cfg["intercept"]
    mean = cfg["mean"]
    std = cfg["std"]
    spike_on = cfg.get("spike_gate", False)
    spike_cap = cfg.get("spike_cap", 0.30)
    launch_mode = cfg.get("launch_mode", "off")
    launch_rate = cfg.get("launch_rate", 500)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        feats, aux = game_features(g, dslope)
        if spike_on and aux["cap_ratio"] < spike_cap:
            continue
        if launch_mode == "excl_quiet" and drift < 1.3:
            if aux["n_hist"] <= 4:
                continue
        elif launch_mode in ("excl_quiet", "rule"):
            if aux["n_hist"] <= 4 and not (
                    aux["rate"] > launch_rate
                    and aux["fav"] > med_fav):
                continue
        z = intercept
        for w, x, m, s in zip(weights, feats, mean, std):
            z += w * (x - m) / s
        scored.append((sigmoid(z), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    top = scored[0][0]
    bar = max(cfg["threshold"], cfg.get("frac", 0.5) * top)
    return [gid for p, gid in scored if p >= bar][:MAX_PICKS]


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
    cfg.setdefault("frac", 0.5)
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
