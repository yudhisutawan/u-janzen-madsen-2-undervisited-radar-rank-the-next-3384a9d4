#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Stdlib only, deterministic, no network.

Method (fitted offline on the 12 public practice snapshots):
  * Per-game features: robust growth slopes (median-based, spike resistant),
    recent level vs. the visits still needed to reach 100k, exponential
    30-day projection, favorites/session staying-power signals, age.
  * A small histogram gradient-boosted-trees model (5 seeds x 400 depth-3
    trees, quantile-binned) scores each eligible game.  See model.json
    (fitted weights).
  * Week gate: if the platform-wide median daily-visits ratio (last 7 days
    vs first 7) is below 0.92 the week is a no-breakout week -> empty list
    (an empty list scores 1 there, any pick scores 0).
  * Pick count: the k (1-10) maximising the expected official score under
    the model's probabilities; in viral weeks that is 10, in quiet weeks
    2-4, so weak extra picks do not dilute the score through the
    denominator.
"""
import json
import math
import os
import statistics
import sys
from bisect import bisect_left

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- features
def _theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    if not slopes:
        return 0.0
    slopes.sort()
    return slopes[len(slopes) // 2]


def _log_slope(d):
    xs, ys = [], []
    for i, x in enumerate(d):
        if x > 0:
            xs.append(i)
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    d = list(g["daily_visits"])
    n = len(d)
    v = g["visits"]
    age = max(int(g["days_since_release"]), 1)
    act = min(age, n)
    act_days = d[-act:] if act > 0 else d
    act_mean = sum(act_days) / max(len(act_days), 1)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else first7
    med3 = statistics.median(d[-3:])
    med7 = statistics.median(d[-7:])
    med_prev3 = statistics.median(d[-6:-3]) if n >= 6 else med3
    med_first7 = statistics.median(d[:7])
    s_med = math.log((med3 + 1) / (med_prev3 + 1))
    s_77 = math.log((med7 + 1) / (med_first7 + 1))
    ma = [sum(d[i:i + 3]) / 3.0 for i in range(n - 2)]
    xs, ys = [], []
    for i, x in enumerate(ma):
        if x > 0:
            xs.append(i)
            ys.append(math.log(x))
    slope_ma = _theil_sen(xs, ys) if len(xs) >= 2 else 0.0
    mean = sum(d) / n if n else 0.0
    cv = (statistics.pstdev(d) / mean) if mean > 0 else 0.0
    fav = g["favorites"] / max(v, 1)
    sess = float(g["avg_session_min"])
    need = 100000 - v
    req = need / 30.0
    r = max(0.0, min(s_med, 0.30))
    proj_med = act_mean * sum(math.exp(r * t) for t in range(1, 31)) if act_mean > 0 else 0.0
    r2 = max(0.0, min(slope_ma, 0.30))
    proj_ma = act_mean * sum(math.exp(r2 * t) for t in range(1, 31)) if act_mean > 0 else 0.0
    nz = sum(1 for x in d if x > 0)
    log_act = math.log(act_mean + 1)
    log_sess = math.log(sess) if sess > 0 else 0.0
    slope_nz = _log_slope(d)
    nz_vals = [x for x in d if x > 0]
    f = {
        "log_act": log_act,
        "log_last3": math.log(last3 + 1),
        "log_med3": math.log(med3 + 1),
        "log_last7": math.log(last7 + 1),
        "log_last1": math.log(d[-1] + 1),
        "s_med": s_med,
        "s_77": s_77,
        "slope_ma": slope_ma,
        "ratio7": last7 / max(first7, 1),
        "ratio3": last3 / max(prev3, 1),
        "fav": fav,
        "log_sess": log_sess,
        "log_age": math.log(age),
        "is_new": 1.0 if age <= 3 else 0.0,
        "nz": float(nz),
        "log_cover": math.log(act_mean / max(req, 1) + 0.01),
        "log_proj_med": math.log(proj_med + 1),
        "log_proj_ma": math.log(proj_ma + 1),
        "spike": max(d) / max(med7, 1),
        "last1_med3": d[-1] / max(med3, 1),
        "max3_med3": max(d[-3:]) / max(med3, 1),
        "cv": cv,
        "up_days": sum(1 for i in range(1, 7) if d[-7 + i] > d[-7 + i - 1]) / 6.0,
        "above_first": (sum(1 for x in d[-7:] if x > first7) / 7.0) if first7 > 0 else 0.0,
        "fav_x_s": fav * s_med,
        "sess_x_s": log_sess * s_med,
        "log_visits": math.log(v + 1),
        "headroom": (25000 - v) / 25000.0,
        "slope_nz": slope_nz,
        "decline3": d[-1] / max(max(d[-3:-1]) if n >= 3 else 1, 1),
        "med3_over_med7": med3 / max(med7, 1),
        "first_nz": nz_vals[0] / max(act_mean, 1) if nz_vals else 0.0,
        "fav_x_logact": fav * log_act,
        "sess_x_logact": log_sess * log_act,
        "nz_frac": len(nz_vals) / n if n else 0.0,
    }
    return f


# ------------------------------------------------------------------- model
def load_model():
    path = os.path.join(HERE, "model.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _bin_value(edges, x):
    return bisect_left(edges, x)


def _tree_value(nodes, bins):
    idx = 0
    while True:
        node = nodes[idx]
        feat, thr, left, right, val = node
        if feat < 0:
            return val
        idx = left if bins[feat] <= thr else right


def predict_hgbm(model, feats_list):
    """Mean probability over the seeded HGBM ensembles."""
    names = model["features"]
    probs = None
    for ens in model["trees"]:
        edges = ens["edges"]
        base = ens["base"]
        lr = ens.get("lr", 0.04)
        # bin each game's features once per ensemble (edges are per-seed)
        bins_list = [
            [_bin_value(edges[j], fdict[names[j]]) for j in range(len(names))]
            for fdict in feats_list
        ]
        F = [base] * len(feats_list)
        for tree_nodes in ens["trees"]:
            for k in range(len(feats_list)):
                F[k] += lr * _tree_value(tree_nodes, bins_list[k])
        p = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))) for z in F]
        probs = p if probs is None else [a + b for a, b in zip(probs, p)]
    n = max(len(model["trees"]), 1)
    return [x / n for x in probs]


def predict_logreg(model, feats_list):
    lr = model.get("logreg")
    if not lr:
        return None
    names = model["features"]
    w, b, mu, sd = lr["w"], lr["b"], lr["mu"], lr["sd"]
    out = []
    for fdict in feats_list:
        z = b
        for j, name in enumerate(names):
            z += w[j] * (fdict[name] - mu[j]) / sd[j]
        z = max(-30.0, min(30.0, z))
        out.append(1.0 / (1.0 + math.exp(-z)))
    return out


def rank_percentile(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for rank, i in enumerate(order):
        ranks[i] = rank / max(len(values) - 1, 1)
    return ranks


# -------------------------------------------------------------------- main
def solve(snapshot, model):
    games = snapshot["games"]
    # platform drift: median over games of (mean last 7 / mean first 7)
    ratios = []
    for g in games:
        d = g["daily_visits"]
        f7 = sum(d[:7]) / 7.0
        l7 = sum(d[-7:]) / 7.0
        if f7 > 20:
            ratios.append(l7 / f7)
    med_ratio = statistics.median(ratios) if ratios else 1.0

    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats_list = [game_features(g) for g in elig]

    # no-breakout week gate
    if med_ratio < model["gate_mr"]:
        return []
    if med_ratio < model["gate_mr_band"]:
        med_slope = statistics.median([f["slope_ma"] for f in feats_list])
        if med_slope < model["gate_slope"]:
            return []

    probs = predict_hgbm(model, feats_list)
    lr_probs = predict_logreg(model, feats_list)
    if lr_probs is not None:
        w_lr = model["logreg"]["weight"]
        rank_h = rank_percentile(probs)
        rank_l = rank_percentile(lr_probs)
        blended = [(1.0 - w_lr) * a + w_lr * b for a, b in zip(rank_h, rank_l)]
    else:
        blended = probs

    order = sorted(range(len(elig)), key=lambda i: (-blended[i], elig[i]["id"]))
    # choose the pick count k (1..10) maximising the expected official score
    # under the model's probabilities
    w = [1.0 / math.log2(i + 1) for i in range(1, 11)]
    probs_sorted = [probs[i] for i in order]
    nbo_hat = sum(probs)
    best_k, best_e = 1, -1.0
    for k in range(1, min(10, len(order)) + 1):
        num = sum(w[i] * probs_sorted[i] for i in range(k))
        m = max(k, nbo_hat)
        m = min(m, 10.0)
        mi = int(math.ceil(m))
        den = sum(w[:mi]) if m > int(m) else sum(w[:int(m)])
        e = num / den if den else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [elig[i]["id"] for i in order[:best_k]]


def find_input():
    # argv[1] may name the input file directly
    for arg in sys.argv[1:]:
        if arg.endswith(".in") and os.path.isfile(arg):
            return arg
    for base in ("/input", os.path.join(os.getcwd(), "input"), os.path.join(HERE, "input")):
        if os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                return os.path.join(base, ins[0])
    # last resort: stdin is closed by the harness, but allow local testing
    return None


def main():
    in_path = find_input()
    if in_path is None:
        sys.stderr.write("no input file found\n")
        return 2
    case_id = os.path.basename(in_path)[:-3]
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    model = load_model()
    picks = solve(snapshot, model)
    out_text = json.dumps({"ranked": picks}, separators=(",", ":"))
    out_dir = None
    for arg in sys.argv[1:]:
        if arg.endswith(".out"):
            out_dir = os.path.dirname(arg) or "."
            out_path = arg
            break
    if out_dir is None:
        out_dir = None
        for base in ("/output", os.path.join(os.getcwd(), "output"),
                     os.path.join(HERE, "output")):
            if os.path.isdir(base):
                out_dir = base
                break
        if out_dir is None:
            out_dir = os.path.join(os.getcwd(), "output")
        out_path = os.path.join(out_dir, case_id + ".out")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
