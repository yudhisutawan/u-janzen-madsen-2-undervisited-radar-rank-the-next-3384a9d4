#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in (falling back
to ./input/<id>.in when run locally) and writes {"ranked": [...]} to
/output/<id>.out: the eligible games (under 25,000 total visits) most likely
to pass 100,000 visits within the 30 days after the snapshot, likeliest
first, at most ten of them.

How it works
------------
A histogram gradient-boosting ranker with a logistic loss, fitted offline on
the twelve public practice snapshots. Five independently seeded forests of
400 depth-3 trees each score every eligible game; the fitted trees and their
quantile bin edges ship in model.json next to this file, and this program
only evaluates them -- it does no fitting of its own.

Two week-level guards keep the list honest:

* Platform gate. In a week where nothing breaks out, the whole platform
  drifts down. The median ratio of last-week to first-week daily visits
  across the snapshot separates dead weeks (below 0.92 in every practice
  dead week) from live ones (0.946 and up), so a dead-looking week answers
  with an empty list -- the only answer that scores on such a week.
* Borderline band. A week whose platform ratio sits just above the gate
  but whose typical game is still shrinking (median robust slope below
  -0.005) is treated as dead too.

Pick count follows the model's own arithmetic: either the expected number
of breakouts (the probabilities summed, clamped to 1..10) or the count that
maximizes the expected score under the official scoring formula, whichever
policy model.json names. Games are ordered by their averaged probability,
ties broken by id so the two graded runs always write identical bytes.

Stdlib only, deterministic, no network, and it never writes into its own
repository: the only file it writes is the answer in /output.
"""

import bisect
import json
import math
import os
import statistics
import sys

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

ELIGIBLE_BELOW = 25000          # a game is eligible below this many visits
BREAKOUT_AT = 100000            # visits a breakout reaches within 30 days
HORIZON_DAYS = 30               # days after the snapshot the outcome covers
MAX_PICKS = 10
GATE_RATIO = 0.92               # platform median growth below this: dead week
GATE_BAND = 0.95                # borderline band for the slope guard
GATE_SLOPE = -0.005             # median robust slope below this: dead week
FIRST_WEEK_MIN_MEAN = 20        # games need this much early traffic to count
                               # toward the platform ratio

# Rank weights of the official score: rank i (1-based) earns 1/log2(i+1).
_RANK_WEIGHTS = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------

def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _median(values):
    return statistics.median(values) if values else 0.0


def _log_ratio(numerator, denominator):
    """log((numerator + 1) / (denominator + 1)), safe for zeros."""
    return math.log((numerator + 1.0) / (denominator + 1.0))


def _ols_log_slope(days):
    """Ordinary least-squares slope of log(daily visits) over the nonzero
    days, indexed by their position in the series. Returns 0 when there are
    too few nonzero days to fit a line."""
    points = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    if len(points) < 3:
        return 0.0
    mx = _mean([p[0] for p in points])
    my = _mean([p[1] for p in points])
    denom = sum((x - mx) ** 2 for x, _ in points)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in points) / denom


def _robust_log_slope(series):
    """Theil-Sen slope of log(3-day moving average): the median slope over
    all pairs of days. Resistant to single-day spikes, which is the point:
    one viral day must not read as sustained growth."""
    moving = [sum(series[i:i + 3]) / 3.0 for i in range(len(series) - 2)]
    points = [(i, math.log(v)) for i, v in enumerate(moving) if v > 0]
    if len(points) < 2:
        return 0.0
    slopes = []
    for a in range(len(points)):
        xa, ya = points[a]
        for b in range(a + 1, len(points)):
            xb, yb = points[b]
            slopes.append((yb - ya) / (xb - xa))
    # Upper median, the same convention the offline fit uses: with an even
    # number of pairwise slopes this takes the upper middle one, not the
    # average of the two middles. Matching the fit exactly matters, because
    # the trees were binned on these precise values.
    slopes.sort()
    return slopes[len(slopes) // 2]


def _exp_projection(level, daily_rate):
    """Visits over the next 30 days if daily visits compound at daily_rate
    from the given level, with the rate capped so a short hot streak cannot
    project absurd totals."""
    rate = max(0.0, min(daily_rate, 0.30))
    if level <= 0.0:
        return 0.0
    # A zero rate is a flat projection (level times 30 days), not zero:
    # a game holding its level still accumulates thirty days of it.
    return level * sum(math.exp(rate * t) for t in range(1, HORIZON_DAYS + 1))


# --------------------------------------------------------------------------
# Per-game signals
# --------------------------------------------------------------------------

def describe_game(game):
    """Turn one game record into the 35 named signals the fitted trees
    expect. Every signal comes only from this game's own record: its total
    visits, favorites, session length, age, and its 14 daily counts."""
    daily = game["daily_visits"]
    span = len(daily)
    total = game["visits"]
    age = game["days_since_release"]

    # The window the game has actually been alive for.
    alive = daily[-min(age, span):] if min(age, span) > 0 else daily
    alive_mean = _mean(alive)

    last3 = _mean(daily[-3:])
    last7 = _mean(daily[-7:])
    first7 = _mean(daily[:7])
    prev3 = _mean(daily[-6:-3])
    med3 = _median(daily[-3:])
    med7 = _median(daily[-7:])
    med_prev3 = _median(daily[-6:-3])
    med_first7 = _median(daily[:7])

    # Growth, measured two robust ways: medians, and the Theil-Sen slope
    # of the log moving average.
    med_growth = _log_ratio(med3, med_prev3)
    week_growth = _log_ratio(med7, med_first7)
    steady_slope = _robust_log_slope(daily)
    launch_slope = _ols_log_slope(daily)

    overall_mean = _mean(daily)
    if overall_mean > 0:
        spread = math.sqrt(sum((v - overall_mean) ** 2 for v in daily) / span)
        cv = spread / overall_mean
    else:
        cv = 0.0

    fav_share = game["favorites"] / max(total, 1)
    session = game["avg_session_min"]
    log_session = math.log(max(session, 0.1))

    # How much more the game needs, and whether its current level covers it.
    shortfall = BREAKOUT_AT - total
    needed_per_day = shortfall / float(HORIZON_DAYS)
    cover = alive_mean / max(needed_per_day, 1.0)

    # Two projections of the next 30 days: one from the median growth,
    # one from the robust slope. Both compound from the alive level.
    proj_from_med = _exp_projection(alive_mean, med_growth)
    proj_from_slope = _exp_projection(alive_mean, steady_slope)

    nonzero = [v for v in daily if v > 0]
    first_live = nonzero[0] if nonzero else 0.0

    # How often the last week kept climbing, and how much of it sat above
    # the first week's level.
    recent = daily[-7:]
    climbs = sum(1 for i in range(1, 7) if recent[i] > recent[i - 1])
    up_days = climbs / 6.0
    above_first = (
        sum(1 for v in recent if v > first7) / 7.0 if first7 > 0 else 0.0
    )

    log_alive = math.log(alive_mean + 1.0)

    return {
        "log_act": log_alive,
        "log_last3": math.log(last3 + 1.0),
        "log_med3": math.log(med3 + 1.0),
        "log_last7": math.log(last7 + 1.0),
        "log_last1": math.log(daily[-1] + 1.0),
        "s_med": med_growth,
        "s_77": week_growth,
        "slope_ma": steady_slope,
        "ratio7": last7 / max(first7, 1.0),
        "ratio3": last3 / max(prev3, 1.0),
        "fav": fav_share,
        "log_sess": log_session,
        "log_age": math.log(age),
        "is_new": 1.0 if age <= 3 else 0.0,
        "nz": float(len(nonzero)),
        "log_cover": math.log(cover + 0.01),
        "log_proj_med": math.log(proj_from_med + 1.0),
        "log_proj_ma": math.log(proj_from_slope + 1.0),
        "spike": max(daily) / max(med7, 1.0),
        "last1_med3": daily[-1] / max(med3, 1.0),
        "max3_med3": max(daily[-3:]) / max(med3, 1.0),
        "cv": cv,
        "up_days": up_days,
        "above_first": above_first,
        "fav_x_s": fav_share * med_growth,
        "sess_x_s": log_session * med_growth,
        "log_visits": math.log(total + 1.0),
        "headroom": (ELIGIBLE_BELOW - total) / float(ELIGIBLE_BELOW),
        "slope_nz": launch_slope,
        "decline3": daily[-1] / max(max(daily[-3:-1]) if span >= 3 else 1.0, 1.0),
        "med3_over_med7": med3 / max(med7, 1.0),
        "first_nz": first_live / max(alive_mean, 1.0),
        "fav_x_logact": fav_share * log_alive,
        "sess_x_logact": log_session * log_alive,
        "nz_frac": len(nonzero) / float(span),
    }


# --------------------------------------------------------------------------
# Week-level guards
# --------------------------------------------------------------------------

def platform_growth(games):
    """Median ratio of last-week to first-week mean daily visits across the
    snapshot, over games with enough early traffic for the ratio to mean
    anything. Viral weeks sit well above 1, dead weeks below 0.92."""
    ratios = []
    for game in games:
        daily = game["daily_visits"]
        early = _mean(daily[:7])
        if early > FIRST_WEEK_MIN_MEAN:
            ratios.append(_mean(daily[-7:]) / early)
    return _median(ratios)


def week_is_dead(games, signals, slope_index):
    """True when the snapshot looks like a week where nothing breaks out:
    either the platform is drifting down, or it sits just above the gate
    while the typical eligible game is still shrinking."""
    growth = platform_growth(games)
    if growth < GATE_RATIO:
        return True
    if growth < GATE_BAND:
        typical_slope = _median([row[slope_index] for row in signals])
        if typical_slope < GATE_SLOPE:
            return True
    return False


# --------------------------------------------------------------------------
# Fitted forest evaluation (pure Python, no numpy)
# --------------------------------------------------------------------------

def _bin_row(values, edges):
    """Quantile-bin one game's signals with the stored edges."""
    return [bisect.bisect_right(edges[j], values[j]) for j in range(len(values))]


def _tree_values(nodes, binned_rows):
    """Leaf value of one tree for every game, by splitting the game set
    node by node instead of walking each game down the tree."""
    out = [0.0] * len(binned_rows)
    stack = [(0, list(range(len(binned_rows))))]
    while stack:
        node, members = stack.pop()
        entry = nodes[node]
        if entry[0] == -1:
            value = entry[4]
            for i in members:
                out[i] = value
            continue
        # Node layout: [feature, bin threshold, left child, right child,
        # leaf value]. A leaf has feature -1 and is handled above; here
        # the last slot is 0.0 and carries no value.
        feature, threshold, left, right, _leaf = entry
        goes_left = [i for i in members if binned_rows[i][feature] <= threshold]
        goes_right = [i for i in members if binned_rows[i][feature] > threshold]
        stack.append((left, goes_left))
        stack.append((right, goes_right))
    return out


def _sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def forest_probabilities(model, rows):
    """Average breakout probability over the seeded forests in the model.
    Each forest contributes its base log-odds plus the learning rate times
    every tree's leaf value; the average is taken in probability space."""
    seeds = model["trees"]
    per_seed = []
    for forest in seeds:
        edges = forest["edges"]
        binned = [_bin_row(row, edges) for row in rows]
        totals = [forest["base"]] * len(rows)
        for nodes in forest["trees"]:
            values = _tree_values(nodes, binned)
            rate = forest["lr"]
            for i, value in enumerate(values):
                totals[i] += rate * value
        per_seed.append([_sigmoid(t) for t in totals])
    count = len(rows)
    return [
        sum(seed[i] for seed in per_seed) / len(per_seed) for i in range(count)
    ]


# --------------------------------------------------------------------------
# Pick count policies
# --------------------------------------------------------------------------

def _expected_count(probabilities):
    """How many breakouts the model expects: its probabilities summed,
    at least one pick, at most ten."""
    return max(1, min(MAX_PICKS, int(round(sum(probabilities)))))


def _best_expected_score_count(ordered_probs):
    """The pick count maximizing the expected official score, under the
    model's probabilities. Each extra pick adds its probability times its
    rank weight to the numerator, but once the list outgrows the expected
    number of breakouts it also grows the denominator."""
    total_expected = sum(ordered_probs)
    best_count, best_value = 1, -1.0
    for count in range(1, min(MAX_PICKS, len(ordered_probs)) + 1):
        numerator = sum(
            _RANK_WEIGHTS[i] * ordered_probs[i] for i in range(count)
        )
        span = min(max(count, total_expected), float(MAX_PICKS))
        whole = int(span)
        denominator = sum(_RANK_WEIGHTS[:whole])
        if span > whole:
            denominator += (span - whole) * _RANK_WEIGHTS[whole]
        value = numerator / denominator if denominator else 0.0
        if value > best_value:
            best_value, best_count = value, count
    return best_count


def choose_picks(probabilities, ids, policy):
    """Rank eligible games by probability (id breaks ties) and keep the
    policy's count of them."""
    order = sorted(range(len(ids)), key=lambda i: (-probabilities[i], ids[i]))
    ranked_probs = [probabilities[i] for i in order]
    if policy == "expscore":
        count = _best_expected_score_count(ranked_probs)
    else:
        count = _expected_count(ranked_probs)
    return [ids[i] for i in order[:count]]


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def _find_case_file(directory):
    """The single .in file in a directory, or None."""
    if not os.path.isdir(directory):
        return None
    found = sorted(
        name for name in os.listdir(directory) if name.endswith(".in")
    )
    return os.path.join(directory, found[0]) if found else None


def main():
    here = os.path.dirname(os.path.abspath(__file__))

    # The grader mounts the case at /input/<id>.in; the local kit harness
    # instead drops it in ./input/<id>.in next to the working directory.
    case_path = _find_case_file("/input") or _find_case_file(
        os.path.join(os.getcwd(), "input")
    )
    if case_path is None:
        raise SystemExit("no .in file found in /input or ./input")
    case_id = os.path.splitext(os.path.basename(case_path))[0]

    with open(case_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    games = snapshot["games"]

    with open(os.path.join(here, "model.json"), "r", encoding="utf-8") as handle:
        model = json.load(handle)
    feature_names = model["features"]
    slope_index = feature_names.index("slope_ma")

    eligible = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    ids = [g["id"] for g in eligible]
    rows = [
        [describe_game(g)[name] for name in feature_names] for g in eligible
    ]

    if not eligible or week_is_dead(games, rows, slope_index):
        ranked = []
    else:
        probabilities = forest_probabilities(model, rows)
        ranked = choose_picks(probabilities, ids, model.get("policy", "expected"))

    os.makedirs("/output", exist_ok=True)
    out_path = os.path.join("/output", case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
