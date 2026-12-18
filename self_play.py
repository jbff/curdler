#!/usr/bin/env python3
"""Self-play: the solver plays Wordle against known solutions.

Given a solution, the engine plays the exact policy the interactive solver
suggests (``wordle_core.select_guess`` over the shared feedback matrix, with
hard-mode legality narrowing), scoring each guess against the solution, until
it hits all-green. Run over the whole answer list to get the strategy's
turn distribution, hardest words, costliest first-turn buckets, and more.

Examples:
    uv run self_play.py crane                 # play one word, show the game
    uv run self_play.py --hard crane nymph    # hard mode, two games
    uv run self_play.py --all                 # full stats, normal mode
    uv run self_play.py --all --both          # normal vs hard, side by side
    uv run self_play.py --all --opener CRANE --opener RAISE   # compare openers
    uv run self_play.py --all --top-openers 10 --hard         # cache's top 10
    uv run self_play.py --sample 200 --seed 7  # random subset
    uv run self_play.py --all --csv games.csv --json summary.json

Because the policy is deterministic and every answer is equally likely, the
mean over ``--all`` is exactly the analyzer's expected-turns figure for the
opener; ``--verify`` recomputes that independently and checks they agree.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

import wordle_core as wc
from wordle_solver import CACHE_PATH, DEFAULT_OPENING

HERE = os.path.dirname(os.path.abspath(__file__))
TURN_GUARD = 20  # policy-bug detector: no healthy game gets near this


# --- Engine ---------------------------------------------------------------


@dataclass
class Game:
    solution: str
    guesses: list[str] = field(default_factory=list)
    patterns: list[int] = field(default_factory=list)
    # candidates[k] = solutions still possible when guess k+1 was chosen
    candidates: list[int] = field(default_factory=list)

    @property
    def turns(self) -> int:
        return len(self.guesses)


class SelfPlayer:
    """Plays the solver's policy against chosen solutions.

    Decisions depend only on the (guess, pattern) history, so they are
    memoized by history: a full ``--all`` run evaluates each decision node of
    the policy tree once, however many solutions pass through it.
    """

    def __init__(self, words: list[str], matrix: np.ndarray, opener: str, hard: bool):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        if opener not in self.index:
            raise ValueError(f"opener {opener} is not in the word list")
        self.matrix = matrix
        self.opener = opener
        self.hard = hard
        self._decisions: dict[tuple, int] = {}

    def _next_guess(self, history: tuple, S: np.ndarray, legal: np.ndarray | None) -> int:
        if not history:
            return self.index[self.opener]
        g = self._decisions.get(history)
        if g is None:
            g = wc.select_guess(S, legal, self.matrix)
            self._decisions[history] = g
        return g

    def play(self, solution: str) -> Game:
        sol = self.index.get(solution)
        if sol is None:
            raise ValueError(f"{solution} is not in the word list; the solver can never guess it")
        n = len(self.words)
        S = np.arange(n, dtype=np.intp)
        legal = np.ones(n, dtype=bool) if self.hard else None
        game = Game(solution)
        history: tuple = ()
        while True:
            g = self._next_guess(history, S, legal)
            p = int(self.matrix[g, sol])
            game.guesses.append(self.words[g])
            game.patterns.append(p)
            game.candidates.append(int(S.size))
            if p == wc.PATTERN_ALL_GREEN:
                return game
            if game.turns >= TURN_GUARD:
                raise AssertionError(f"policy bug: {solution} unsolved after {TURN_GUARD} turns")
            S = wc.compatibility_set(S, g, p, self.matrix)
            if legal is not None:
                legal = legal & (self.matrix[g] == p)
            history += ((g, p),)


# --- Helpers --------------------------------------------------------------


class Style:
    def __init__(self, enabled: bool):
        e = enabled
        self.G = "\033[92m" if e else ""
        self.Y = "\033[93m" if e else ""
        self.R = "\033[91m" if e else ""
        self.C = "\033[96m" if e else ""
        self.B = "\033[1m" if e else ""
        self.D = "\033[2m" if e else ""
        self.E = "\033[0m" if e else ""


def pattern_digits(p: int) -> list[int]:
    return [(p // 3**i) % 3 for i in range(5)]


def tiles(p: int) -> str:
    return "".join("⬛🟨🟩"[d] for d in pattern_digits(p))


def letters(p: int) -> str:
    return "".join("XYG"[d] for d in pattern_digits(p))


def default_opener(words: list[str], hard: bool) -> tuple[str, str]:
    """Opening the interactive solver would use: (word, source)."""
    metric = "hard_expected_turns" if hard else "expected_turns_normal"
    try:
        with open(CACHE_PATH) as f:
            cache = json.load(f)
        if cache.get("word_count") == len(words):
            word = cache["best"][metric]
            if word in words:
                return word, "analysis cache"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return DEFAULT_OPENING, "default (analysis cache unavailable or stale)"


def cache_top_openers(words: list[str], hard: bool, n: int) -> list[str]:
    metric = "hard_expected_turns" if hard else "expected_turns_normal"
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    if cache.get("word_count") != len(words):
        sys.exit("error: starting_words.json is stale for this word list; rerun the analyzer")
    return [w for w, _ in cache["rankings"][metric][:n]]


def percentile(sorted_vals: list[int], q: float) -> float:
    return float(np.percentile(sorted_vals, q))


# --- Statistics -----------------------------------------------------------


def summarize(games: list[Game], max_turns: int) -> dict:
    turns = sorted(g.turns for g in games)
    n = len(turns)
    dist = Counter(turns)
    max_k = max(turns)
    after = defaultdict(list)  # candidates left after guess k, over all games
    for g in games:
        for k in range(1, max_k + 1):
            # remaining after guess k: the next decision's pool, or 0 once solved
            if k < g.turns:
                after[k].append(g.candidates[k])
            else:
                after[k].append(0)
    return {
        "games": n,
        "mean": statistics.fmean(turns),
        "median": statistics.median(turns),
        "stdev": statistics.pstdev(turns) if n > 1 else 0.0,
        "min": turns[0],
        "max": turns[-1],
        "mode": dist.most_common(1)[0][0],
        "p90": percentile(turns, 90),
        "p95": percentile(turns, 95),
        "p99": percentile(turns, 99),
        "total_guesses": sum(turns),
        "distribution": {k: dist.get(k, 0) for k in range(1, max_k + 1)},
        "win_rate": sum(1 for t in turns if t <= max_turns) / n,
        "fails": sorted(g.solution for g in games if g.turns > max_turns),
        "mean_remaining_after": {k: statistics.fmean(v) for k, v in after.items()},
        "solved_by": {k: sum(dist.get(j, 0) for j in range(1, k + 1)) / n for k in range(1, max_k + 1)},
    }


def bucket_report(games: list[Game]) -> list[dict]:
    """Group games by first-turn feedback; cost = bucket's share of total guesses
    beyond the opener."""
    buckets: dict[int, list[Game]] = defaultdict(list)
    for g in games:
        buckets[g.patterns[0]].append(g)
    n = len(games)
    rows = []
    for p, gs in buckets.items():
        t = [g.turns for g in gs]
        second = Counter(g.guesses[1] for g in gs if g.turns > 1)
        rows.append({
            "pattern": p,
            "size": len(gs),
            "mean": statistics.fmean(t),
            "max": max(t),
            "contribution": sum(x - 1 for x in t) / n,  # turns this bucket adds to the overall mean
            "second_guess": second.most_common(1)[0][0] if second else "-",
        })
    rows.sort(key=lambda r: -r["contribution"])
    return rows


# --- Output ---------------------------------------------------------------


def print_game(game: Game, st: Style, max_turns: int) -> None:
    for k, (w, p, c) in enumerate(zip(game.guesses, game.patterns, game.candidates), 1):
        print(f"  {k}. {w}  {tiles(p)}  {st.D}{letters(p)}  ({c} candidate{'s' if c != 1 else ''}){st.E}")
    color = st.G if game.turns <= max_turns else st.R
    verdict = "solved" if game.turns <= max_turns else f"solved, but past the {max_turns}-guess limit"
    print(f"  {color}{st.B}{verdict} in {game.turns}{st.E}")


def print_report(label: str, games: list[Game], s: dict, st: Style, args, elapsed: float) -> None:
    print(f"\n{st.B}{st.C}=== {label} ==={st.E}")
    print(f"games {s['games']}   time {elapsed:.1f}s")
    print(f"mean {st.B}{s['mean']:.4f}{st.E}   median {s['median']:g}   mode {s['mode']}   "
          f"stdev {s['stdev']:.3f}   min {s['min']}   max {s['max']}")
    print(f"p90 {s['p90']:g}   p95 {s['p95']:g}   p99 {s['p99']:g}   total guesses {s['total_guesses']}")
    fails = s["fails"]
    wc_ = st.G if not fails else st.R
    print(f"win rate (≤{args.max_turns}) {wc_}{s['win_rate'] * 100:.2f}%{st.E}"
          + (f"   fails: {', '.join(fails)}" if fails else ""))

    print(f"\n{st.B}Guess distribution{st.E}")
    peak = max(s["distribution"].values())
    for k, c in s["distribution"].items():
        bar = "█" * (round(40 * c / peak) if c else 0)
        print(f"  {k:>2} │ {bar:<40} {c:>5}  {100 * c / s['games']:6.2f}%  "
              f"(≤{k}: {100 * s['solved_by'][k]:6.2f}%)")

    print(f"\n{st.B}Mean candidates left after each guess{st.E}  {st.D}(0 once solved){st.E}")
    print("  " + "   ".join(f"#{k}: {v:.2f}" for k, v in s["mean_remaining_after"].items() if k < s["max"]))

    if args.worst and s["games"] > 1:
        print(f"\n{st.B}Hardest {min(args.worst, len(games))} solutions{st.E}")
        for g in sorted(games, key=lambda g: (-g.turns, g.solution))[: args.worst]:
            path = " → ".join(g.guesses)
            print(f"  {g.turns}  {g.solution}   {st.D}{path}{st.E}")

    if args.buckets and s["games"] > 1:
        rows = bucket_report(games)
        print(f"\n{st.B}Costliest first-guess feedback buckets{st.E}  "
              f"{st.D}({len(rows)} buckets; 'adds' = turns contributed to the mean after the opener){st.E}")
        print("  feedback  size   mean  max   adds  2nd guess")
        for r in rows[: args.buckets]:
            print(f"  {tiles(r['pattern'])} {r['size']:>5} {r['mean']:6.3f} {r['max']:>4} "
                  f"{r['contribution']:6.3f}  {r['second_guess']}")

    if args.second_guesses and s["games"] > 1:
        second = Counter(g.guesses[1] for g in games if g.turns > 1)
        print(f"\n{st.B}Most-played second guesses{st.E}  {st.D}({len(second)} distinct){st.E}")
        print("  " + ", ".join(f"{w} ×{c}" for w, c in second.most_common(args.second_guesses)))


def print_mode_diff(normal: list[Game], hard: list[Game], st: Style, limit: int) -> None:
    by_word = {g.solution: g for g in hard}
    deltas = [(h.turns - g.turns, g, h) for g in normal for h in [by_word[g.solution]]]
    worse = sorted((d for d in deltas if d[0] > 0), key=lambda d: (-d[0], d[1].solution))
    better = sorted((d for d in deltas if d[0] < 0), key=lambda d: (d[0], d[1].solution))
    same = len(deltas) - len(worse) - len(better)
    print(f"\n{st.B}{st.C}=== Normal vs hard, per solution ==={st.E}")
    print(f"hard costs more on {len(worse)}, less on {len(better)}, same on {same}")
    print(f"mean penalty for hard mode: {statistics.fmean(d[0] for d in deltas):+.4f} turns")
    if worse:
        print(f"\n{st.B}Biggest hard-mode penalties{st.E}")
        for d, g, h in worse[:limit]:
            print(f"  +{d}  {g.solution}   normal {g.turns}: {' → '.join(g.guesses)}")
            print(f"  {'':>{len(str(d)) + 1}}  {'':5}   hard   {h.turns}: {' → '.join(h.guesses)}")
    if better:
        print(f"\n{st.B}Where hard mode got lucky{st.E}")
        print("  " + ", ".join(f"{g.solution} ({d:+d})" for d, g, _ in better[:limit]))


def print_comparison(results: list[tuple[str, dict]], st: Style, max_turns: int) -> None:
    max_k = max(s["max"] for _, s in results)
    head = "  ".join(f"{k:>5}" for k in range(1, max_k + 1))
    print(f"\n{st.B}{st.C}=== Opener comparison (sorted by mean) ==={st.E}")
    print(f"  {'label':<14} {'mean':>7} {'median':>6} {'stdev':>6} {'max':>4} {'fails':>5}   {head}")
    for label, s in sorted(results, key=lambda r: (r[1]["mean"], r[1]["max"])):
        dist = "  ".join(f"{s['distribution'].get(k, 0):>5}" for k in range(1, max_k + 1))
        print(f"  {label:<14} {s['mean']:7.4f} {s['median']:>6g} {s['stdev']:6.3f} {s['max']:>4} "
              f"{len(s['fails']):>5}   {dist}")
    print(f"  {st.D}distribution columns = games solved in exactly k guesses; fails = more than {max_turns}{st.E}")


# --- Main -----------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="The solver plays Wordle against known solutions and reports statistics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:" + __doc__.split("Examples:")[1].split("Because")[0].rstrip(),
    )
    ap.add_argument("words", nargs="*", metavar="SOLUTION", help="solution word(s) to play against")
    tgt = ap.add_argument_group("which solutions")
    tgt.add_argument("--all", "-a", action="store_true", help="play every word in the list")
    tgt.add_argument("--sample", type=int, metavar="N", help="play N random words from the list")
    tgt.add_argument("--seed", type=int, default=None, help="random seed for --sample")
    tgt.add_argument("--list", default=os.path.join(HERE, "wordles.txt"), metavar="PATH",
                     help="word list (solutions and guess pool; default: wordles.txt)")
    mode = ap.add_argument_group("strategy")
    mode.add_argument("--hard", "-H", action="store_true", help="hard mode")
    mode.add_argument("--both", "-b", action="store_true", help="run normal and hard mode, plus a per-word diff")
    mode.add_argument("--opener", "-o", action="append", metavar="WORD",
                      help="opening word (default: the solver's own; repeat or comma-separate to compare)")
    mode.add_argument("--top-openers", type=int, metavar="N",
                      help="compare the analysis cache's top N openers for the mode")
    out = ap.add_argument_group("output")
    out.add_argument("--max-turns", type=int, default=6, help="guess limit that counts as a win (default 6)")
    out.add_argument("--worst", type=int, default=15, metavar="N", help="list the N hardest solutions (0 = off)")
    out.add_argument("--buckets", type=int, default=10, metavar="N",
                     help="list the N costliest first-guess feedback buckets (0 = off)")
    out.add_argument("--second-guesses", type=int, default=12, metavar="N",
                     help="list the N most-played second guesses (0 = off)")
    out.add_argument("--games", "-g", action="store_true", help="print every game in full (default for ≤ 10 words)")
    out.add_argument("--csv", metavar="PATH", help="write one row per game")
    out.add_argument("--json", metavar="PATH", help="write summaries and every game as JSON")
    out.add_argument("--verify", action="store_true",
                     help="with --all: check the mean against wordle_core's exact expected-turns tree")
    out.add_argument("--no-color", action="store_true", help="plain output")
    args = ap.parse_args(argv)
    if not (args.words or args.all or args.sample):
        ap.error("give solution word(s), --all, or --sample N")
    if args.verify and not args.all:
        ap.error("--verify needs --all (the exact figure is an average over every solution)")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    st = Style(sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ)

    words = wc.build_words(args.list)
    matrix = wc.build_feedback_matrix(words)

    if args.all:
        targets = list(words)
    elif args.sample:
        rng = np.random.default_rng(args.seed)
        targets = [words[i] for i in rng.choice(len(words), size=min(args.sample, len(words)), replace=False)]
    else:
        targets = []
    for w in args.words:
        w = w.upper()
        if w not in words:
            print(f"error: {w} is not in {args.list}; the solver could never guess it", file=sys.stderr)
            return 2
        if w not in targets:
            targets.append(w)
    show_games = args.games or (not args.all and not args.sample and len(targets) <= 10)

    modes = [False, True] if args.both else [args.hard]
    all_runs = []  # (label, mode, opener, games, summary)
    for hard in modes:
        mode_name = "hard" if hard else "normal"
        if args.top_openers:
            openers = cache_top_openers(words, hard, args.top_openers)
            source = f"analysis cache top {args.top_openers}"
        elif args.opener:
            openers = [o.strip().upper() for spec in args.opener for o in spec.split(",") if o.strip()]
            source = "--opener"
        else:
            word, source = default_opener(words, hard)
            openers = [word]
        for o in openers:
            if o not in words:
                print(f"error: opener {o} is not in {args.list}", file=sys.stderr)
                return 2

        comparison = []
        for opener in openers:
            label = f"{mode_name} · {opener}"
            player = SelfPlayer(words, matrix, opener, hard)
            t0 = time.perf_counter()
            games = [player.play(w) for w in targets]
            elapsed = time.perf_counter() - t0
            s = summarize(games, args.max_turns)
            all_runs.append((label, mode_name, opener, games, s))
            comparison.append((opener + (" (H)" if hard else ""), s))

            if show_games:
                print(f"\n{st.B}{st.C}=== {label}  ({source}) ==={st.E}")
                for g in games:
                    print(f"\n{st.B}{g.solution}{st.E}")
                    print_game(g, st, args.max_turns)
            if len(games) > 1 and len(openers) == 1:
                print_report(f"{label}  ({source})", games, s, st, args, elapsed)

            if args.verify:
                legal = np.ones(len(words), dtype=bool) if hard else None
                g0 = words.index(opener)
                exact = 1.0
                worst = 0
                S = np.arange(len(words), dtype=np.intp)
                memo: dict = {}
                pats = matrix[g0][S]
                for p in np.unique(pats):
                    if p == wc.PATTERN_ALL_GREEN:
                        continue
                    bucket = S[pats == p]
                    child = None if legal is None else legal & (matrix[g0] == p)
                    e, w_ = wc.expected_and_worst_turns(bucket, child, matrix, memo, 1)
                    exact += bucket.size / S.size * e
                    worst = max(worst, w_)
                worst += 1
                ok = abs(exact - s["mean"]) < 1e-9 and worst == s["max"]
                tag = f"{st.G}OK{st.E}" if ok else f"{st.R}MISMATCH{st.E}"
                print(f"verify {label}: self-play mean {s['mean']:.12f} max {s['max']}  |  "
                      f"exact tree {exact:.12f} worst {worst}  → {tag}")
                if not ok:
                    return 1

        if len(openers) > 1 and len(targets) > 1:
            print_comparison(comparison, st, args.max_turns)

    if args.both and len(targets) > 1:
        by = {(r[1], r[2]): r for r in all_runs}
        pairs = [(by[("normal", o)], by[("hard", o)]) for (m, o) in by if m == "normal" and ("hard", o) in by]
        for n_run, h_run in pairs:
            if len(pairs) > 1:
                print(f"\n{st.D}opener {n_run[2]}{st.E}")
            print_mode_diff(n_run[3], h_run[3], st, args.worst or 15)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["mode", "opener", "solution", "turns", "won", "guesses", "feedback", "candidates"])
            for _, mode_name, opener, games, _ in all_runs:
                for g in games:
                    wr.writerow([mode_name, opener, g.solution, g.turns, int(g.turns <= args.max_turns),
                                 " ".join(g.guesses), " ".join(letters(p) for p in g.patterns),
                                 " ".join(map(str, g.candidates))])
        print(f"\nwrote {args.csv}")
    if args.json:
        payload = {
            "word_list": os.path.abspath(args.list),
            "word_count": len(words),
            "max_turns": args.max_turns,
            "runs": [
                {
                    "mode": mode_name,
                    "opener": opener,
                    "summary": s,
                    "games": [
                        {"solution": g.solution, "turns": g.turns, "guesses": g.guesses,
                         "feedback": [letters(p) for p in g.patterns], "candidates": g.candidates}
                        for g in games
                    ],
                }
                for _, mode_name, opener, games, s in all_runs
            ],
        }
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
