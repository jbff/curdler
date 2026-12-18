"""Self-play engine: plays the interactive solver's exact policy."""

import numpy as np
import pytest

import wordle_core as wc
import self_play
from self_play import SelfPlayer, summarize
from wordle_solver import WordleSolver


@pytest.fixture(scope="module")
def words():
    return wc.build_words("wordles.txt")


@pytest.fixture(scope="module")
def matrix(words):
    return wc.build_feedback_matrix(words)


def _feedback_letters(p):
    return [("X", "Y", "G")[d] for d in self_play.pattern_digits(p)]


@pytest.mark.parametrize("hard", [False, True])
def test_matches_interactive_solver(words, matrix, hard):
    # Feed the self-player's observed feedback into the interactive solver;
    # its suggestions must be the self-player's guesses, turn for turn.
    player = SelfPlayer(words, matrix, "SLATE", hard)
    solver = WordleSolver("wordles.txt", hard_mode=hard)
    rng = np.random.default_rng(99)
    for i in rng.choice(len(words), size=25, replace=False):
        game = player.play(words[i])
        solver.reset()
        for k in range(game.turns - 1):
            nxt, _ = solver.process_feedback(game.guesses[k], _feedback_letters(game.patterns[k]))
            assert nxt == game.guesses[k + 1]


@pytest.mark.parametrize("hard", [False, True])
def test_mean_over_all_equals_exact_tree(words, matrix, hard):
    player = SelfPlayer(words, matrix, "SLATE", hard)
    games = [player.play(w) for w in words]
    assert all(g.guesses[-1] == g.solution for g in games)
    s = summarize(games, 6)
    S = np.arange(len(words), dtype=np.intp)
    legal = np.ones(len(words), dtype=bool) if hard else None
    # The opener is fixed, so build the root by hand and recurse on buckets.
    g0 = words.index("SLATE")
    pats = matrix[g0]
    exact, worst = 1.0, 0
    memo = {}
    for p in np.unique(pats):
        if p == wc.PATTERN_ALL_GREEN:
            continue
        child = None if legal is None else legal & (pats == p)
        e, w = wc.expected_and_worst_turns(S[pats == p], child, matrix, memo, 1)
        exact += (pats == p).sum() / len(words) * e
        worst = max(worst, w)
    assert s["mean"] == pytest.approx(exact, abs=1e-12)
    assert s["max"] == worst + 1


def test_hard_mode_guesses_are_legal(words, matrix):
    player = SelfPlayer(words, matrix, "SLATE", True)
    idx = {w: i for i, w in enumerate(words)}
    for w in words[::7]:
        game = player.play(w)
        for k in range(1, game.turns):
            g = idx[game.guesses[k]]
            for j in range(k):
                assert matrix[idx[game.guesses[j]], g] == game.patterns[j]


def test_unknown_solution_rejected(words, matrix):
    with pytest.raises(ValueError):
        SelfPlayer(words, matrix, "SLATE", False).play("ZZZZZ")


def test_cli_smoke(capsys):
    assert self_play.main(["--no-color", "crane"]) == 0
    out = capsys.readouterr().out
    assert "CRANE" in out and "solved in" in out
