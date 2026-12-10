"""The four Danbooru ratings shared by the three model vocabularies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from nekotagger.tag_filters import normalize_tag_name

RATING_NAMES = ("general", "sensitive", "questionable", "explicit")
RATING_ALIASES = {
    alias: f"rating:{name}"
    for name in RATING_NAMES
    for alias in (f"rating:{name}", f"rating_{name}", f"rating:{name[0]}")
}


def canonical_rating(tag: str) -> str | None:
    return RATING_ALIASES.get(normalize_tag_name(tag))


@dataclass(frozen=True, slots=True)
class RatingBallot:
    model: str
    scores: tuple[tuple[str, float], ...]  # Original above-threshold labels, highest first.
    vote: str | None
    abstention: str


@dataclass(frozen=True, slots=True)
class RatingResult:
    ballots: tuple[RatingBallot, ...]
    counts: dict[str, int]
    winner: str | None


def tally_ratings(
    scores: dict[str, list[tuple[str, float]]], excluded: frozenset[str],
) -> RatingResult:
    ballots = []
    counts: Counter[str] = Counter()
    for model, candidates in scores.items():
        ranked = tuple(sorted(candidates, key=lambda pair: (-pair[1], pair[0])))
        vote = None
        reason = "しきい値を通過した区分なし"
        if ranked:
            best = {RATING_ALIASES[tag] for tag, score in ranked if score == ranked[0][1]}
            if len(best) > 1:
                reason = "最高点が同点"
            else:
                first = best.pop()
                if first in excluded:
                    reason = "第一候補は除外対象"
                else:
                    vote, reason = first, ""
                    counts[vote] += 1
        ballots.append(RatingBallot(model, ranked, vote, reason))
    winner = next((tag for tag, count in counts.items() if count >= 2), None)
    return RatingResult(tuple(ballots), dict(counts), winner)
