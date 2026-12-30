"""Uncapped native tagger votes, model-aware review routing, and final decisions."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from PIL import Image

from nekotagger.consensus_questions import (
    ATTRIBUTES,
    BASE_COMPETING,
    DETAIL_FIELDS,
    EXTRA_FIELDS,
    QUESTIONS,
)
from nekotagger.errors import ModelError
from nekotagger.ratings import RATING_ALIASES, RatingResult, tally_ratings
from nekotagger.review_log import ReviewAttempt
from nekotagger.tag_filters import normalize_tag_name
from nekotagger.taggers.registry import create_tagger
from nekotagger.vision_review import ReviewError, ReviewLoopError, VisionReviewer, reviewable_tags
from nekotagger.vision_review import review_jpeg as review_jpeg


class TaggingMode(StrEnum):
    SINGLE = "single"
    MAJORITY = "majority"
    CONSENSUS = "consensus"


MODELS = ("oppai-oracle", "camie-v2", "pixai-v1")


@dataclass(frozen=True, slots=True)
class Vote:
    model: str
    score: float
    threshold: float
    reviewable: bool

    @property
    def margin(self) -> float:
        return (self.score - self.threshold) / (1 - self.threshold) if self.threshold < 1 else 0


@dataclass(frozen=True, slots=True)
class ReviewPlan:
    votes: dict[str, list[Vote]]
    # Map only the tags actually routed to their reason for inspection.
    routed: dict[str, str]
    rating: RatingResult

    @property
    def fields(self) -> list[str]:
        return sorted({ATTRIBUTES[tag][0] for tag in self.routed})


def _rivals(field: str, tag: str, other: str) -> bool:
    if field in BASE_COMPETING or field in {"texture", "print"}:
        return True
    if field == "garments":
        pair = {tag, other}
        return pair <= {"cardigan", "sweater", "jacket", "hoodie", "coat"} or (
            "dress" in pair and bool(pair & {"shirt", "blouse", "skirt"})
        )
    return False


def make_plan(
    raw_votes: dict[str, list[Vote]], *, vision: bool,
    excluded_ratings: frozenset[str] = frozenset(),
) -> ReviewPlan:
    scores: dict[str, list[tuple[str, float]]] = {name: [] for name in MODELS}
    votes = {}
    for tag, support in raw_votes.items():
        if tag in RATING_ALIASES:
            for vote in support:
                scores[vote.model].append((tag, vote.score))
        else:
            votes[tag] = support
    rating = tally_ratings(scores, excluded_ratings)
    if not vision:
        return ReviewPlan(votes, {}, rating)
    by_field: dict[str, set[str]] = {}
    for tag in votes.keys() & ATTRIBUTES.keys():
        by_field.setdefault(ATTRIBUTES[tag][0], set()).add(tag)
    singles = []
    groups: dict[str, dict[str, str]] = {}
    priority: dict[str, int] = {}
    base_fields: set[str] = set()
    for tag, support in votes.items():
        if tag not in ATTRIBUTES or not all(v.reviewable for v in support):
            continue
        field = ATTRIBUTES[tag][0]
        strength = max(v.margin for v in support)
        if len(support) == 1 and strength >= 0.25:
            singles.append(
                (support[0].model != MODELS[0], field not in DETAIL_FIELDS, -strength, tag)
            )
        if len(support) != 2:
            continue
        others = by_field[field] - {tag}
        # The D experiment held its two-vote field budget equal to basic conflict review.
        if field not in EXTRA_FIELDS and ((field in BASE_COMPETING and others) or strength < 0.15):
            base_fields.add(field)
        rivals = [t for t in others if _rivals(field, tag, t)]
        if rivals and {v.model for v in support} == set(MODELS[:2]):
            tier = 0 if any(len(votes[t]) >= 2 for t in rivals) else 1
            reason = "OppaiOracle + Camieの競合"
        elif rivals:
            reason, tier = "属性の競合", 2
        elif strength < 0.15:
            reason, tier = "2票ともしきい値付近", 3
        else:
            continue
        groups.setdefault(field, {})[tag] = reason
        priority[field] = min(priority.get(field, tier), tier)
    routed = {}
    for field in sorted(groups, key=lambda k: (priority[k], k))[: len(base_fields)]:
        routed.update(groups[field])
    for *_, tag in sorted(singles)[:3]:
        routed[tag] = "単独票の再確認"
    return ReviewPlan(votes, routed, rating)


class ConsensusEngine:
    def __init__(self, device: str, *, vision: bool, metadata: Path | None = None) -> None:
        self.vision = vision
        self.models = [create_tagger(name, variant=None, device=device) for name in MODELS]
        self.eligible: dict[str, frozenset[str]] = {}
        for model in self.models:
            model.load()
            if vision:
                self.eligible[model.name] = reviewable_tags(model, metadata)

    def prepare(
        self,
        images: Sequence[Image.Image],
        excluded: frozenset[str] = frozenset(),
    ) -> list[ReviewPlan]:
        excluded_ratings = frozenset(RATING_ALIASES[t] for t in excluded if t in RATING_ALIASES)
        # Keep excluded rating scores until each model's first choice is known.
        excluded_tags = excluded.difference(RATING_ALIASES)
        rows: list[dict[str, list[Vote]]] = [{} for _ in images]
        for model in self.models:
            eligible = self.eligible.get(model.name, frozenset())
            batch = model.predict_batch(images, threshold=None, max_tags=None)
            if len(batch) != len(images):
                raise ModelError(f"{model.name} returned an unexpected batch size")
            for predictions, row in zip(batch, rows, strict=True):
                seen: set[str] = set()
                for p in predictions:
                    tag = normalize_tag_name(p.name)
                    if tag in excluded_tags or tag in seen:
                        continue
                    seen.add(tag)
                    threshold = p.threshold if p.threshold is not None else model.default_threshold
                    if threshold is None:
                        raise ModelError(f"{model.name} did not provide a cutoff for {tag}")
                    row.setdefault(tag, []).append(
                        Vote(model.name, p.confidence, threshold, tag in eligible)
                    )
        return [
            make_plan(row, vision=self.vision, excluded_ratings=excluded_ratings) for row in rows
        ]


@dataclass(frozen=True, slots=True)
class Observation:
    seen: tuple[str, ...]
    evidence: str


def observe(
    reviewer: VisionReviewer,
    jpeg: bytes,
    fields: list[str],
) -> dict[str, Observation]:
    props: dict[str, object] = {}
    questions, choices = [], {}
    for field in fields:
        question = QUESTIONS[field]
        words = [*question.values, "none", "unclear"]
        choices[field] = words
        questions.append(f"{field}: {question.prompt}")
        props[field] = {
            "type": "object",
            "properties": {
                "seen": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "enum": words},
                },
                "evidence": {"type": "string"},
            },
            "required": ["seen", "evidence"],
            "additionalProperties": False,
        }
    instructions = (
        "Inspect this illustration. For each field report all clearly visible applicable choices. "
        "Use none for clear absence and unclear for an ambiguous, hidden or "
        "uncategorizable detail. "
        "Double check the subject, distinguishing nearby objects. Provide one brief Japanese "
        "sentence of visible evidence for each field. "
    )
    questionnaire = (
        "Return JSON only.\n" + "\n".join(questions)
        + "\nField choices: "
        + json.dumps(choices)
    )
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    schema: dict[str, object] = {
        "type": "object",
        "properties": props,
        "required": fields,
        "additionalProperties": False,
    }
    options: dict[str, object] = {"seed": 42, "max_tokens": 2000}
    try:
        data = reviewer.request_object(
            url, instructions + questionnaire, "observation", schema, options=options,
        )
    except ReviewLoopError as error:
        # Reuse the JPEG and votes. Never use the truncated answer or retry twice.
        retry = ReviewAttempt("observation", reviewer.model, id=error.attempt.id, attempt=2)
        data = reviewer.request_object(
            url, instructions + "List each choice at most once. " + questionnaire,
            "observation", schema, options=options, attempt=retry,
        )
        retry.stage = "validation"
        try:
            result = _parse_observations(data, choices)
        except ReviewError as invalid:
            retry.log("failed", invalid)
            raise ReviewError(f"{invalid} ({retry.summary()})") from invalid
        retry.log("recovered")
        return result
    return _parse_observations(data, choices)


def _parse_observations(
    data: dict[str, object], choices: dict[str, list[str]],
) -> dict[str, Observation]:
    if data.keys() != choices.keys():
        raise ReviewError("LLMの回答と照会した属性が一致しません")
    result = {}
    for key, record in data.items():
        if not isinstance(record, dict) or set(record) != {"seen", "evidence"}:
            raise ReviewError(f"{key}: 観察結果または根拠がありません")
        seen, evidence = record["seen"], record["evidence"]
        if (
            not isinstance(seen, list)
            or not seen
            or not all(isinstance(v, str) and v in choices[key] for v in seen)
            or not isinstance(evidence, str)
            or not evidence.strip()
        ):
            raise ReviewError(f"{key}: 観察結果を解釈できません")
        result[key] = Observation(tuple(seen), evidence)
    return result


@dataclass(frozen=True, slots=True)
class Decision:
    tag: str
    votes: tuple[Vote, ...]
    accepted: bool
    reason: str
    observation: Observation | None

    def explanation(self) -> str:
        support = "・".join(v.model for v in self.votes)
        status = "採用" if self.accepted else "保留"
        text = f"予測: {status} · {len(self.votes)}票 ({support}) · {self.reason}"
        if self.observation:
            return f"{text}\nLLM: {', '.join(self.observation.seen)} · {self.observation.evidence}"
        return text + " · LLM未照会"


@dataclass(frozen=True, slots=True)
class ConsensusResult:
    decisions: dict[str, Decision]
    rating: RatingResult

    def names(self, keep_underscores: bool) -> tuple[str, ...]:
        tags = tuple(
            tag if keep_underscores else tag.replace("_", " ")
            for tag, d in self.decisions.items()
            if d.accepted
        )
        return (*tags, self.rating.winner) if self.rating.winner else tags


def resolve(
    plan: ReviewPlan,
    observations: dict[str, Observation],
    maximum: int | None,
) -> ConsensusResult:
    if set(observations) != set(plan.fields):
        raise ReviewError("LLM確認未完了")
    decisions = {}
    # Reserve one slot inside the final cap for the winning rating.
    accepted_count = int(plan.rating.winner is not None)
    # Rank by agreement first; normalized margins only break ties within a vote count.
    order = sorted(
        plan.votes,
        key=lambda t: (
            -len(plan.votes[t]),
            -max(v.margin for v in plan.votes[t]),
            t,
        ),
    )
    for tag in order:
        support = plan.votes[tag]
        accepted = len(support) >= 2
        reason = "複数モデルが支持" if accepted else "単独票"
        obs = None
        if tag in plan.routed:
            field, value = ATTRIBUTES[tag]
            obs = observations[field]
            accepted = value in obs.seen and not {"none", "unclear"}.intersection(obs.seen)
            reason = plan.routed[tag] + (" · 観察と一致" if accepted else " · 裏付けなし")
        if accepted:
            accepted_count += 1
            if maximum and accepted_count > maximum:
                accepted, reason = False, reason + " · 最大タグ数により保留"
        decisions[tag] = Decision(tag, tuple(support), accepted, reason, obs)
    return ConsensusResult(decisions, plan.rating)


def finish(
    plan: ReviewPlan,
    image: Image.Image | bytes,
    reviewer: VisionReviewer | None,
    maximum: int | None,
) -> ConsensusResult:
    observations = {}
    if reviewer is not None and plan.routed:
        jpeg = image if isinstance(image, bytes) else review_jpeg(image)
        observations = observe(reviewer, jpeg, plan.fields)
    return resolve(plan, observations, maximum)
