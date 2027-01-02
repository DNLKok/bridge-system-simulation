from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cache, cached_property
from itertools import combinations, permutations
from pathlib import Path
from typing import Callable, Iterator, Mapping, Protocol, Sequence, TypeVar

from .deals import Vulnerability
from .model import (
    AuctionEntry,
    Bid,
    Call,
    DoubleCall,
    Denomination,
    HandProfile,
    PassCall,
    RedoubleCall,
    Seat,
    _same_partnership,
)


class OutOfBookDecision(str, Enum):
    OUT_OF_BOOK = "OUT_OF_BOOK"


class DefaultPassReason(str, Enum):
    NO_RULE_SELECTED = "no_rule_selected"
    UNRESOLVED_FORCING = "unresolved_forcing"


class AuctionStrength(str, Enum):
    SLAM_INTEREST = "slam_interest"
    GAME_FORCING = "game_forcing"
    GAME_MIGHT_STILL_BE_POSSIBLE = "game_might_still_be_possible"
    GAME_NO_LONGER_POSSIBLE = "game_no_longer_possible"


class AuctionPatternToken(str, Enum):
    ANY_BID = "ANY_BID"


AuctionPatternCall = Call | AuctionPatternToken


class PublicFitState(str, Enum):
    FIT_ESTABLISHED = "fit_established"
    FIT_UNKNOWN = "fit_unknown"
    FIT_REJECTED = "fit_rejected"


class PrivateFitState(str, Enum):
    FIT = "fit"
    NOT_YET_KNOWN = "not_yet_known"
    NO_FIT = "no_fit"


@dataclass(frozen=True)
class SuitLengthRange:
    minimum: int = 0
    maximum: int = 13


@dataclass(frozen=True)
class SuitFitAssessment:
    public: PublicFitState = PublicFitState.FIT_UNKNOWN
    private: PrivateFitState = PrivateFitState.NOT_YET_KNOWN
    partner_length: SuitLengthRange = SuitLengthRange()


def _default_suit_fit_states() -> dict[Denomination, SuitFitAssessment]:
    return {suit: SuitFitAssessment() for suit in _SUIT_ORDER}


def _default_suit_lengths() -> dict[Denomination, SuitLengthRange]:
    return {suit: SuitLengthRange() for suit in _SUIT_ORDER}


@dataclass(frozen=True)
class DecisionContext:
    hand: HandProfile
    auction: tuple[AuctionEntry, ...]
    legal_calls: frozenset[Call]
    seat: Seat
    dealer: Seat
    vulnerability: Vulnerability
    simulation_evaluator: Callable[[Sequence[Call]], Call] | None = None
    auction_strength: AuctionStrength = (
        AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
    )
    fit_states: Mapping[Denomination, SuitFitAssessment] = field(
        default_factory=_default_suit_fit_states
    )
    game_reached: bool = False
    invitation: bool = False
    own_suit_lengths: Mapping[Denomination, SuitLengthRange] = field(
        default_factory=_default_suit_lengths
    )
    opposite_hcp_simulation_evaluator: (
        Callable[[Sequence[Call], tuple[int, int]], Call] | None
    ) = None
    partner_declarer_simulation_evaluator: Callable[[Sequence[Call]], Call] | None = None
    hypothetical_contract_evaluator: Callable[[Sequence[Call]], Call] | None = None
    partner_hcp_range: tuple[int, int] | None = None
    pass_blast_invite_evaluator: (
        Callable[[Sequence[Call], Denomination | None, tuple[int, int] | None], tuple[Call, Call]]
        | None
    ) = None
    pass_blast_notrump_evaluator: (
        Callable[[Sequence[Denomination], tuple[int, int] | None], tuple[bool, bool]]
        | None
    ) = None
    own_hcp_range: tuple[int, int] | None = None
    pass_blast_invitation: bool = False
    pass_blast_response_evaluator: Callable[[Sequence[Call]], Call] | None = None
    xynt_major_evaluator: (
        Callable[[Sequence[Call], Sequence[Call], tuple[int, int] | None], tuple[bool, bool]]
        | None
    ) = None
    one_round_forcing: bool = False
    on_unresolved_forcing_pass: Callable[[], None] | None = None
    responder_unpassed_override: bool | None = None
    public_tags: Mapping[Seat, frozenset[str]] = field(default_factory=dict)
    systemic_preempt_call: Bid | None = None
    systemic_preempt_call_conditions: tuple[tuple[Bid, str], ...] = ()
    preempt_response_evaluator: (
        Callable[
            [Sequence[Call], Sequence[Call], Sequence[Call], tuple[int, int] | None],
            tuple[bool, bool, Call, Call],
        ] | None
    ) = None
    preempt_maximum_evaluator: Callable[[], bool] | None = None
    expected_fit_evaluator: Callable[[Sequence[Call]], Call] | None = None
    announced_suit_lengths: Mapping[Denomination, SuitLengthRange] | None = None
    on_default_pass: Callable[[DefaultPassReason], None] | None = None

    def has_tag(self, seat: Seat, tag: str) -> bool:
        return tag in self.public_tags.get(seat, frozenset())

    def __post_init__(self) -> None:
        _validate_context_hcp_ranges(self.partner_hcp_range, self.own_hcp_range)


def _validate_context_hcp_ranges(
    partner_hcp_range: tuple[int, int] | None,
    own_hcp_range: tuple[int, int] | None,
) -> None:
    for name, bounds in (
        ("partner_hcp_range", partner_hcp_range),
        ("own_hcp_range", own_hcp_range),
    ):
        if bounds is not None and (
            not isinstance(bounds, tuple)
            or len(bounds) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in bounds)
            or not 0 <= bounds[0] <= bounds[1] <= 37
        ):
            raise ValueError(f"{name} must be an inclusive HCP pair from 0 to 37.")


@dataclass(frozen=True)
class PublicAuctionObservation:
    """Public auction information immediately before an observed call."""

    auction: tuple[AuctionEntry, ...]
    legal_calls: frozenset[Call]
    seat: Seat
    dealer: Seat
    vulnerability: Vulnerability


@dataclass(frozen=True)
class _PublicInferenceContext(PublicAuctionObservation):
    auction_strength: AuctionStrength = AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
    fit_states: Mapping[Denomination, SuitFitAssessment] = field(
        default_factory=_default_suit_fit_states
    )
    game_reached: bool = False
    invitation: bool = False
    own_suit_lengths: Mapping[Denomination, SuitLengthRange] = field(
        default_factory=_default_suit_lengths
    )
    partner_hcp_range: tuple[int, int] | None = None
    own_hcp_range: tuple[int, int] | None = None
    pass_blast_invitation: bool = False
    one_round_forcing: bool = False
    responder_unpassed_override: bool | None = None
    public_tags: Mapping[Seat, frozenset[str]] = field(default_factory=dict)
    systemic_preempt_call_conditions: tuple[tuple[Bid, str], ...] = ()
    announced_suit_lengths: Mapping[Denomination, SuitLengthRange] | None = None

    @classmethod
    def from_observation(cls, observation: PublicAuctionObservation) -> _PublicInferenceContext:
        return cls(
            observation.auction, observation.legal_calls, observation.seat,
            observation.dealer, observation.vulnerability,
        )

    def __post_init__(self) -> None:
        _validate_context_hcp_ranges(self.partner_hcp_range, self.own_hcp_range)

    def has_tag(self, seat: Seat, tag: str) -> bool:
        return tag in self.public_tags.get(seat, frozenset())


_PublicRuleContext = DecisionContext | _PublicInferenceContext
_AuctionContext = TypeVar("_AuctionContext", bound=_PublicRuleContext)


@dataclass(frozen=True)
class ModuleDecision:
    call: Call
    module_id: str
    rule_id: str
    explanation: str | None = None


@dataclass(frozen=True)
class DealerCallCondition:
    expressions: tuple[str, ...] = ()
    selects_call: bool = False
    impossible: bool = False
    # A rule may apply to more hands than those eligible for this observed call.
    _rule_expressions: tuple[str, ...] | None = field(default=None, repr=False, compare=False)


def _dealer_candidate_alternatives(alternatives: list[tuple[str, ...]]) -> tuple[str, ...] | None:
    distinct = tuple(dict.fromkeys(alternatives))
    if not distinct:
        return None
    if () in distinct:
        return ()
    if len(distinct) == 1:
        return distinct[0]
    return ("(" + " || ".join(
        predicates[0] if len(predicates) == 1 else "(" + " && ".join(predicates) + ")"
        for predicates in distinct
    ) + ")",)


@dataclass(frozen=True)
class PublicAuctionSignal:
    after_opening_calls: tuple[Call, ...]
    call: Call | None
    call_above: Bid | None
    establishes_fit: Denomination | None
    rejects_fit: Denomination | None
    sets_auction_strength: AuctionStrength | None
    establishes_invitation: bool
    opening_call: Bid | None = None
    unpassed_responder: bool | None = None
    min_hcp: int | None = None
    max_hcp: int | None = None
    suit_lengths: tuple[
        tuple[Denomination, int | None, int | None], ...
    ] = ()
    dealer_constraint_only: bool = False
    establishes_one_round_force: bool = False
    uncontested_continuation: bool = False
    continuation_responder_passed: bool = False
    add_tags: frozenset[str] = frozenset()
    remove_tags: frozenset[str] = frozenset()
    on_opening: bool = False
    after_opening_call_count: int | None = None
    preempt_response_stage: str | None = None
    after_opening_calls_any: tuple[tuple[AuctionPatternCall, ...], ...] | None = None
    also_after_jump_overcall: bool = False
    stolen_bid: bool = False
    length_on_non_bid: bool = False
    balanced: bool = False
    stopper_suits: tuple[Denomination, ...] = ()
    denies_balanced_stopped: bool = False
    denies_all_stoppers: bool = False
    dealer_excludes: tuple[RuleCondition, ...] = ()


@dataclass(frozen=True)
class RuleCondition:
    min_hcp: int | None = None
    max_hcp: int | None = None
    hcp_ranges: tuple[tuple[int | None, int | None], ...] = ()
    disabled_strengths: bool = False
    min_rule_of_20: int | None = None
    shapes: frozenset[tuple[int, int, int, int]] | None = None
    excluded_shapes: frozenset[tuple[int, int, int, int]] = frozenset()
    passout_seat: bool | None = None
    no_contract_bid: bool | None = None
    opponent_opening_calls: frozenset[Bid] | None = None
    opponent_opening_position: str = "direct"
    balancing_one_level_min_hcp: int | None = None
    suit: Denomination | None = None
    min_suit_length: int | None = None
    max_suit_length: int | None = None
    min_suit_hcp: int | None = None
    max_suit_hcp: int | None = None
    has_ace_or_king: bool | None = None
    min_top_three_honors: int | None = None
    max_outside_major_length: int | None = None
    longest_qualifying_suit_min_length: int | None = None
    suit_tie_order: tuple[Denomination, ...] | None = None
    longest_preempt_suit: bool = False
    suit_lengths: tuple[
        tuple[Denomination, int | None, int | None], ...
    ] = ()
    suit_length_comparisons: tuple[
        tuple[Denomination, str, Denomination, int | None, int], ...
    ] = ()
    suit_quality_tiebreak: tuple[
        Denomination,
        Denomination,
        bool,
    ] | None = None
    suit_opening_min_lengths: tuple[tuple[Denomination, int], ...] = ()
    stopper_suit: Denomination | None = None
    has_stopper: bool | None = None
    stopper_strength: str = "full"
    additional_stopper_suits: tuple[Denomination, ...] = ()
    nonjump_new_suit_overcall: bool = False
    suit_overcall_tiers: tuple[tuple[int, int, int, int | None], ...] = ()
    after_opening_calls: tuple[Call, ...] | None = None
    after_opening_calls_any: tuple[tuple[AuctionPatternCall, ...], ...] | None = None
    opening_call: Bid | None = None
    unpassed_responder: bool | None = None
    auction_strength: AuctionStrength | None = None
    invitation: bool | None = None
    pass_blast_invitation: bool | None = None
    required_tags: tuple[tuple[str, frozenset[str]], ...] = ()
    after_opening_call_count: int | None = None
    two_level_preempt_response: bool = False
    also_after_jump_overcall: bool = False

    def minimum_hcp_in_context(self, context: _PublicRuleContext) -> int | None:
        if self.balancing_one_level_min_hcp is not None:
            opening = _balancing_opponent_opening(context)
            if (
                opening is not None and opening.level == 1
                and opening.denomination is not Denomination.NOTRUMP
            ):
                return max(self.min_hcp or 0, self.balancing_one_level_min_hcp)
        return self.min_hcp

    def matches(self, context: DecisionContext) -> bool:
        if not self.matches_public_context(context):
            return False
        minimum_hcp = self.minimum_hcp_in_context(context)
        if minimum_hcp is not None and context.hand.hcp < minimum_hcp:
            return False
        if self.max_hcp is not None and context.hand.hcp > self.max_hcp:
            return False
        if self.hcp_ranges and not any(
            (minimum is None or context.hand.hcp >= minimum)
            and (maximum is None or context.hand.hcp <= maximum)
            for minimum, maximum in self.hcp_ranges
        ):
            return False
        if self.min_rule_of_20 is not None:
            top_two_suits = sorted(context.hand.shape, reverse=True)[:2]
            if (
                context.hand.hcp < 12
                and context.hand.hcp + sum(top_two_suits) < self.min_rule_of_20
            ):
                return False
        if self.shapes is not None and context.hand.canonical_shape not in self.shapes:
            return False
        if context.hand.canonical_shape in self.excluded_shapes:
            return False
        for suit, minimum, maximum in self.suit_lengths:
            length = context.hand.shape[_SUIT_ORDER.index(suit)]
            if minimum is not None and length < minimum:
                return False
            if maximum is not None and length > maximum:
                return False
        for suit, comparison, other_suit, other_minimum, offset in (
            self.suit_length_comparisons
        ):
            length = context.hand.shape[_SUIT_ORDER.index(suit)]
            other_length = context.hand.shape[_SUIT_ORDER.index(other_suit)]
            if other_minimum is not None and other_length < other_minimum:
                continue
            other_length += offset
            matches_comparison = {
                ">": length > other_length,
                ">=": length >= other_length,
                "==": length == other_length,
            }[comparison]
            if not matches_comparison:
                return False
        if self.suit_quality_tiebreak is not None:
            preferred_suit, other_suit, strict = self.suit_quality_tiebreak
            preferred_index = _SUIT_ORDER.index(preferred_suit)
            other_index = _SUIT_ORDER.index(other_suit)
            preferred_length = context.hand.shape[preferred_index]
            other_length = context.hand.shape[other_index]
            if preferred_length < other_length:
                return False
            if preferred_length == other_length:
                suit_hcp = context.hand.suit_hcp
                if suit_hcp is None:
                    raise ValueError(
                        "This bidding rule requires per-suit HCP, which is "
                        "unavailable in this hand profile."
                    )
                preferred_quality = suit_hcp[preferred_index]
                other_quality = suit_hcp[other_index]
                quality_sufficient = (
                    preferred_quality > other_quality
                    if strict
                    else preferred_quality >= other_quality
                )
                if not quality_sufficient:
                    return False
        if self.stopper_suit is not None and self.has_stopper is not None:
            if context.hand.suit_honors is None:
                raise ValueError(
                    "This bidding rule requires suit honors, which are unavailable "
                    "in this hand profile."
                )
            suit_index = _SUIT_ORDER.index(self.stopper_suit)
            intermediates = ""
            if self.stopper_strength == "half":
                if context.hand.suit_intermediates is None:
                    raise ValueError(
                        "A half-stopper rule requires suit intermediates, "
                        "which are unavailable in this hand profile."
                    )
                intermediates = context.hand.suit_intermediates[suit_index]
            if (
                _has_stopper(
                    context.hand.suit_honors[suit_index],
                    context.hand.shape[suit_index],
                    half=self.stopper_strength == "half",
                    intermediates=intermediates,
                )
                is not self.has_stopper
            ):
                return False
        if self.additional_stopper_suits:
            if context.hand.suit_honors is None:
                raise ValueError("This bidding rule requires suit honors.")
            if any(
                not _has_stopper(
                    context.hand.suit_honors[_SUIT_ORDER.index(suit)],
                    context.hand.shape[_SUIT_ORDER.index(suit)],
                )
                for suit in self.additional_stopper_suits
            ):
                return False
        if self.suit is not None:
            suit_index = _SUIT_ORDER.index(self.suit)
            suit_length = context.hand.shape[suit_index]
            suit_hcp = context.hand.suit_hcp
            if self.min_suit_length is not None and suit_length < self.min_suit_length:
                return False
            if self.max_suit_length is not None and suit_length > self.max_suit_length:
                return False
            if self.min_suit_hcp is not None:
                if suit_hcp is None:
                    raise ValueError(
                        "This bidding rule requires per-suit HCP, which is "
                        "unavailable in this hand profile."
                    )
                if suit_hcp[suit_index] < self.min_suit_hcp:
                    return False
            if self.max_suit_hcp is not None:
                if suit_hcp is None:
                    raise ValueError(
                        "This bidding rule requires per-suit HCP, which is "
                        "unavailable in this hand profile."
                    )
                if suit_hcp[suit_index] > self.max_suit_hcp:
                    return False
            if self.has_ace_or_king is not None:
                if context.hand.suit_honors is None:
                    raise ValueError(
                        "This bidding rule requires suit honors, which are "
                        "unavailable in this hand profile."
                    )
                honors = context.hand.suit_honors[suit_index]
                if ("A" in honors or "K" in honors) is not self.has_ace_or_king:
                    return False
            if self.min_top_three_honors is not None:
                if context.hand.suit_honors is None:
                    raise ValueError("This bidding rule requires suit honors.")
                if sum(rank in context.hand.suit_honors[suit_index] for rank in "AKQ") < self.min_top_three_honors:
                    return False
            if self.max_outside_major_length is not None:
                if any(
                    context.hand.shape[index] > self.max_outside_major_length
                    for index, major in ((0, Denomination.SPADES), (1, Denomination.HEARTS))
                    if major is not self.suit
                ):
                    return False
            if self.longest_qualifying_suit_min_length is not None:
                if suit_hcp is None:
                    raise ValueError(
                        "This bidding rule requires per-suit HCP, which is "
                        "unavailable in this hand profile."
                    )
                if self.suit_tie_order is None:
                    raise RuntimeError(
                        "A longest-suit condition must define its tie order."
                    )
                candidate_length = suit_length
                candidate_priority = self.suit_tie_order.index(self.suit)
                for index, other_suit in enumerate(_SUIT_ORDER):
                    if other_suit is self.suit:
                        continue
                    other_length = context.hand.shape[index]
                    precedes_candidate = (
                        self.suit_tie_order.index(other_suit) < candidate_priority
                    )
                    if (
                        other_length >= self.longest_qualifying_suit_min_length
                        and suit_hcp[index] >= (self.min_suit_hcp or 0)
                        and other_length >= candidate_length
                        and (other_length > candidate_length or precedes_candidate)
                        and _outside_majors_qualify(
                            context.hand.shape,
                            other_suit,
                            self.max_outside_major_length,
                        )
                    ):
                        return False
        if self.longest_preempt_suit:
            if self.suit is None or self.suit_tie_order is None:
                raise RuntimeError(
                    "A longest-preempt-suit condition must define its suit and tie order."
                )
            if _longest_preempt_suit(
                context.hand,
                self.suit_tie_order,
            ) is not self.suit:
                return False
        return True

    def matches_public_context(self, context: _PublicRuleContext) -> bool:
        if self.also_after_jump_overcall:
            context = _preempt_continuation_context(context)
        if self.two_level_preempt_response and _two_level_preempt_stage(context) is None:
            return False
        if self.disabled_strengths:
            return False
        if (
            self.unpassed_responder is not None
            and _is_unpassed_responder(context) is not self.unpassed_responder
        ):
            return False
        if (
            self.auction_strength is not None
            and context.auction_strength is not self.auction_strength
        ):
            return False
        if self.invitation is not None and context.invitation is not self.invitation:
            return False
        if (
            self.pass_blast_invitation is not None
            and context.pass_blast_invitation is not self.pass_blast_invitation
        ):
            return False
        if not _matches_required_tags(context, self.required_tags):
            return False
        if (
            self.after_opening_calls is not None
            or self.after_opening_calls_any is not None
            or self.after_opening_call_count is not None
        ):
            opening_index = next(
                (
                    index
                    for index, entry in enumerate(context.auction)
                    if entry.call is not PassCall.PASS
                ),
                None,
            )
            if opening_index is None:
                return False
            calls = tuple(
                entry.call for entry in context.auction[opening_index + 1 :]
            )
            if self.after_opening_call_count is not None and len(calls) != self.after_opening_call_count:
                return False
            if (
                self.after_opening_calls is not None
                and calls != self.after_opening_calls
            ):
                return False
            if (
                self.after_opening_calls_any is not None
                and not any(
                    _auction_call_pattern_matches(pattern, calls)
                    for pattern in self.after_opening_calls_any
                )
            ):
                return False
        if self.opening_call is not None:
            opening_index = next(
                (
                    index
                    for index, entry in enumerate(context.auction)
                    if entry.call is not PassCall.PASS
                ),
                None,
            )
            if (
                opening_index is None
                or context.auction[opening_index].call != self.opening_call
            ):
                return False
        if self.passout_seat is not None and (
            _is_passout_seat(context.auction) is not self.passout_seat
        ):
            return False
        if self.no_contract_bid is not None:
            has_contract_bid = any(isinstance(entry.call, Bid) for entry in context.auction)
            if has_contract_bid is self.no_contract_bid:
                return False
        if not _matches_opponent_opening(
            context, self.opponent_opening_calls, self.opponent_opening_position,
        ):
            return False
        return True

    def dealer_expression(self, seat: Seat) -> str | None:
        seat_name = _SEAT_NAMES[seat]
        expressions: list[str] = []
        if self.min_hcp is not None:
            expressions.append(f"(hcp({seat_name}) >= {self.min_hcp})")
        if self.max_hcp is not None:
            expressions.append(f"(hcp({seat_name}) <= {self.max_hcp})")
        if self.hcp_ranges:
            range_expressions: list[str] = []
            for minimum, maximum in self.hcp_ranges:
                bounds = []
                if minimum is not None:
                    bounds.append(f"(hcp({seat_name}) >= {minimum})")
                if maximum is not None:
                    bounds.append(f"(hcp({seat_name}) <= {maximum})")
                range_expressions.append("(" + " && ".join(bounds) + ")")
            expressions.append("(" + " || ".join(range_expressions) + ")")
        if self.min_rule_of_20 is not None:
            expressions.append(
                f"((hcp({seat_name}) >= 12) || "
                + " || ".join(
                    f"((hcp({seat_name}) + {_SUIT_NAMES[first]}({seat_name}) + "
                    f"{_SUIT_NAMES[second]}({seat_name})) >= "
                    f"{self.min_rule_of_20})"
                    for first, second in combinations(_SUIT_ORDER, 2)
                )
                + ")"
            )
        if self.shapes is not None:
            shape_options = " + ".join(
                f"any {''.join(str(length) for length in shape)}"
                for shape in sorted(self.shapes)
            )
            expressions.append(f"shape({seat_name}, {shape_options})")
        if self.excluded_shapes:
            shape_options = " + ".join(
                f"any {''.join(str(length) for length in shape)}"
                for shape in sorted(self.excluded_shapes)
            )
            expressions.append(f"!(shape({seat_name}, {shape_options}))")
        for suit, minimum, maximum in self.suit_lengths:
            suit_name = _SUIT_NAMES[suit]
            if minimum is not None:
                expressions.append(f"({suit_name}({seat_name}) >= {minimum})")
            if maximum is not None:
                expressions.append(f"({suit_name}({seat_name}) <= {maximum})")
        for suit, comparison, other_suit, other_minimum, offset in (
            self.suit_length_comparisons
        ):
            suit_name = _SUIT_NAMES[suit]
            other_suit_name = _SUIT_NAMES[other_suit]
            other_length = f"{other_suit_name}({seat_name})"
            if offset:
                other_length = f"({other_length} {'+' if offset > 0 else '-'} {abs(offset)})"
            comparison_expression = (
                f"({suit_name}({seat_name}) {comparison} {other_length})"
            )
            if other_minimum is not None:
                comparison_expression = (
                    f"(({other_suit_name}({seat_name}) < {other_minimum}) "
                    f"|| {comparison_expression})"
                )
            expressions.append(comparison_expression)
        if self.suit_quality_tiebreak is not None:
            preferred_suit, other_suit, strict = self.suit_quality_tiebreak
            preferred_name = _SUIT_NAMES[preferred_suit]
            other_name = _SUIT_NAMES[other_suit]
            quality_comparison = ">" if strict else ">="
            expressions.append(
                f"(({preferred_name}({seat_name}) > {other_name}({seat_name}))"
                f" || (({preferred_name}({seat_name}) >= "
                f"{other_name}({seat_name})) && "
                f"(hcp({seat_name}, {preferred_name}) "
                f"{quality_comparison} hcp({seat_name}, {other_name}))))"
            )
        if self.stopper_suit is not None and self.has_stopper is not None:
            stopper = _dealer_stopper_expression(
                seat_name,
                self.stopper_suit,
                half=self.stopper_strength == "half",
            )
            expressions.append(
                stopper if self.has_stopper else f"!({stopper})"
            )
        expressions.extend(
            _dealer_stopper_expression(seat_name, suit, half=False)
            for suit in self.additional_stopper_suits
        )
        if self.suit is not None:
            suit_name = _SUIT_NAMES[self.suit]
            if self.min_suit_length is not None:
                expressions.append(
                    f"({suit_name}({seat_name}) >= {self.min_suit_length})"
                )
            if self.max_suit_length is not None:
                expressions.append(
                    f"({suit_name}({seat_name}) <= {self.max_suit_length})"
                )
            if self.min_suit_hcp is not None:
                expressions.append(
                    f"(hcp({seat_name}, {suit_name}) >= {self.min_suit_hcp})"
                )
            if self.max_suit_hcp is not None:
                expressions.append(
                    f"(hcp({seat_name}, {suit_name}) <= {self.max_suit_hcp})"
                )
            if self.has_ace_or_king is not None:
                suit_code = _SUIT_CARD_CODES[self.suit]
                honor = (
                    f"(hascard({seat_name}, A{suit_code}) || "
                    f"hascard({seat_name}, K{suit_code}))"
                )
                expressions.append(honor if self.has_ace_or_king else f"!({honor})")
            if self.min_top_three_honors is not None:
                suit_code = _SUIT_CARD_CODES[self.suit]
                alternatives = (
                    "(" + " && ".join(f"hascard({seat_name}, {rank}{suit_code})" for rank in ranks) + ")"
                    for ranks in combinations("AKQ", self.min_top_three_honors)
                )
                expressions.append("(" + " || ".join(alternatives) + ")")
            if self.max_outside_major_length is not None:
                expressions.extend(
                    f"({major_name}({seat_name}) <= "
                    f"{self.max_outside_major_length})"
                    for major, major_name in (
                        (Denomination.SPADES, "spades"),
                        (Denomination.HEARTS, "hearts"),
                    )
                    if major is not self.suit
                )
            if self.longest_qualifying_suit_min_length is not None:
                if self.suit_tie_order is None:
                    raise RuntimeError(
                        "A longest-suit condition must define its tie order."
                    )
                candidate_priority = self.suit_tie_order.index(self.suit)
                for other_suit in _SUIT_ORDER:
                    if other_suit is self.suit:
                        continue
                    other_suit_name = _SUIT_NAMES[other_suit]
                    other_qualifiers = [
                        f"({other_suit_name}({seat_name}) >= "
                        f"{self.longest_qualifying_suit_min_length})",
                    ]
                    if self.min_suit_hcp is not None:
                        other_qualifiers.append(
                            f"(hcp({seat_name}, {other_suit_name}) >= "
                            f"{self.min_suit_hcp})"
                        )
                    if self.max_outside_major_length is not None:
                        other_qualifiers.extend(
                            f"({major_name}({seat_name}) <= "
                            f"{self.max_outside_major_length})"
                            for major, major_name in (
                                (Denomination.SPADES, "spades"),
                                (Denomination.HEARTS, "hearts"),
                            )
                            if major is not other_suit
                        )
                    candidate_length = f"{_SUIT_NAMES[self.suit]}({seat_name})"
                    other_length = f"{other_suit_name}({seat_name})"
                    comparison = (
                        f"({other_length} >= {candidate_length})"
                        if self.suit_tie_order.index(other_suit) < candidate_priority
                        else f"({other_length} > {candidate_length})"
                    )
                    other_qualifiers.append(comparison)
                    expressions.append(
                        "!(" + " && ".join(other_qualifiers) + ")"
                    )
        if self.longest_preempt_suit:
            if self.suit is None or self.suit_tie_order is None:
                raise RuntimeError(
                    "A longest-preempt-suit condition must define its suit and tie order."
                )
            expressions.extend(
                _longest_preempt_suit_dealer_expressions(
                    seat_name,
                    self.suit,
                    self.suit_tie_order,
                )
            )
        if not expressions:
            return None
        return " && ".join(expressions)


@dataclass(frozen=True)
class SimulationCandidate:
    options: tuple[tuple[Call, RuleCondition], ...]
    legal_only: bool = False
    requires_partscore: tuple[Call, ...] = ()

    def select(self, context: DecisionContext, partscores: tuple[Call, ...]) -> Call | None:
        if self.requires_partscore and not any(call in partscores for call in self.requires_partscore):
            return None
        for call, condition in self.options:
            if not self.legal_only or call in context.legal_calls:
                return call if condition.matches(context) else None
        return None


@dataclass(frozen=True)
class SimulationInvitation:
    calls: tuple[Call, ...]
    condition: RuleCondition
    best_game: Call | None = None
    requires_partscore: tuple[Call, ...] = ()
    require_stoppers: bool = False


@dataclass(frozen=True)
class StrengthSimulation:
    partscores: tuple[Call, ...]
    games: tuple[Call, ...]
    invitations: tuple[Call, ...]
    fallback_invitation: Call
    fit_requirements: tuple[tuple[Call, Denomination], ...]
    partscore_candidates: tuple[SimulationCandidate, ...] = ()
    game_candidates: tuple[SimulationCandidate, ...] = ()
    stopper_suits: tuple[Denomination, ...] = ()
    restricted_game: Call | None = None
    restricted_game_when: RuleCondition = RuleCondition()
    restricted_game_unconditional: bool = False
    restricted_game_fallback: Call | None = None
    invitation_rules: tuple[SimulationInvitation, ...] = ()
    dealer_select_calls: tuple[Call, ...] = ()

    @staticmethod
    def compare(context: DecisionContext, rule_id: str, choices: tuple[Call, ...]) -> Call:
        if len(choices) == 1:
            return choices[0]
        if context.simulation_evaluator is None:
            raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
        choice = context.simulation_evaluator(choices)
        if choice not in choices:
            raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
        return choice

    def choose(self, context: DecisionContext, rule_id: str) -> Call:
        requirements = dict(self.fit_requirements)

        def eligible(call: Call) -> bool:
            suit = requirements.get(call)
            return suit is None or context.fit_states[suit].private is PrivateFitState.FIT

        stopped = True
        if self.partscore_candidates:
            if self.stopper_suits:
                if context.hand.suit_honors is None:
                    raise ValueError("Stopper-dependent simulation decisions require suit honors.")
                stopped = all(
                    _has_stopper(
                        context.hand.suit_honors[_SUIT_ORDER.index(suit)],
                        context.hand.shape[_SUIT_ORDER.index(suit)],
                    )
                    for suit in self.stopper_suits
                )
            def select_candidates(
                candidates: tuple[SimulationCandidate, ...], eligible_partscores: tuple[Call, ...],
            ) -> tuple[Call, ...]:
                selected: list[Call] = []
                for candidate in candidates:
                    call = candidate.select(context, eligible_partscores)
                    if call is not None:
                        selected.append(call)
                return tuple(selected)

            partscores = select_candidates(self.partscore_candidates, ())
            games = select_candidates(self.game_candidates, partscores)
            if not partscores or not games:
                raise RuntimeError(f"Rule {rule_id!r} has no eligible partscore or game.")
        else:
            partscores = tuple(call for call in self.partscores if eligible(call))
            games = tuple(call for call in self.games if eligible(call))
        evaluator = context.preempt_response_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {rule_id!r} requires a pass-blast-invite simulation evaluator.")
        game_wins, partscore_wins, game, partscore = evaluator(
            partscores, games, games, context.partner_hcp_range,
        )
        if game not in games or partscore not in partscores:
            raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
        if game_wins:
            if (
                game == self.restricted_game
                and not self.restricted_game_unconditional
                and not (stopped and self.restricted_game_when.matches(context))
            ):
                alternatives = tuple(call for call in games if call != game)
                if alternatives:
                    return self.compare(context, rule_id, alternatives)
                if self.restricted_game_fallback is None:
                    raise RuntimeError(f"Rule {rule_id!r} has no restricted-game fallback.")
                return self.restricted_game_fallback
            return game
        if partscore_wins:
            return partscore
        if self.partscore_candidates:
            for invitation in self.invitation_rules:
                if (
                    (invitation.best_game is None or invitation.best_game == game)
                    and (
                        not invitation.requires_partscore
                        or any(call in partscores for call in invitation.requires_partscore)
                    )
                    and (not invitation.require_stoppers or stopped)
                    and invitation.condition.matches(context)
                ):
                    return self.compare(context, rule_id, invitation.calls)
            return partscore
        invitations = tuple(call for call in self.invitations if eligible(call))
        if not invitations:
            return self.fallback_invitation
        return self.compare(context, rule_id, invitations)

    def dealer_condition(
        self, context: DecisionContext | _PublicInferenceContext, observed_call: Call,
    ) -> DealerCallCondition:
        if self.partscore_candidates:
            return DealerCallCondition(selects_call=observed_call in self.dealer_select_calls)
        requirements = dict(self.fit_requirements)
        if observed_call == self.fallback_invitation:
            suits = tuple(dict.fromkeys(requirements[call] for call in self.invitations if call in requirements))
            return DealerCallCondition(tuple(
                f"({_SUIT_NAMES[suit]}({_SEAT_NAMES[context.seat]}) < "
                f"{8 - context.fit_states[suit].partner_length.minimum})"
                for suit in suits
            ), selects_call=True)
        if observed_call not in (*self.partscores, *self.games, *self.invitations):
            return DealerCallCondition()
        suit = requirements.get(observed_call)
        if suit is None:
            return DealerCallCondition(selects_call=True)
        minimum = max(0, 8 - context.fit_states[suit].partner_length.minimum)
        return DealerCallCondition(
            (f"({_SUIT_NAMES[suit]}({_SEAT_NAMES[context.seat]}) >= {minimum})",),
            selects_call=True,
        )


class _SimulationChoice(Protocol):
    def choose(self, context: DecisionContext, rule_id: str) -> Call: ...

    def dealer_condition(
        self, context: DecisionContext | _PublicInferenceContext, observed_call: Call,
    ) -> DealerCallCondition: ...


class _RuleAction(Enum):
    # The order preserves the existing precedence for programmatic rules.
    STRENGTH_SIMULATION = "strength_simulation"
    SUPPORT_DOUBLE_RESPONSE = "support_double_response"
    DOUBLE_REOPENING = "opener_double_reopening"
    EXPECTED_FIT = "expected_fit_runout"
    INVITE_IN_UNBID_SUITS = "invite_in_unbid_suits"
    PREEMPT_RESPONSE = "two_level_preempt_response"
    XYNT_MAJOR = "xynt_major_simulation"
    PASS_BLAST_INVITE = "pass_blast_invite"
    LIMITED_HAND = "after_partner_limited"
    GAME_FORCE = "jump_to_game_in_gf"
    EXTRA_SUIT_LENGTH = "show_extra_suit_length"
    STAGED_SIMULATION = "staged_simulation"
    ONE_ROUND_FORCE_RESPONSE = "respond_to_one_round_force"
    SIMULATE = "evaluate_calls"
    CALL = "call"


_VALUE_ACTION_KEYS = frozenset({
    "call", "try_calls", "evaluate_calls", "evaluate_expected_fit", "strength_simulation", "staged_simulation",
})
_BOOLEAN_ACTION_KEYS = frozenset(action.value for action in _RuleAction) - _VALUE_ACTION_KEYS - {
    "support_double_response", "opener_double_reopening", "expected_fit_runout", "invite_in_unbid_suits",
}


@dataclass(frozen=True, slots=True)
class _CallSimulation:
    candidates: tuple[Call, ...]
    _suit_length_bounds: dict[Denomination, tuple[int | None, int | None]]
    _call_map: dict[Call, Call]
    opposite_hcp_range: tuple[int, int] | None
    hypothetical_contracts: bool
    partner_declarer: bool
    cheapest_legal: bool
    constrain_from_when: bool
    require_configured_result: bool

    def suit_length_bounds(self, call: Call) -> tuple[int | None, int | None]:
        if isinstance(call, Bid):
            return self._suit_length_bounds.get(call.denomination, (None, None))
        return None, None

    @property
    def has_mapping(self) -> bool:
        return bool(self._call_map)

    def declared_calls(self) -> frozenset[Call]:
        return frozenset(self._call_map.get(call, call) for call in self.candidates)

    def evaluate(self, context: DecisionContext, rule_id: str, candidates: tuple[Call, ...]) -> Call:
        if self.hypothetical_contracts:
            evaluator, label = context.hypothetical_contract_evaluator, "hypothetical contract evaluator"
        elif self.partner_declarer:
            evaluator, label = context.partner_declarer_simulation_evaluator, "partner-declarer simulation evaluator"
        elif self.opposite_hcp_range is not None:
            if context.opposite_hcp_simulation_evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires an opposite-HCP-range simulation evaluator.")
            return context.opposite_hcp_simulation_evaluator(candidates, self.opposite_hcp_range)
        else:
            evaluator, label = context.simulation_evaluator, "simulation evaluator"
        if evaluator is None:
            raise RuntimeError(f"Rule {rule_id!r} requires a {label}.")
        return evaluator(candidates)

    def mapped_call(self, context: _PublicRuleContext, call: Call) -> Call:
        if call not in self._call_map:
            return call
        mapped = self._call_map[call]
        if self.cheapest_legal:
            assert isinstance(mapped, Bid)
            return min(
                (
                    candidate for candidate in context.legal_calls
                    if isinstance(candidate, Bid) and candidate.denomination is mapped.denomination
                ),
                key=lambda candidate: candidate.order,
            )
        return mapped


@dataclass(frozen=True)
class BiddingRule:
    rule_id: str
    condition: RuleCondition
    preferred_calls: tuple[Call, ...]
    explanation: str | None = None
    evaluate_calls: bool = False
    jump_to_game_in_gf: bool = False
    respond_to_one_round_force: bool = False
    show_extra_suit_length: bool = False
    staged_simulation: str | None = None
    opposite_hcp_range: tuple[int, int] | None = None
    simulated_call_map: tuple[tuple[Call, Call], ...] = ()
    simulate_partner_declarer: bool = False
    after_partner_limited: bool = False
    dealer_constraint_from_when: bool = False
    pass_blast_invite: bool = False
    xynt_major_simulation: bool = False
    private_only: bool = False
    preemptive_opening: bool = False
    systemic_preempt_overcall: bool = False
    evaluate_suit_lengths: tuple[tuple[Denomination, int | None, int | None], ...] = ()
    map_to_cheapest_legal: bool = False
    two_level_preempt_response: bool = False
    simulate_hypothetical_contracts: bool = False
    game_force_extra_length: bool = False
    describe_limited_game: bool = False
    reserved_descriptions: frozenset[Bid] = frozenset()
    evaluate_unbid_suit_min_length: int | None = None
    unbid_suit_opening_offset: int = 0
    invite_in_unbid_suits: bool = False
    allow_forcing_pass: bool = False
    competitive_pass_blast: bool = False
    opener_double_reopening: bool = False
    expected_fit_runout: bool = False
    support_double_response: _SimulationChoice | None = None
    require_configured_simulation: bool = False
    strength_simulation: StrengthSimulation | None = None
    _action: _RuleAction = field(init=False, repr=False, compare=False)
    _staged_plan: _StagedSimulation | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        action = next((
            mode for mode in _RuleAction
            if mode is not _RuleAction.CALL and getattr(self, mode.value) not in (False, None)
        ), _RuleAction.CALL)
        object.__setattr__(self, "_action", action)
        if action is _RuleAction.STAGED_SIMULATION:
            assert self.staged_simulation is not None
            object.__setattr__(self, "_staged_plan", _compile_staged_simulation(self.staged_simulation))

    @cached_property
    def _call_simulation(self) -> _CallSimulation:
        return _CallSimulation(
            candidates=self.preferred_calls,
            _suit_length_bounds={
                suit: (minimum, maximum) for suit, minimum, maximum in self.evaluate_suit_lengths
            },
            _call_map=dict(self.simulated_call_map),
            opposite_hcp_range=self.opposite_hcp_range,
            hypothetical_contracts=self.simulate_hypothetical_contracts,
            partner_declarer=self.simulate_partner_declarer,
            cheapest_legal=self.map_to_cheapest_legal,
            constrain_from_when=self.dealer_constraint_from_when,
            require_configured_result=self.require_configured_simulation or bool(
                self.simulated_call_map and (
                    not self.simulate_hypothetical_contracts or self.dealer_constraint_from_when
                )
            ),
        )

    @cached_property
    def _declared_calls(self) -> frozenset[Call]:
        if not self.simulated_call_map:
            return frozenset(self.preferred_calls)
        return self._call_simulation.declared_calls()

    def _allows_call(self, context: _PublicRuleContext, call: Call) -> bool:
        return call in context.legal_calls or (
            call is PassCall.PASS and context.one_round_forcing and self.allow_forcing_pass
        )

    def _available_simulation_calls(self, context: _PublicRuleContext) -> tuple[Call, ...]:
        simulation = self._call_simulation
        return tuple(
            call for call in simulation.candidates
            if simulation.hypothetical_contracts or self._allows_call(context, call)
        )

    def _simulation_candidates(self, context: DecisionContext) -> tuple[Call, ...]:
        if self.evaluate_unbid_suit_min_length is not None:
            return self._unbid_suit_simulation_candidates(context, minimum=self.evaluate_unbid_suit_min_length)
        simulation = self._call_simulation
        candidates: list[Call] = []
        for call in self._available_simulation_calls(context):
            minimum, maximum = simulation.suit_length_bounds(call)
            if isinstance(call, Bid) and (minimum is not None or maximum is not None):
                length = context.hand.shape[_SUIT_ORDER.index(call.denomination)]
                if (minimum is not None and length < minimum) or (maximum is not None and length > maximum):
                    continue
            candidates.append(call)
        return tuple(candidates)

    def _unbid_suit_simulation_candidates(
        self, context: _PublicRuleContext, *, minimum: int = 0,
    ) -> tuple[Call, ...]:
        shape = context.hand.shape if isinstance(context, DecisionContext) else None
        partscores: list[Bid] = []
        games: list[Bid] = []
        for suit in _unbid_suits(context, self.unbid_suit_opening_offset):
            if shape is not None and shape[_SUIT_ORDER.index(suit)] < minimum:
                continue
            bids = sorted(
                (call for call in self.preferred_calls
                 if isinstance(call, Bid) and call.denomination is suit and call in context.legal_calls),
                key=lambda call: call.order,
            )
            if not bids:
                continue
            if not _is_game_bid(bids[0]):
                partscores.append(bids[0])
            game = next((call for call in bids if _is_game_bid(call)), None)
            if game is not None:
                games.append(game)
        passed = (PassCall.PASS,) if PassCall.PASS in self.preferred_calls and PassCall.PASS in context.legal_calls else ()
        notrump = Bid(3, Denomination.NOTRUMP)
        notrump_calls = (notrump,) if notrump in self.preferred_calls and notrump in context.legal_calls else ()
        return (
            *passed, *sorted(partscores, key=lambda call: call.order),
            *notrump_calls, *sorted(games, key=lambda call: call.order),
        )

    def _unbid_suit_invitations(
        self, context: _PublicRuleContext, calls: Sequence[Call],
    ) -> dict[Bid, Bid]:
        return {
            call: Bid(3, call.denomination)
            for call in calls
            if isinstance(call, Bid) and _is_game_bid(call)
            and Bid(3, call.denomination) in context.legal_calls
            and any(
                isinstance(partscore, Bid) and partscore.denomination is call.denomination
                and partscore.level < 3 for partscore in calls
            )
        }

    def _high_level_unbid_suits(self, calls: Sequence[Call]) -> tuple[Denomination, ...]:
        suits = tuple(dict.fromkeys(
            call.denomination for call in calls if isinstance(call, Bid)
        ))
        return tuple(
            suit for suit in suits
            if min(call.level for call in calls if isinstance(call, Bid) and call.denomination is suit) >= 4
        )

    def _unbid_suit_public_context(self, context: _AuctionContext) -> _AuctionContext:
        standing = next(
            (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)), None,
        )
        legal: frozenset[Call] = frozenset(
            call for call in self.preferred_calls
            if isinstance(call, Bid) and (standing is None or call.order > standing.order)
        ) | {PassCall.PASS}
        return replace(context, legal_calls=legal)

    def _choose_unbid_suit_advance(self, context: DecisionContext) -> Call:
        candidates = self._simulation_candidates(context)
        if not candidates:
            has_unbid_suit = any(
                context.hand.shape[_SUIT_ORDER.index(suit)] >= 4
                for suit in _unbid_suits(context, self.unbid_suit_opening_offset)
            )
            one_nt = Bid(1, Denomination.NOTRUMP)
            return one_nt if (
                not has_unbid_suit and context.hand.hcp >= 10 and one_nt in context.legal_calls
            ) else PassCall.PASS
        high_level = bool(self._high_level_unbid_suits(candidates))
        if high_level and PassCall.PASS in context.legal_calls:
            candidates = (PassCall.PASS, *candidates)
        if len(candidates) == 1:
            return candidates[0]
        invitations = {} if high_level else self._unbid_suit_invitations(context, candidates)
        if invitations:
            evaluator = context.pass_blast_invite_evaluator
            if evaluator is None:
                raise RuntimeError(f"Rule {self.rule_id!r} requires a pass-blast-invite simulation evaluator.")
            minimum, maximum = evaluator(candidates, None, context.partner_hcp_range)
            if minimum not in candidates or maximum not in candidates:
                raise RuntimeError(f"Simulation for rule {self.rule_id!r} returned an unconfigured call.")
            if isinstance(minimum, Bid) and _is_game_bid(minimum):
                return minimum
            if isinstance(maximum, Bid) and maximum in invitations:
                return invitations[maximum]
            if not isinstance(maximum, Bid) or not _is_game_bid(maximum):
                return minimum
        evaluator = context.simulation_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {self.rule_id!r} requires a simulation evaluator.")
        winner = evaluator(candidates)
        if winner not in candidates:
            raise RuntimeError(f"Simulation for rule {self.rule_id!r} returned an unconfigured call.")
        return winner

    def _mapped_simulation_call(self, context: _PublicRuleContext, call: Call) -> Call:
        return self._call_simulation.mapped_call(context, call)

    def decide(self, context: DecisionContext, module_id: str) -> ModuleDecision | None:
        condition_matches = (
            _systemic_preempt_overcall_condition_matches(context, self.condition)
            if self.systemic_preempt_overcall
            else self.condition.matches(context)
        )
        if not condition_matches:
            return None
        call = self._choose_action(context)
        return None if call is None else ModuleDecision(call, module_id, self.rule_id, self.explanation)

    def _structured_simulation(self) -> _SimulationChoice:
        simulation = self.strength_simulation if self._action is _RuleAction.STRENGTH_SIMULATION else self.support_double_response
        assert simulation is not None
        return simulation

    def _choose_action(self, context: DecisionContext) -> Call | None:
        action = self._action
        if action in (_RuleAction.STRENGTH_SIMULATION, _RuleAction.SUPPORT_DOUBLE_RESPONSE):
            call = self._structured_simulation().choose(context, self.rule_id)
        elif action is _RuleAction.DOUBLE_REOPENING:
            call = _opener_double_reopening_call(context, self.rule_id)
        elif action is _RuleAction.EXPECTED_FIT:
            candidates = tuple(call for call in self.preferred_calls if call in context.legal_calls)
            if len(candidates) == 1:
                call = candidates[0]
            else:
                evaluator = context.expected_fit_evaluator
                if evaluator is None:
                    raise RuntimeError(f"Rule {self.rule_id!r} requires an expected-fit evaluator.")
                call = evaluator(candidates)
                if call not in candidates:
                    raise RuntimeError(f"Expected-fit evaluator for {self.rule_id!r} returned an unconfigured call.")
        elif action is _RuleAction.INVITE_IN_UNBID_SUITS:
            call = self._choose_unbid_suit_advance(context)
        elif action is _RuleAction.PREEMPT_RESPONSE:
            preempt_context = (
                _preempt_continuation_context(context)
                if self.condition.also_after_jump_overcall else context
            )
            call = _two_level_preempt_response(preempt_context, self.rule_id)
            if call is not None and call not in context.legal_calls:
                raise RuntimeError(f"Rule {self.rule_id!r} selected illegal call {call!s}.")
        elif action is _RuleAction.XYNT_MAJOR:
            call = self._choose_xynt_major(context)
            if call is not None and call not in context.legal_calls:
                raise RuntimeError(f"Rule {self.rule_id!r} selected illegal call {call!s}.")
        elif action is _RuleAction.PASS_BLAST_INVITE:
            call = self._choose_pass_blast(context)
        elif action is _RuleAction.LIMITED_HAND:
            call = self._choose_limited_hand_response(context)
        elif action is _RuleAction.GAME_FORCE:
            call = _jump_to_game_in_gf(context, self.rule_id)
        elif action is _RuleAction.EXTRA_SUIT_LENGTH:
            call = _extra_length_call(context, game_force=self.game_force_extra_length)
        elif action is _RuleAction.STAGED_SIMULATION:
            assert self._staged_plan is not None
            call = _choose_staged_simulation(context, self.rule_id, self._staged_plan)
        elif action in (_RuleAction.SIMULATE, _RuleAction.ONE_ROUND_FORCE_RESPONSE):
            call = self._choose_simulated_call(
                context, forcing_response=action is _RuleAction.ONE_ROUND_FORCE_RESPONSE,
            )
        else:
            call = self._selected_call(context)
        return call

    def _choose_xynt_major(self, context: DecisionContext) -> Call | None:
        response = context.auction[-4].call
        spades, hearts = context.hand.shape[:2]
        both_majors = response == Bid(1, Denomination.SPADES) and spades >= 5 and hearts >= 5
        if both_majors:
            partscores = (
                (Bid(2, Denomination.HEARTS),)
                if context.auction[-6].call == Bid(1, Denomination.HEARTS)
                else (Bid(2, Denomination.HEARTS), Bid(2, Denomination.SPADES))
            )
            games = (Bid(4, Denomination.HEARTS), Bid(4, Denomination.SPADES))
            signoff, game_call = Bid(2, Denomination.HEARTS), Bid(2, Denomination.NOTRUMP)
        else:
            major = (
                Denomination.HEARTS
                if (response == Bid(1, Denomination.HEARTS) and hearts >= 5)
                or (response == Bid(1, Denomination.SPADES) and spades < 5 and hearts >= 5)
                else Denomination.SPADES
            )
            length = hearts if major is Denomination.HEARTS else spades
            if length < 5:
                return None
            signoff = Bid(2, major)
            partscores = (signoff,)
            games = (Bid(4, major),) if length >= 6 else (
                Bid(4, major), Bid(3, Denomination.NOTRUMP),
            )
            game_call = Bid(4, major) if length >= 6 else Bid(2, Denomination.DIAMONDS)
        evaluator = context.xynt_major_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {self.rule_id!r} requires an XYNT simulation evaluator.")
        game, partscore = evaluator(partscores, games, context.partner_hcp_range)
        return game_call if game else signoff if partscore else Bid(2, Denomination.CLUBS)

    def _choose_pass_blast(self, context: DecisionContext) -> Call | None:
        if context.pass_blast_invitation:
            return _pass_blast_invitation_response(context, self.rule_id)
        if not _pass_blast_applies(context, competitive=self.competitive_pass_blast):
            return None
        required_suit = self.condition.suit
        major_fit = any(
            (required_suit is None or suit is required_suit)
            and context.fit_states[suit].private is PrivateFitState.FIT
            for suit in (Denomination.HEARTS, Denomination.SPADES)
        )
        diamond_fit = (
            (required_suit is None or required_suit is Denomination.DIAMONDS)
            and _pass_blast_diamond_context(context)
            and context.fit_states[Denomination.DIAMONDS].private is PrivateFitState.FIT
        )
        if not major_fit and not diamond_fit:
            if required_suit is not None:
                return None
            possible = tuple(
                suit for suit in (Denomination.HEARTS, Denomination.SPADES)
                if context.fit_states[suit].private is PrivateFitState.NOT_YET_KNOWN
            )
            evaluator = context.pass_blast_notrump_evaluator
            if evaluator is None:
                raise RuntimeError(f"Rule {self.rule_id!r} requires a notrump simulation evaluator.")
            game, partscore_wins = evaluator(possible, context.partner_hcp_range)
            return Bid(3, Denomination.NOTRUMP) if game else (
                PassCall.PASS if partscore_wins else Bid(2, Denomination.NOTRUMP)
            )
        fit_suit = _pass_blast_fit_suit(
            context, required_suit=required_suit, competitive=self.competitive_pass_blast,
        )
        if fit_suit is None:
            return None
        partscore: Call = PassCall.PASS
        if fit_suit is Denomination.DIAMONDS:
            game_calls = (Bid(3, Denomination.NOTRUMP), Bid(5, Denomination.DIAMONDS))
        else:
            if (raise_call := Bid(2, fit_suit)) in context.legal_calls:
                partscore = raise_call
            game_calls = (Bid(4, fit_suit),)
        candidates = (partscore, *game_calls)
        evaluator = context.pass_blast_invite_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {self.rule_id!r} requires a pass-blast-invite simulation evaluator.")
        minimum, maximum = evaluator(candidates, fit_suit, context.partner_hcp_range)
        if minimum not in candidates or maximum not in candidates:
            raise RuntimeError(f"Simulation for rule {self.rule_id!r} returned an unconfigured call.")
        return minimum if minimum in game_calls else (
            partscore if maximum == partscore else Bid(3, fit_suit)
        )

    def _choose_limited_hand_response(self, context: DecisionContext) -> Call | None:
        if not _partner_limited_applies(context):
            return None
        candidates = _limited_hand_response_calls(context, self.preferred_calls)
        if not candidates:
            raise RuntimeError(f"Rule {self.rule_id!r} has no legal simulation candidates.")
        evaluator = context.opposite_hcp_simulation_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {self.rule_id!r} requires an opposite-HCP-range simulation evaluator.")
        call = evaluator(candidates, context.partner_hcp_range or (0, 37))
        if call not in candidates:
            raise RuntimeError(f"Simulation for rule {self.rule_id!r} returned unconfigured call {call!s}.")
        if isinstance(call, Bid) and _is_game_bid(call):
            return next((
                bid for bid, bounds in _limited_game_descriptions(context, self).items()
                if bounds.minimum <= context.hand.shape[_SUIT_ORDER.index(bid.denomination)] <= bounds.maximum
            ), call)
        return call

    def _choose_simulated_call(self, context: DecisionContext, *, forcing_response: bool) -> Call | None:
        if forcing_response and not _one_round_force_response_applies(context):
            return None
        candidates = (
            _one_round_force_response_calls(context, self.rule_id)
            if forcing_response else self._simulation_candidates(context)
        )
        if not candidates:
            return None
        simulation = self._call_simulation
        call = simulation.evaluate(context, self.rule_id, candidates)
        if call not in candidates and (
            simulation.require_configured_result
            or forcing_response
            or call is not PassCall.PASS
            or call not in context.legal_calls
        ):
            raise RuntimeError(f"Simulation for rule {self.rule_id!r} returned unconfigured call {call!s}.")
        call = self._mapped_simulation_call(context, call)
        if not self._allows_call(context, call):
            raise RuntimeError(f"Simulation for rule {self.rule_id!r} mapped to illegal call {call!s}.")
        return call

    def dealer_call_condition(
        self,
        context: _PublicRuleContext,
        observed_call: Call,
    ) -> DealerCallCondition:
        public_context_matches = (
            _systemic_preempt_overcall_public_context_matches(
                context, self.condition,
            )
            if self.systemic_preempt_overcall
            else self.condition.matches_public_context(context)
        )
        if not public_context_matches:
            return DealerCallCondition()
        return self._dealer_action_condition(context, observed_call)

    def _dealer_action_condition(self, context: _PublicRuleContext, observed_call: Call) -> DealerCallCondition:
        action = self._action
        if action in (_RuleAction.STRENGTH_SIMULATION, _RuleAction.SUPPORT_DOUBLE_RESPONSE):
            return self._structured_simulation().dealer_condition(context, observed_call)
        if action is _RuleAction.DOUBLE_REOPENING:
            return _opener_double_reopening_dealer_condition(context, observed_call)
        if action is _RuleAction.EXPECTED_FIT:
            return DealerCallCondition(selects_call=observed_call in self.preferred_calls)
        if self.systemic_preempt_overcall:
            return _systemic_preempt_overcall_dealer_condition(
                context, observed_call, self.preferred_calls,
                self.condition.minimum_hcp_in_context(context),
            )
        if action is _RuleAction.PASS_BLAST_INVITE:
            return self._dealer_pass_blast_condition(context, observed_call)
        if action is _RuleAction.LIMITED_HAND:
            return self._dealer_limited_hand_condition(context, observed_call)
        if self.simulated_call_map and not self._call_simulation.constrain_from_when:
            return DealerCallCondition()
        if self.evaluate_unbid_suit_min_length is not None:
            candidates = self._unbid_suit_simulation_candidates(context)
            if action is _RuleAction.INVITE_IN_UNBID_SUITS:
                if observed_call in (PassCall.PASS, Bid(1, Denomination.NOTRUMP)):
                    seat = _SEAT_NAMES[context.seat]
                    unbid = _unbid_suits(context, self.unbid_suit_opening_offset)
                    one_nt_legal = Bid(1, Denomination.NOTRUMP) in context.legal_calls
                    if observed_call is not PassCall.PASS and not one_nt_legal:
                        return DealerCallCondition()
                    if observed_call is PassCall.PASS and not one_nt_legal:
                        unbid = tuple(dict.fromkeys(
                            call.denomination for call in candidates if isinstance(call, Bid)
                        ))
                    expressions = tuple(f"({_SUIT_NAMES[suit]}({seat}) < 4)" for suit in unbid)
                    high_suits = self._high_level_unbid_suits(candidates)
                    if observed_call is PassCall.PASS and high_suits:
                        high_expressions = (
                            f"({_SUIT_NAMES[suit]}({seat}) >= 4)" for suit in high_suits
                        )
                        expressions = ("((" + " && ".join(expressions) + ") || "
                                       + " || ".join(high_expressions) + ")",)
                    if one_nt_legal:
                        comparison = "<" if observed_call is PassCall.PASS else ">="
                        expressions += (f"(hcp({seat}) {comparison} 10)",)
                    return DealerCallCondition(expressions, selects_call=True)
                candidates += tuple(self._unbid_suit_invitations(context, candidates).values())
            if observed_call not in candidates:
                return DealerCallCondition()
            if isinstance(observed_call, Bid) and observed_call.denomination in _SUIT_ORDER:
                suit = _SUIT_NAMES[observed_call.denomination]
                seat = _SEAT_NAMES[context.seat]
                return DealerCallCondition(
                    (f"({suit}({seat}) >= {self.evaluate_unbid_suit_min_length})",), selects_call=True,
                )
            return DealerCallCondition(selects_call=True)
        if action is _RuleAction.SIMULATE:
            simulation = self._call_simulation
            if isinstance(context, _PublicInferenceContext) and any(
                simulation.suit_length_bounds(call) != (None, None) for call in simulation.candidates
            ):
                return self._dealer_simulation_length_condition(context, observed_call, simulation)
            candidates = (
                self._simulation_candidates(context)
                if isinstance(context, DecisionContext) else self._available_simulation_calls(context)
            )
            if simulation.has_mapping:
                candidates = tuple(simulation.mapped_call(context, call) for call in candidates)
            if not simulation.constrain_from_when:
                if observed_call in candidates:
                    return DealerCallCondition(selects_call=True)
                return DealerCallCondition()
            if not candidates:
                return DealerCallCondition()
            expression = self.condition.dealer_expression(context.seat)
            if observed_call in candidates or (
                not simulation.has_mapping
                and observed_call is PassCall.PASS
                and observed_call in context.legal_calls
            ):
                return DealerCallCondition(
                    (expression,) if expression is not None else (),
                    selects_call=True,
                )
            if expression is not None:
                return DealerCallCondition((f"!({expression})",))
            return DealerCallCondition(impossible=True)
        if action is _RuleAction.ONE_ROUND_FORCE_RESPONSE:
            if not _one_round_force_response_applies(context):
                return DealerCallCondition()
            if observed_call == _opening_major_rebid(context, self.rule_id):
                return DealerCallCondition(selects_call=True)
            return _one_round_force_game_dealer_condition(context, observed_call)
        if action is _RuleAction.STAGED_SIMULATION:
            return DealerCallCondition()
        if action is _RuleAction.EXTRA_SUIT_LENGTH:
            return _extra_length_dealer_condition(
                context, observed_call, self.condition.dealer_expression(context.seat),
                game_force=self.game_force_extra_length,
            )
        if action is _RuleAction.GAME_FORCE:
            # Simulation choices depend on public bounds, not the placeholder hand.
            if (
                observed_call is PassCall.PASS
                and (context.game_reached or _is_defending_doubled_contract(context))
            ):
                return DealerCallCondition(selects_call=True)
            if observed_call == Bid(3, Denomination.NOTRUMP) and not any(
                context.fit_states.get(suit, SuitFitAssessment()).public
                is PublicFitState.FIT_ESTABLISHED
                for suit in (Denomination.HEARTS, Denomination.SPADES)
            ):
                return _notrump_stopper_dealer_condition(context)
            if isinstance(observed_call, Bid) and observed_call in (
                Bid(4, Denomination.HEARTS), Bid(4, Denomination.SPADES),
            ):
                if any(
                    context.has_tag(seat, f"game_force_exclude_{_SUIT_NAMES[observed_call.denomination]}")
                    for seat in (context.seat, context.seat.next.next)
                ):
                    return DealerCallCondition()
                assessment = context.fit_states.get(observed_call.denomination, SuitFitAssessment())
                if assessment.public is PublicFitState.FIT_ESTABLISHED:
                    return DealerCallCondition(selects_call=True)
                if assessment.public is PublicFitState.FIT_REJECTED:
                    return DealerCallCondition()
                minimum = max(
                    0, 7 - assessment.partner_length.minimum,
                    8 - assessment.partner_length.maximum,
                )
                expression = (
                    f"({_SUIT_NAMES[observed_call.denomination]}"
                    f"({_SEAT_NAMES[context.seat]}) >= {minimum})"
                )
                return DealerCallCondition((expression,), selects_call=True)
            if observed_call in (Bid(5, Denomination.CLUBS), Bid(5, Denomination.DIAMONDS)):
                return DealerCallCondition(selects_call=True)
            return DealerCallCondition()
        if self.condition.suit_overcall_tiers:
            return self._dealer_suit_overcall_condition(context, observed_call)
        if self.condition.suit_opening_min_lengths:
            return self._dealer_suit_opening_condition(context, observed_call)
        expected_call = (
            self._selected_call(context)
            if isinstance(context, DecisionContext)
            else self._fixed_selected_call(context)
        )
        if expected_call is None:
            return DealerCallCondition()

        expression = self.condition.dealer_expression(context.seat)
        if expected_call == observed_call:
            expressions = (expression,) if expression is not None else ()
            return DealerCallCondition(expressions, selects_call=True)
        if expression is None:
            return DealerCallCondition(impossible=True)
        return DealerCallCondition((f"!({expression})",))

    def _dealer_simulation_length_condition(
        self, context: _PublicInferenceContext, observed_call: Call, simulation: _CallSimulation,
    ) -> DealerCallCondition:
        eligible: list[tuple[str, ...]] = []
        matching: list[tuple[str, ...]] = []
        seat = _SEAT_NAMES[context.seat]
        for call in self._available_simulation_calls(context):
            minimum, maximum = simulation.suit_length_bounds(call)
            bounds: list[str] = []
            if isinstance(call, Bid) and (minimum is not None or maximum is not None):
                length = f"{_SUIT_NAMES[call.denomination]}({seat})"
                if minimum is not None and minimum > 0:
                    bounds.append(f"({length} >= {minimum})")
                if maximum is not None and maximum < 13:
                    bounds.append(f"({length} <= {maximum})")
            expressions = tuple(bounds)
            eligible.append(expressions)
            mapped = simulation.mapped_call(context, call)
            if mapped == observed_call and self._allows_call(context, mapped):
                matching.append(expressions)

        selected = _dealer_candidate_alternatives(matching)
        if not simulation.constrain_from_when:
            return DealerCallCondition(selected or (), selects_call=selected is not None)
        available = _dealer_candidate_alternatives(eligible)
        if available is None:
            return DealerCallCondition()
        if (
            observed_call is PassCall.PASS and observed_call in context.legal_calls
            and not simulation.has_mapping and not simulation.require_configured_result
        ):
            selected = available
        expression = self.condition.dealer_expression(context.seat)
        when = (expression,) if expression is not None else ()
        active = (*when, *available)
        if selected is not None:
            return DealerCallCondition((*when, *selected), selects_call=True, _rule_expressions=active)
        if active:
            return DealerCallCondition(("!(" + " && ".join(active) + ")",))
        return DealerCallCondition(impossible=True)

    def _dealer_pass_blast_condition(
        self, context: _PublicRuleContext, observed_call: Call,
    ) -> DealerCallCondition:
        if context.pass_blast_invitation:
            return _pass_blast_response_dealer_condition(context, observed_call)
        if not _pass_blast_applies(context, competitive=self.competitive_pass_blast):
            return DealerCallCondition()
        majors = (Denomination.HEARTS, Denomination.SPADES)
        required_majors = {
            suit for suit, minimum, _ in self.condition.suit_lengths
            if suit in majors and minimum is not None and minimum > 0
        }
        suit = self.condition.suit
        if suit is not None and suit in majors:
            required_majors.add(suit)
        if required_majors and isinstance(observed_call, Bid) and observed_call.denomination not in required_majors:
            return DealerCallCondition()
        if observed_call is PassCall.PASS:
            if required_majors and not _is_generic_pass_blast_rule(self):
                expression = self.condition.dealer_expression(context.seat)
                return DealerCallCondition((expression,) if expression is not None else (), selects_call=True)
            return DealerCallCondition()
        if observed_call in (Bid(2, Denomination.NOTRUMP), Bid(3, Denomination.NOTRUMP)):
            if any(context.fit_states[suit].public is PublicFitState.FIT_ESTABLISHED for suit in majors):
                return DealerCallCondition()
            return DealerCallCondition(tuple(
                f"({_SUIT_NAMES[suit]}({_SEAT_NAMES[context.seat]}) < "
                f"{8 - context.fit_states[suit].partner_length.minimum})"
                for suit in majors
                if context.fit_states[suit].public is not PublicFitState.FIT_REJECTED
            ), selects_call=True)
        if not _pass_blast_public_call(context, observed_call, competitive=self.competitive_pass_blast):
            return DealerCallCondition()
        assert isinstance(observed_call, Bid)
        assessment = context.fit_states[observed_call.denomination]
        if assessment.public is PublicFitState.FIT_ESTABLISHED:
            return DealerCallCondition(selects_call=True)
        minimum = max(0, 8 - assessment.partner_length.minimum)
        expression = f"({_SUIT_NAMES[observed_call.denomination]}({_SEAT_NAMES[context.seat]}) >= {minimum})"
        return DealerCallCondition((expression,), selects_call=True)

    def _dealer_limited_hand_condition(
        self, context: _PublicRuleContext, observed_call: Call,
    ) -> DealerCallCondition:
        if not _partner_limited_applies(context):
            return DealerCallCondition()
        descriptions = _limited_game_descriptions(context, self)
        if observed_call in descriptions:
            return _description_dealer_condition(
                context, observed_call, descriptions, self.condition.dealer_expression(context.seat),
            )
        candidates = _limited_hand_response_calls(context, self.preferred_calls, all_possible_fits=True)
        if observed_call == Bid(3, Denomination.NOTRUMP) and observed_call in candidates:
            return _notrump_stopper_dealer_condition(context)
        if (
            self.condition.invitation is True and observed_call in candidates
            and observed_call not in self.preferred_calls
            and isinstance(observed_call, Bid)
            and observed_call.denomination is not Denomination.NOTRUMP
        ):
            assessment = context.fit_states[observed_call.denomination]
            if assessment.public is not PublicFitState.FIT_ESTABLISHED:
                suit = _SUIT_NAMES[observed_call.denomination]
                seat = _SEAT_NAMES[context.seat]
                minimum = 8 - assessment.partner_length.minimum
                return DealerCallCondition((f"({suit}({seat}) >= {minimum})",), selects_call=True)
        return DealerCallCondition(selects_call=observed_call in candidates, impossible=observed_call not in candidates)

    def _selected_call(self, context: DecisionContext) -> Call | None:
        if self.systemic_preempt_overcall:
            return _systemic_preempt_overcall_call(
                context, self.preferred_calls,
            )
        if self.condition.suit_opening_min_lengths:
            tie_order = self.condition.suit_tie_order
            if tie_order is None:
                raise RuntimeError("Suit opening choices must define a tie order.")
            minimum_lengths = dict(self.condition.suit_opening_min_lengths)
            candidates = [
                call
                for call in self.preferred_calls
                if isinstance(call, Bid)
                and call in context.legal_calls
                and call.denomination in minimum_lengths
                and context.hand.shape[_SUIT_ORDER.index(call.denomination)]
                >= minimum_lengths[call.denomination]
            ]
            return min(
                candidates,
                key=lambda call: (
                    -context.hand.shape[_SUIT_ORDER.index(call.denomination)],
                    tie_order.index(call.denomination),
                ),
                default=None,
            )
        if self.condition.suit_overcall_tiers:
            tie_order = self.condition.suit_tie_order
            if tie_order is None:
                raise RuntimeError("Suit overcall tiers must define a tie order.")
            candidates = [
                call
                for call in self.preferred_calls
                if isinstance(call, Bid)
                and call in context.legal_calls
                and _is_nonjump_new_suit_overcall(context, call)
                and _suit_overcall_qualifies(context, call, self.condition)
            ]
            return min(
                candidates,
                key=lambda call: (
                    -context.hand.shape[_SUIT_ORDER.index(call.denomination)],
                    tie_order.index(call.denomination),
                ),
                default=None,
            )
        return self._fixed_selected_call(context)

    def _fixed_selected_call(self, context: _PublicRuleContext) -> Call | None:
        return next(
            (
                call
                for call in self.preferred_calls
                if self._allows_call(context, call)
                and _call_matches_rule(context, call, self.condition)
            ),
            None,
        )

    def _dealer_suit_overcall_condition(
        self,
        context: _PublicRuleContext,
        observed_call: Call,
    ) -> DealerCallCondition:
        tie_order = self.condition.suit_tie_order
        if tie_order is None:
            raise RuntimeError("Suit overcall tiers must define a tie order.")
        candidates = tuple(
            call
            for call in self.preferred_calls
            if isinstance(call, Bid)
            and call in context.legal_calls
            and any(
                level == call.level
                for level, _, _, _ in self.condition.suit_overcall_tiers
            )
            and _is_nonjump_new_suit_overcall(context, call)
        )
        qualifiers = {
            call: _suit_overcall_dealer_expression(context.seat, call, self.condition)
            for call in candidates
        }
        common = replace(
            self.condition, min_hcp=self.condition.minimum_hcp_in_context(context),
        ).dealer_expression(context.seat)
        return _dealer_longest_suit_condition(qualifiers, observed_call, tie_order, common, context.seat)

    def _dealer_suit_opening_condition(
        self,
        context: _PublicRuleContext,
        observed_call: Call,
    ) -> DealerCallCondition:
        tie_order = self.condition.suit_tie_order
        if tie_order is None:
            raise RuntimeError("Suit opening choices must define a tie order.")
        minimum_lengths = dict(self.condition.suit_opening_min_lengths)
        candidates = tuple(
            call
            for call in self.preferred_calls
            if isinstance(call, Bid)
            and call in context.legal_calls
            and call.denomination in minimum_lengths
        )
        seat_name = _SEAT_NAMES[context.seat]
        qualifiers = {
            call: (
                f"({_SUIT_NAMES[call.denomination]}({seat_name}) >= "
                f"{minimum_lengths[call.denomination]})"
            )
            for call in candidates
        }
        common = self.condition.dealer_expression(context.seat)
        return _dealer_longest_suit_condition(qualifiers, observed_call, tie_order, common, context.seat)


def _dealer_longest_suit_condition(
    qualifiers: Mapping[Bid, str], observed_call: Call, tie_order: tuple[Denomination, ...],
    common: str | None, seat: Seat,
) -> DealerCallCondition:
    if not isinstance(observed_call, Bid) or observed_call not in qualifiers:
        if not qualifiers:
            return DealerCallCondition()
        any_qualifier = " || ".join(f"({expression})" for expression in qualifiers.values())
        active = f"({common}) && ({any_qualifier})" if common is not None else f"({any_qualifier})"
        return DealerCallCondition((f"!({active})",))

    seat_name = _SEAT_NAMES[seat]
    observed_suit = observed_call.denomination
    observed_length = f"{_SUIT_NAMES[observed_suit]}({seat_name})"
    higher_priority = []
    for call, expression in qualifiers.items():
        if call == observed_call:
            continue
        suit = call.denomination
        other_length = f"{_SUIT_NAMES[suit]}({seat_name})"
        operator = ">=" if suit is not observed_suit and tie_order.index(suit) < tie_order.index(observed_suit) else ">"
        higher_priority.append(f"(({expression}) && ({other_length} {operator} {observed_length}))")
    selection = f"({qualifiers[observed_call]})"
    if higher_priority:
        selection += " && !(" + " || ".join(higher_priority) + ")"
    if common is not None:
        selection = f"({common}) && ({selection})"
    return DealerCallCondition((selection,), selects_call=True)


@dataclass(frozen=True)
class _SimulationStep:
    after: tuple[Call, ...]
    condition: RuleCondition
    candidates: tuple[Call, ...]
    opposite_hcp_range: tuple[int, int] | None
    results: tuple[tuple[tuple[Call, ...], RuleCondition, Call], ...]


@dataclass(frozen=True)
class _StagedSimulation:
    name: str
    routes: tuple[tuple[str, tuple[_SimulationStep, ...]], ...]

    def steps_for(self, opening: Bid | None) -> tuple[_SimulationStep, ...]:
        for opening_call, steps in self.routes:
            if opening_call == str(opening) and steps:
                return steps
        raise ValueError(f"No staged simulation {self.name!r} is configured for opening {opening!s}.")


@cache
def _compile_staged_simulation(name: str) -> _StagedSimulation:
    routes = _simulation_policy()["staged_simulations"].get(name, {})
    return _StagedSimulation(
        name, tuple((opening, _parse_simulation_steps(steps)) for opening, steps in routes.items()),
    )


def _parse_simulation_steps(route: Sequence[dict]) -> tuple[_SimulationStep, ...]:
    return tuple(_SimulationStep(
        tuple(map(_parse_call, step.get("after", ()))),
        _parse_condition(step["when"], index, {}) if "when" in step else RuleCondition(),
        tuple(map(_parse_call, step.get("evaluate_calls", ()))),
        _parse_opposite_hcp_range(step["opposite_hcp_range"], index)
        if "opposite_hcp_range" in step else None,
        tuple(
            (tuple(map(_parse_call, result["winners"])),
             _parse_condition(result["when"], index, {}) if "when" in result else RuleCondition(),
             _parse_call(result["call"]))
            for result in step.get("results", ())
        ),
    ) for index, step in enumerate(route))


def _choose_staged_simulation(context: DecisionContext, rule_id: str, plan: _StagedSimulation) -> Call:
    opening = next((entry.call for entry in context.auction if isinstance(entry.call, Bid)), None)
    winner: Call | None = None
    for step in plan.steps_for(opening):
        if (step.after and winner not in step.after) or not step.condition.matches(context):
            continue
        observed = winner
        if step.opposite_hcp_range is not None:
            evaluator = context.opposite_hcp_simulation_evaluator
            if evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires an opposite-HCP-range simulation evaluator.")
            observed = evaluator(step.candidates, step.opposite_hcp_range)
            if observed not in step.candidates:
                raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
        if not step.results:
            winner = observed
        for winners, condition, call in step.results:
            if observed in winners and condition.matches(context):
                return call
    if winner is None:
        raise RuntimeError(f"Rule {rule_id!r} has no staged simulation result.")
    return winner


@dataclass(frozen=True)
class BiddingModule:
    module_id: str
    version: str
    name: str
    rules: tuple[BiddingRule, ...]
    opponent_opening_calls: frozenset[Bid] | None = None
    partner_opening_calls: frozenset[Bid] | None = None
    uncontested_partner_opening: bool = False
    unpassed_responder: bool = False
    public_signals: tuple[PublicAuctionSignal, ...] = ()
    stop_after_major_fit: bool = False
    game_force_activation_strengths: frozenset[AuctionStrength] = frozenset()
    allow_opening: bool = False
    enabled_auctions: tuple[tuple[AuctionPatternCall, ...], ...] | None = None
    game_force_activation_after_game_openings: frozenset[Bid] = frozenset()
    enabled_by_tags: tuple[tuple[str, frozenset[str]], ...] = ()
    activation_prefixes: frozenset[tuple[Call, ...]] = frozenset()
    fourth_seat_notrump: bool = False
    nonforcing_only: bool = False
    simulation_preserve_opponents: tuple[tuple[Call, ...], ...] = ()

    @cached_property
    def _has_generic_pass_blast(self) -> bool:
        return any(_is_generic_pass_blast_rule(rule) for rule in self.rules)

    @cached_property
    def _pass_blast_priority_parts(
        self,
    ) -> tuple[
        BiddingModule | None, BiddingModule | None,
        BiddingModule | None, BiddingModule | None,
    ] | None:
        return _split_pass_blast_priority_module(self)

    def _context_for_activation(self, context: _AuctionContext) -> _AuctionContext:
        if (
            context.auction_strength in self.game_force_activation_strengths
            or (
                context.game_reached
                and self.game_force_activation_after_game_openings
                and _matches_partner_opening(
                    context, self.game_force_activation_after_game_openings, True, False,
                )
            )
        ):
            return replace(
                context,
                auction_strength=AuctionStrength.GAME_FORCING,
            )
        return context

    def choose(self, context: DecisionContext) -> ModuleDecision | None:
        context = self._context_for_activation(context)
        if not _matches_module_opening(context, self):
            return None
        for rule in self.rules:
            decision = rule.decide(context, self.module_id)
            if decision is not None:
                return decision
        return None

    def dealer_call_condition(
        self,
        context: _PublicRuleContext,
        observed_call: Call,
        *,
        explicit_forcing_pass: bool = False,
    ) -> DealerCallCondition:
        context = self._context_for_activation(context)
        if not _matches_module_opening(context, self):
            return DealerCallCondition()
        public_condition = _public_signal_dealer_condition(
            self.public_signals,
            context,
            observed_call,
        )
        if public_condition is not None and public_condition.selects_call and not explicit_forcing_pass:
            for rule in self.rules:
                if rule._action is _RuleAction.STRENGTH_SIMULATION and rule.condition.matches_public_context(context):
                    fit_condition = rule.dealer_call_condition(context, observed_call)
                    if fit_condition.selects_call:
                        return DealerCallCondition(
                            tuple(dict.fromkeys((*public_condition.expressions, *fit_condition.expressions))),
                            selects_call=True,
                        )
            return public_condition
        expressions: list[str] = (
            list(public_condition.expressions) if public_condition is not None else []
        )
        matching_branches: list[tuple[str, ...]] = []
        for rule in self.rules:
            if rule.private_only:
                continue
            condition = rule.dealer_call_condition(context, observed_call)
            if explicit_forcing_pass and condition.selects_call and not rule.allow_forcing_pass:
                continue
            if condition.impossible:
                if matching_branches:
                    break
                return condition
            if condition.selects_call:
                matching_branches.append(
                    (*expressions, *condition.expressions)
                )
                active = (
                    condition.expressions if condition._rule_expressions is None
                    else condition._rule_expressions
                )
                if not active:
                    break
                expressions.append(
                    "!(" + " && ".join(active) + ")"
                )
            else:
                expressions.extend(condition.expressions)

        if not matching_branches:
            return DealerCallCondition(tuple(expressions))
        if len(matching_branches) == 1:
            return DealerCallCondition(
                matching_branches[0],
                selects_call=True,
            )

        alternatives = []
        for branch in matching_branches:
            alternatives.append(
                "(" + " && ".join(f"({expression})" for expression in branch) + ")"
            )
        return DealerCallCondition(
            ("(" + " || ".join(alternatives) + ")",),
            selects_call=True,
        )


class BiddingSystem(Protocol):
    def choose_call(
        self,
        context: DecisionContext,
    ) -> Call | OutOfBookDecision:
        """Choose a legal call using the current decision context."""
        ...


@dataclass(frozen=True)
class CompositeBiddingSystem:
    system_id: str
    version: str
    name: str
    modules: tuple[BiddingModule, ...]
    fallback: Call | OutOfBookDecision
    pass_unresolved_forcing: bool = False
    uncontested_only: bool = False

    def __post_init__(self) -> None:
        module_ids = [module.module_id for module in self.modules]
        if len(set(module_ids)) != len(module_ids):
            raise ValueError("A system cannot include a module more than once.")

    def choose_call(
        self,
        context: DecisionContext,
    ) -> Call | OutOfBookDecision:
        if self._must_pass_after_interference(context):
            return PassCall.PASS
        context = _context_with_public_signals(context, self.modules, self.fallback)
        return self._choose_call_from_context(context)

    def choose_call_with_state(
        self,
        context: DecisionContext,
        state_generator: AuctionStateGenerator,
    ) -> Call | OutOfBookDecision:
        if state_generator.modules != self.modules:
            raise ValueError(
                "The auction state generator must use this system's modules."
            )
        if self._must_pass_after_interference(context):
            return PassCall.PASS
        return self._choose_call_from_context(
            state_generator.context_for(context)
        )

    def _must_pass_after_interference(
        self, context: DecisionContext | PublicAuctionObservation,
    ) -> bool:
        return self.uncontested_only and any(
            entry.call is not PassCall.PASS
            and not _same_partnership(entry.seat, context.seat)
            for entry in context.auction
        )

    def _choose_call_from_context(
        self,
        context: DecisionContext,
    ) -> Call | OutOfBookDecision:
        context = replace(
            context,
            systemic_preempt_call=_systemic_preemptive_opening_call(
                context, self.modules,
            ),
        )
        legal_calls = context.legal_calls
        if context.one_round_forcing:
            context = replace(context, legal_calls=context.legal_calls - {PassCall.PASS})
        continuation = _uncontested_continuation_context(context, self.modules)
        if _is_forced_passed_continuation(context, continuation):
            for module in self.modules:
                if not any(signal.continuation_responder_passed for signal in module.public_signals):
                    continue
                decision = module.choose(context)
                if decision is not None:
                    if decision.call not in legal_calls:
                        raise RuntimeError(f"Module {module.module_id!r} selected illegal call {decision.call!s}.")
                    return decision.call
        context = continuation
        order = _auction_rule_order(context, self.modules, descriptions=True)
        for module in order.selectable_modules():
            decision = module.choose(context)
            if decision is None:
                continue
            if decision.call not in legal_calls:
                raise RuntimeError(
                    f"Module {module.module_id!r} selected illegal call "
                    f"{decision.call!s}."
                )
            return decision.call
        if context.one_round_forcing:
            if self.pass_unresolved_forcing:
                if context.on_unresolved_forcing_pass is not None:
                    context.on_unresolved_forcing_pass()
                if context.on_default_pass is not None:
                    context.on_default_pass(DefaultPassReason.UNRESOLVED_FORCING)
                return PassCall.PASS
            raise RuntimeError("No continuation is configured for the one-round forcing bid.")
        if self.fallback is OutOfBookDecision.OUT_OF_BOOK:
            return self.fallback
        if self.fallback not in context.legal_calls:
            raise RuntimeError(
                f"System fallback {self.fallback!s} is not legal in this auction."
            )
        if self.fallback is PassCall.PASS and context.on_default_pass is not None:
            context.on_default_pass(DefaultPassReason.NO_RULE_SELECTED)
        return self.fallback

    def dealer_call_condition(
        self,
        context: DecisionContext | PublicAuctionObservation,
        observed_call: Call,
        *,
        state_generator: AuctionStateGenerator | None = None,
    ) -> DealerCallCondition:
        """Translate an observed call; a public observation needs no bidder hand."""
        if self._must_pass_after_interference(context):
            if observed_call is not PassCall.PASS:
                raise ValueError(f"Call {observed_call!s} is inconsistent with the {self.name!r} system.")
            return DealerCallCondition(selects_call=True)
        replay_context: DecisionContext | _PublicInferenceContext
        if state_generator is not None:
            if isinstance(context, DecisionContext):
                raise ValueError("Incremental Dealer replay requires a public auction observation.")
            if state_generator.modules != self.modules or state_generator._fallback != self.fallback:
                raise ValueError(
                    "The auction state generator must use this system's modules and fallback."
                )
            replay_context = state_generator.replay_observation(context)
        elif isinstance(context, DecisionContext):
            replay_context = _context_with_public_signals(context, self.modules, self.fallback)
        else:
            replay_context = AuctionStateGenerator(self.modules, fallback=self.fallback).replay_observation(context)
        replay_context = replace(
            replay_context,
            systemic_preempt_call_conditions=(
                _systemic_preemptive_opening_call_conditions(replay_context, self.modules)
            ),
        )
        return _dealer_call_condition(
            self.modules,
            self.fallback,
            replay_context,
            observed_call,
            self.name,
            self.pass_unresolved_forcing,
        )


def load_system(path: str | Path) -> CompositeBiddingSystem:
    """Load a modular manifest or translate a legacy system into generic rules."""
    system_path = Path(path)
    with system_path.open("rb") as system_file:
        config = tomllib.load(system_file)

    kind = config.get("kind")
    if kind == "system":
        return _load_composite_system(system_path, config)
    if kind is not None:
        raise ValueError(f"Unsupported system kind: {kind!r}.")
    return _load_legacy_system(system_path, config)


def load_module(path: str | Path) -> BiddingModule:
    """Load and validate a data-only TOML module containing ordered rules."""
    return _load_module(Path(path), ())


def _load_builtin_module(module_id: str) -> BiddingModule:
    return load_module(Path(__file__).resolve().parent.parent / "systems/modules" / f"{module_id}.toml")


@cache
def _simulation_policy():
    path = Path(__file__).resolve().parent.parent / "systems/simulation-policy.toml"
    with path.open("rb") as file:
        return tomllib.load(file)


@cache
def _simulation_auction_patterns(key: str) -> tuple[tuple[AuctionPatternCall, ...], ...]:
    return tuple(
        tuple(_parse_auction_pattern_call(call) for call in pattern)
        for pattern in _simulation_policy()[key]
    )


@dataclass(frozen=True)
class _ModuleActivation:
    opponent_opening_calls: frozenset[Bid] | None
    partner_opening_calls: frozenset[Bid] | None
    uncontested_partner_opening: bool
    unpassed_responder: bool
    stop_after_major_fit: bool
    allow_opening: bool
    nonforcing_only: bool

    def accepts_import(self, module: BiddingModule) -> bool:
        return (
            module.opponent_opening_calls == self.opponent_opening_calls
            and module.partner_opening_calls == self.partner_opening_calls
            and module.uncontested_partner_opening == self.uncontested_partner_opening
            and module.unpassed_responder == self.unpassed_responder
            and module.stop_after_major_fit == self.stop_after_major_fit
            and not module.allow_opening
            and (not self.allow_opening or all(
                rule.condition.after_opening_calls is not None
                or rule.condition.after_opening_calls_any is not None
                or rule.condition.opening_call is not None
                for rule in module.rules
            ))
        )


@dataclass
class _ModuleRuleSet:
    rules: list[BiddingRule]
    signals: list[PublicAuctionSignal]
    preserve_opponents: tuple[tuple[Call, ...], ...]
    uses_prefixes: bool
    prefixes: set[tuple[Call, ...]] = field(default_factory=set)

    def extend(
        self, rules: Sequence[BiddingRule], signals: Sequence[PublicAuctionSignal],
    ) -> None:
        self.rules.extend(rules)
        self.signals.extend(signals)


def _parse_module_metadata(
    config: dict[str, object], module_path: Path,
) -> tuple[str, str, str]:

    if config.get("schema_version") != 1 or config.get("kind") != "module":
        raise ValueError(f"Unsupported module schema in {module_path}.")
    module_keys = {"schema_version", "kind", "id", "version", "name"}
    optional_keys = {
        "rules",
        "opponent_opening_calls",
        "partner_opening_calls",
        "uncontested_partner_opening",
        "unpassed_responder",
        "strength_ranges",
        "public_signals",
        "stop_after_major_fit",
        "allow_opening",
        "imports",
        "rule_order",
        "advance_over_preempts",
        "competitive_new_suit_rebids",
        "competitive_minor_cue_raises",
        "opener_reopening",
        "family_one_rebids",
        "family_two_rebids",
        "one_notrump_competition",
        "stolen_bid_after",
        "support_doubles",
        "support_double_responses",
        "index_exact_auctions",
        "nonforcing_only",
        "simulation_preserve_opponents",
    }
    expected_keys = module_keys | (optional_keys & set(config))
    _require_keys(config, expected_keys, f"module file {module_path}")
    return _validate_metadata(config)


def _parse_module_activation(config: dict[str, object]) -> _ModuleActivation:
    opening_calls = (
        _parse_opponent_opening_calls(config["opponent_opening_calls"])
        if "opponent_opening_calls" in config
        else None
    )
    partner_opening_calls = (
        _parse_partner_opening_calls(config["partner_opening_calls"])
        if "partner_opening_calls" in config
        else None
    )
    uncontested_partner_opening = config.get("uncontested_partner_opening", False)
    if not isinstance(uncontested_partner_opening, bool):
        raise ValueError("uncontested_partner_opening must be a boolean.")
    if uncontested_partner_opening and partner_opening_calls is None:
        raise ValueError(
            "uncontested_partner_opening requires partner_opening_calls."
        )
    unpassed_responder = config.get("unpassed_responder", False)
    if not isinstance(unpassed_responder, bool):
        raise ValueError("unpassed_responder must be a boolean.")
    if unpassed_responder and partner_opening_calls is None:
        raise ValueError("unpassed_responder requires partner_opening_calls.")
    allow_opening = config.get("allow_opening", False)
    if not isinstance(allow_opening, bool):
        raise ValueError("allow_opening must be a boolean.")
    if allow_opening and (partner_opening_calls is None or opening_calls is not None):
        raise ValueError(
            "allow_opening requires partner_opening_calls and no opponent_opening_calls."
        )
    stop_after_major_fit = config.get("stop_after_major_fit", False)
    if not isinstance(stop_after_major_fit, bool):
        raise ValueError("stop_after_major_fit must be a boolean.")
    nonforcing_only = config.get("nonforcing_only", False)
    if not isinstance(nonforcing_only, bool):
        raise ValueError("nonforcing_only must be a boolean.")
    return _ModuleActivation(
        opening_calls, partner_opening_calls, uncontested_partner_opening,
        unpassed_responder, stop_after_major_fit, allow_opening, nonforcing_only,
    )


def _parse_simulation_preserve_opponents(
    config: Mapping[str, object],
) -> tuple[tuple[Call, ...], ...]:
    raw_preserve = config.get("simulation_preserve_opponents", [])
    if not isinstance(raw_preserve, list) or any(
        not isinstance(prefix, list) or len(prefix) != 4 for prefix in raw_preserve
    ):
        raise ValueError("simulation_preserve_opponents must contain four-call auction prefixes.")
    return tuple(tuple(_parse_call(call) for call in prefix) for prefix in raw_preserve)


def _load_module(
    path: Path,
    loading_paths: tuple[Path, ...],
    strength_overrides: Mapping[str, tuple[int | None, int | None] | None] | None = None,
    *,
    require_strength_overrides: bool = False,
) -> BiddingModule:
    module_path = path.resolve()
    if module_path in loading_paths:
        raise ValueError(f"Cyclic module import involving {module_path}.")
    with module_path.open("rb") as module_file:
        config = tomllib.load(module_file)

    module_id, version, name = _parse_module_metadata(config, module_path)
    activation = _parse_module_activation(config)
    preserve_opponents = _parse_simulation_preserve_opponents(config)
    strengths = _module_strength_ranges(
        config, module_id, strength_overrides, require_strength_overrides=require_strength_overrides,
    )
    contents = _parse_module_rules(config, strengths, preserve_opponents)
    raw_imports = config.get("imports", [])
    if not isinstance(raw_imports, list):
        raise ValueError("Module imports must be an array of tables.")
    _generate_module_rules(config, contents)
    _compose_module_imports(
        raw_imports, module_path, (*loading_paths, module_path), strength_overrides,
        activation, contents,
    )
    contents.rules = _order_module_rules(config, module_id, contents)
    _expand_module_auctions(config, contents)
    return BiddingModule(
        module_id=module_id,
        version=version,
        name=name,
        rules=tuple(contents.rules),
        opponent_opening_calls=activation.opponent_opening_calls,
        partner_opening_calls=activation.partner_opening_calls,
        uncontested_partner_opening=activation.uncontested_partner_opening,
        unpassed_responder=activation.unpassed_responder,
        public_signals=tuple(contents.signals),
        stop_after_major_fit=activation.stop_after_major_fit,
        allow_opening=activation.allow_opening,
        activation_prefixes=frozenset(contents.prefixes) if contents.uses_prefixes else frozenset(),
        nonforcing_only=activation.nonforcing_only,
        simulation_preserve_opponents=contents.preserve_opponents,
    )


def _module_strength_ranges(
    config: Mapping[str, object],
    module_id: str,
    strength_overrides: Mapping[str, tuple[int | None, int | None] | None] | None,
    *,
    require_strength_overrides: bool,
) -> dict[str, tuple[int | None, int | None] | None]:
    strength_ranges = _parse_strength_ranges(config.get("strength_ranges"))
    if strength_overrides:
        unknown = set(strength_overrides) - set(strength_ranges)
        if unknown and require_strength_overrides:
            raise ValueError(
                f"Module {module_id!r} lacks overridden strength ranges: "
                f"{', '.join(sorted(unknown))}."
            )
        strength_ranges.update(
            (name, bounds) for name, bounds in strength_overrides.items()
            if name in strength_ranges
        )
    return strength_ranges


def _parse_module_rules(
    config: Mapping[str, object],
    strength_ranges: dict[str, tuple[int | None, int | None] | None],
    preserve_opponents: tuple[tuple[Call, ...], ...],
) -> _ModuleRuleSet:
    raw_rules = config.get("rules", [])
    if not isinstance(raw_rules, list):
        raise ValueError("Module rules must be an array of tables.")
    public_signals = list(_parse_public_signals(config.get("public_signals"), strength_ranges))
    rules = list(
        _parse_rule(rule, index, strength_ranges)
        for index, rule in enumerate(raw_rules)
    )
    for rule in rules:
        if rule.two_level_preempt_response:
            opening = rule.condition.opening_call
            assert opening is not None
            public_signals.extend(_two_level_preempt_signals(opening))
    return _ModuleRuleSet(rules, public_signals, preserve_opponents, not rules and not public_signals)


def _generate_module_rules(config: Mapping[str, object], contents: _ModuleRuleSet) -> None:
    if "support_double_responses" in config and config.get("support_doubles") is not True:
        raise ValueError("support_double_responses requires support_doubles = true.")
    if "support_doubles" in config:
        if config["support_doubles"] is not True:
            raise ValueError("support_doubles must be true.")
        from .support_doubles import build_rules, support_auction_prefixes

        contents.extend(*build_rules(config.get("support_double_responses")))
        prefixes = support_auction_prefixes()
        contents.prefixes.update(prefixes)
        contents.prefixes.update(prefix[:2] for prefix in prefixes if prefix[2] is DoubleCall.DOUBLE)
    if "opener_reopening" in config:
        if config["opener_reopening"] is not True:
            raise ValueError("opener_reopening must be true.")
        added_rules, added_signals, prefixes = _opener_reopening_rules()
        contents.extend(added_rules, added_signals)
        contents.prefixes.update(prefixes)
    if "family_one_rebids" in config:
        if config["family_one_rebids"] is not True:
            raise ValueError("family_one_rebids must be true.")
        from .family_one_rebids import build_rules as build_family_one_rules

        added_rules, added_signals, prefixes = build_family_one_rules()
        contents.extend(added_rules, added_signals)
        contents.prefixes.update(prefixes)
        contents.preserve_opponents += tuple(prefixes)
    if "family_two_rebids" in config:
        family_two_config = config["family_two_rebids"]
        if family_two_config is not True and not isinstance(family_two_config, dict):
            raise ValueError("family_two_rebids must be true or a table.")
        from .family_two_rebids import family_two_module

        generated = family_two_module(None if family_two_config is True else family_two_config)
        contents.extend(generated.rules, generated.public_signals)
        prefixes = generated.simulation_preserve_opponents
        contents.prefixes.update(prefixes)
        contents.prefixes.update(prefix[:2] for prefix in prefixes)
        contents.preserve_opponents += prefixes
    if "one_notrump_competition" in config:
        if config["one_notrump_competition"] is not True:
            raise ValueError("one_notrump_competition must be true.")
        from .one_notrump_competition import build_rules as build_one_notrump_rules

        added_rules, added_signals, prefixes = build_one_notrump_rules()
        contents.extend(added_rules, added_signals)
        contents.prefixes.update(prefixes)
        contents.preserve_opponents += tuple(prefixes)
    for key, minor_cue_raises in (
        ("competitive_new_suit_rebids", False), ("competitive_minor_cue_raises", True),
    ):
        if key in config:
            contents.extend(*_competitive_new_suit_rebids(config[key], minor_cue_raises=minor_cue_raises))
            contents.uses_prefixes = False
    if "advance_over_preempts" in config:
        preempts = _parse_partner_opening_calls(config["advance_over_preempts"])
        if not preempts or any(
            call.denomination is Denomination.NOTRUMP or not 2 <= call.level <= 4
            for call in preempts
        ):
            raise ValueError("advance_over_preempts requires two- to four-level suit openings.")
        added_rules, added_signals, prefixes = _advances_over_preempts(preempts)
        contents.extend(added_rules, added_signals)
        contents.prefixes.update(prefixes)


def _compose_module_imports(
    imports: Sequence[object],
    module_path: Path,
    loading_paths: tuple[Path, ...],
    strength_overrides: Mapping[str, tuple[int | None, int | None] | None] | None,
    activation: _ModuleActivation,
    contents: _ModuleRuleSet,
) -> None:
    imported_ids: set[tuple[str, str]] = set()
    for index, raw_reference in enumerate(imports):
        reference = _parse_module_reference(
            raw_reference, module_path, f"Module import {index}",
            strength_overrides=strength_overrides,
        )
        imported = _load_module_reference(reference, loading_paths)
        import_key = (imported.module_id, reference.rule_id_prefix)
        if import_key in imported_ids:
            raise ValueError(f"Module imports {imported.module_id!r} more than once.")
        if not activation.accepts_import(imported):
            raise ValueError(
                f"Module import {imported.module_id!r} has incompatible activation."
            )
        contents.extend(imported.rules, imported.public_signals)
        imported_ids.add(import_key)
        contents.prefixes.update(imported.activation_prefixes)
        contents.uses_prefixes &= bool(imported.activation_prefixes)


def _order_module_rules(
    config: Mapping[str, object], module_id: str, contents: _ModuleRuleSet,
) -> list[BiddingRule]:
    if not contents.rules and not contents.signals and config.get("rules") != []:
        raise ValueError("A module must define at least one rule or public signal.")
    rule_ids = [rule.rule_id for rule in contents.rules]
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError(f"Module {module_id!r} defines duplicate rule IDs.")
    if "rule_order" in config:
        rule_order = config["rule_order"]
        if (
            not isinstance(rule_order, list)
            or any(not isinstance(rule_id, str) for rule_id in rule_order)
            or len(rule_order) != len(rule_ids)
            or set(rule_order) != set(rule_ids)
        ):
            raise ValueError(
                f"Module {module_id!r} rule_order must list every rule ID exactly once."
            )
        rules_by_id = {rule.rule_id: rule for rule in contents.rules}
        return [rules_by_id[rule_id] for rule_id in rule_order]
    return contents.rules


def _expand_module_auctions(config: Mapping[str, object], contents: _ModuleRuleSet) -> None:
    if "stolen_bid_after" in config:
        raw_stolen = config["stolen_bid_after"]
        expansions = (
            raw_stolen if isinstance(raw_stolen, list) and raw_stolen
            and isinstance(raw_stolen[0], list) else [raw_stolen]
        )
        for expansion in expansions:
            contents.rules, contents.signals = _expand_stolen_bid_auction(
                expansion, contents.rules, contents.signals,
            )
        contents.uses_prefixes = False
    if "index_exact_auctions" in config:
        if config["index_exact_auctions"] is not True:
            raise ValueError("index_exact_auctions must be true.")
        contents.prefixes.update(_index_exact_module_auctions(contents.rules, contents.signals))
        contents.uses_prefixes = True


def _index_exact_module_auctions(
    rules: Sequence[BiddingRule], signals: Sequence[PublicAuctionSignal],
) -> set[tuple[Call, ...]]:
    prefixes: set[tuple[Call, ...]] = set()
    for item in [*(rule.condition for rule in rules), *signals]:
        patterns = item.after_opening_calls_any or (
            (item.after_opening_calls,) if item.after_opening_calls is not None else ()
        )
        if item.opening_call is None or not patterns or any(
            (len(pattern) != 1 and len(pattern) < 3) or any(
                not isinstance(call, (Bid, PassCall, DoubleCall, RedoubleCall))
                for call in pattern[:3]
            )
            for pattern in patterns
        ):
            raise ValueError("index_exact_auctions requires exact opening and auction prefixes.")
        for pattern in patterns:
            prefixes.add((item.opening_call, *pattern[:3]))
    return prefixes


def _expand_stolen_bid_auction(
    config: object,
    rules: list[BiddingRule],
    signals: list[PublicAuctionSignal],
) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    if not isinstance(config, list) or len(config) != 2:
        raise ValueError("stolen_bid_after requires [opening, overcall].")
    opening, overcall = map(_parse_call, config)
    if not isinstance(opening, Bid) or not isinstance(overcall, Bid) or opening.order >= overcall.order:
        raise ValueError("stolen_bid_after requires an opening and a higher overcall.")
    source = (overcall, DoubleCall.DOUBLE, PassCall.PASS)
    advancer_calls = _stolen_bid_advancer_calls(overcall)

    def rebid_after(intended: Call, interference: Call) -> Call:
        if not isinstance(intended, Bid) or not isinstance(interference, Bid):
            return intended
        if intended == interference:
            return DoubleCall.DOUBLE
        return PassCall.PASS if intended.order < interference.order else intended

    def variants(
        pattern: tuple[AuctionPatternCall, ...], advancer: Call,
    ) -> tuple[AuctionPatternCall, ...] | None:
        if pattern[:len(source)] != source:
            return None
        suffix = pattern[len(source):]
        if suffix and isinstance(suffix[0], Bid):
            rebid = rebid_after(suffix[0], advancer)
            if rebid is PassCall.PASS:
                return None
            suffix = (rebid, *suffix[1:])
        return (overcall, DoubleCall.DOUBLE, advancer, *suffix)

    expanded_rules: list[BiddingRule] = []
    for rule in rules:
        expanded_rules.append(rule)
        condition = rule.condition
        if condition.opening_call not in (None, opening):
            continue
        patterns = condition.after_opening_calls_any or (condition.after_opening_calls or (),)
        groups: dict[tuple[tuple[Call, ...], tuple[tuple[Call, Call], ...], bool],
                     list[tuple[AuctionPatternCall, ...]]] = {}
        for pattern in patterns:
            if pattern == source and not (
                rule.evaluate_calls and rule.dealer_constraint_from_when
                or not rule.evaluate_calls and len(rule.preferred_calls) == 1
            ):
                raise ValueError("stolen_bid_after requires fixed or Dealer-constrained simulated rebids.")
            for advancer in advancer_calls:
                variant = variants(pattern, advancer)
                if variant is None:
                    continue
                preferred, mapping, hypothetical = (
                    rule.preferred_calls, rule.simulated_call_map, rule.simulate_hypothetical_contracts,
                )
                if pattern == source:
                    if rule.evaluate_calls:
                        intended_calls = dict(mapping)
                        translated = tuple(
                            (call, rebid_after(intended_calls.get(call, call), advancer))
                            for call in preferred
                        )
                        if any(call != mapped for call, mapped in translated):
                            mapping, hypothetical = translated, True
                    else:
                        preferred = tuple(rebid_after(call, advancer) for call in preferred)
                groups.setdefault((preferred, mapping, hypothetical), []).append(variant)
        for index, ((preferred, mapping, hypothetical), group) in enumerate(groups.items(), start=1):
            expanded_rules.append(replace(
                rule,
                rule_id=f"{rule.rule_id}-advancer-{index}",
                condition=replace(
                    condition, opening_call=opening, after_opening_calls=None,
                    after_opening_calls_any=tuple(group),
                ),
                preferred_calls=preferred, simulated_call_map=mapping,
                simulate_hypothetical_contracts=hypothetical,
            ))

    expanded_signals = list(signals)
    for signal in signals:
        if signal.opening_call not in (None, opening):
            continue
        groups: dict[Call | None, list[tuple[AuctionPatternCall, ...]]] = {}
        for pattern in signal.after_opening_calls_any or (signal.after_opening_calls,):
            for advancer in advancer_calls:
                variant = variants(pattern, advancer)
                if variant is None:
                    continue
                call = signal.call
                if call is not None and pattern == source:
                    call = rebid_after(call, advancer)
                    if call is PassCall.PASS:
                        continue
                groups.setdefault(call, []).append(variant)
        for call, group in groups.items():
            expanded_signals.append(replace(
                signal, opening_call=opening, after_opening_calls=(),
                after_opening_calls_any=tuple(group), call=call,
                stolen_bid=call is DoubleCall.DOUBLE and isinstance(signal.call, Bid),
            ))
    return expanded_rules, expanded_signals


def _stolen_bid_advancer_calls(overcall: Bid) -> tuple[Call, ...]:
    return (
        RedoubleCall.REDOUBLE,
        *(bid for level in range(overcall.level, 8) for suit in Denomination
          if (bid := Bid(level, suit)).order > overcall.order),
    )


def _fourth_seat_notrump(module: BiddingModule) -> BiddingModule:
    passed, doubled = PassCall.PASS, DoubleCall.DOUBLE
    nt = Denomination.NOTRUMP
    hearts, spades = Denomination.HEARTS, Denomination.SPADES
    opening, three_nt = Bid(1, nt), Bid(3, nt)
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    prefixes: set[tuple[Call, ...]] = set()
    overcalls = tuple(Bid(level, suit) for level in range(2, 8) for suit in _SUIT_ORDER)
    for request, major in ((Bid(2, Denomination.CLUBS), None), (Bid(2, Denomination.DIAMONDS), hearts),
                           (Bid(2, hearts), spades)):
        quiet = (passed, request, passed)
        normal_replies = tuple(rule for rule in module.rules if rule.condition.after_opening_calls == quiet)
        if not normal_replies or any(
            len(rule.preferred_calls) != 1 or not isinstance(rule.preferred_calls[0], Bid)
            or rule.evaluate_calls for rule in normal_replies
        ):
            raise ValueError(f"Cannot adapt the normal 1NT replies to {request}.")
        for overcall in overcalls:
            if overcall.order <= request.order:
                continue
            prefix = (passed, request, overcall)
            prefixes.add((opening, *prefix))
            for rule in normal_replies:
                reply = rule.preferred_calls[0]
                assert isinstance(reply, Bid)
                rules.append(replace(
                    rule, rule_id=f"{rule.rule_id}-over-{overcall}",
                    condition=replace(rule.condition, after_opening_calls=prefix),
                    preferred_calls=(reply if reply.order > overcall.order else passed,),
                ))
            blocked = (*prefix, passed, passed)
            base = RuleCondition(opening_call=opening, after_opening_calls=blocked)

            def add(condition: RuleCondition, *calls: Call, simulate: bool = False) -> None:
                rules.append(BiddingRule(
                    f"blocked-{request}-{overcall}-{len(rules)}", condition, calls,
                    evaluate_calls=simulate, dealer_constraint_from_when=simulate,
                    simulated_call_map=tuple((call, call) for call in calls) if simulate else (),
                ))

            def describe(call: Call, suit: Denomination, minimum: int, *, game_force: bool = False,
                         limited: bool = False, show_on_double: bool = False) -> None:
                signals.append(PublicAuctionSignal(
                    blocked, call, None, None, None,
                    AuctionStrength.GAME_FORCING if game_force else None, False,
                    opening_call=opening, suit_lengths=((suit, minimum, None),),
                    min_hcp=7 if limited else 9, max_hcp=8 if limited else None,
                    add_tags=frozenset({"limited_hand"}) if limited else frozenset(),
                    stolen_bid=show_on_double,
                ))

            strong = replace(base, min_hcp=9)
            if major is None:
                shown = tuple(suit for suit in (hearts, spades) if Bid(3, suit).order > overcall.order)
                unavailable = tuple(
                    suit for suit in (hearts, spades) if suit not in shown and suit is not overcall.denomination
                )
                for suit in shown:
                    other = spades if suit is hearts else hearts
                    add(replace(
                        strong, suit_lengths=((suit, 4, None),),
                        suit_length_comparisons=((suit, ">=" if suit is hearts else ">", other, 4, 0),)
                        if other in shown else (),
                    ), Bid(3, suit))
                    describe(Bid(3, suit), suit, 4, game_force=True)
                    reply = replace(base, after_opening_calls=(*blocked, Bid(3, suit), passed))
                    add(replace(reply, suit_lengths=((suit, 4, None),)), Bid(4, suit))
                    if suit is hearts:
                        add(replace(reply, suit_lengths=((spades, 4, None), (hearts, None, 3))), Bid(3, spades))
                    add(reply, three_nt)
                for suit in unavailable:
                    add(replace(strong, suit_lengths=((suit, 4, None),)), doubled)
                    describe(doubled, suit, 4, show_on_double=True)
                if unavailable:
                    double_reply = replace(base, after_opening_calls=(*blocked, doubled, passed))
                    for suit in unavailable:
                        if Bid(4, suit).order > overcall.order:
                            add(replace(double_reply, suit_lengths=((suit, 4, None),)), Bid(4, suit))
                    if three_nt.order > overcall.order:
                        add(double_reply, passed, three_nt, simulate=True)
                    else:
                        add(double_reply, passed)
            else:
                three, game = Bid(3, major), Bid(4, major)
                six = replace(base, suit_lengths=((major, 6, None),))
                invite = replace(six, min_hcp=7, max_hcp=8)
                if three.order > overcall.order:
                    add(invite, three, game, simulate=True)
                    add(replace(six, min_hcp=9), game)
                    describe(three, major, 6, limited=True)
                elif game.order > overcall.order:
                    add(replace(six, min_hcp=7), passed, game, simulate=True)
                else:
                    add(replace(six, min_hcp=7), passed)
                sides = tuple(
                    suit for suit in sorted(_SUIT_ORDER, key=lambda suit: (
                        suit not in (hearts, spades), Bid(3, suit).order,
                    )) if suit is not major and Bid(3, suit).order > overcall.order
                )
                for index, suit in enumerate(sides):
                    add(replace(
                        strong, suit_lengths=((major, None, 5), (suit, 4, None)),
                        suit_length_comparisons=tuple(
                            (suit, ">=" if index < other_index else ">", other, 4, 0)
                            for other_index, other in enumerate(sides) if other is not suit
                        ),
                    ), Bid(3, suit))
                    describe(Bid(3, suit), suit, 4, game_force=True)
            if three_nt.order > overcall.order:
                add(strong, three_nt)
            add(base, passed)
    _add_higher_fourth_seat_notrump_rules(module, rules, prefixes)
    return replace(
        module, module_id="fourth-seat-notrump", name="Fourth-seat interference after 1NT",
        rules=tuple(rules), public_signals=tuple(signals), activation_prefixes=frozenset(prefixes),
        uncontested_partner_opening=False, fourth_seat_notrump=True,
    )


def _add_higher_fourth_seat_notrump_rules(
    module: BiddingModule, rules: list[BiddingRule], prefixes: set[tuple[Call, ...]],
) -> None:
    passed = PassCall.PASS
    clubs, diamonds, nt = Denomination.CLUBS, Denomination.DIAMONDS, Denomination.NOTRUMP
    opening, three_nt = Bid(1, nt), Bid(3, nt)
    minor_transfers = {Bid(2, Denomination.SPADES): clubs, Bid(3, clubs): diamonds}
    invitations = {Bid(2, nt): (passed, three_nt), Bid(3, diamonds): (passed, three_nt, Bid(5, diamonds))}
    bids = tuple(
        bid for level in range(2, 8) for suit in Denomination
        if (bid := Bid(level, suit)).order >= Bid(2, Denomination.SPADES).order
    )
    for request in bids:
        quiet = (passed, request, passed)
        normal_replies = tuple(rule for rule in module.rules if rule.condition.after_opening_calls == quiet)
        for overcall in bids:
            if overcall.order <= request.order:
                continue
            prefix = (passed, request, overcall)
            prefixes.add((opening, *prefix))
            base = RuleCondition(opening_call=opening, after_opening_calls=prefix)
            stem = f"higher-{request}-over-{overcall}"
            if request in invitations:
                candidates = tuple(
                    call for call in invitations[request]
                    if not isinstance(call, Bid) or call.order > overcall.order
                )
                if len(candidates) > 1:
                    rules.append(BiddingRule(
                        f"{stem}-invitation", base, candidates, evaluate_calls=True, opposite_hcp_range=(8, 8),
                    ))
                else:
                    rules.append(BiddingRule(f"{stem}-pass", base, (passed,)))
                continue
            for rule in normal_replies:
                candidates = tuple(
                    call for call in rule.preferred_calls
                    if not isinstance(call, Bid) or call.order > overcall.order
                )
                if not candidates:
                    if request not in minor_transfers:
                        continue
                    candidates = (passed,)
                rules.append(replace(
                    rule, rule_id=f"{rule.rule_id}-over-{overcall}",
                    condition=replace(rule.condition, after_opening_calls=prefix),
                    preferred_calls=candidates,
                ))
            rules.append(BiddingRule(f"{stem}-pass", base, (passed,)))
            if request in minor_transfers:
                minor_game = Bid(5, minor_transfers[request])
                candidates = (passed, *(bid for bid in (three_nt, minor_game) if bid.order > overcall.order))
                rules.append(BiddingRule(
                    f"{stem}-minor-transfer-choice",
                    replace(base, after_opening_calls=(*prefix, passed, passed)),
                    candidates, evaluate_calls=len(candidates) > 1,
                ))


def _reopening_suit_overcalls() -> tuple[tuple[Bid, Bid], ...]:
    return tuple(
        (Bid(1, own), overcall)
        for own in _SUIT_ORDER
        for level in range(1, 4)
        for enemy in _SUIT_ORDER
        if enemy is not own and (overcall := Bid(level, enemy)).order > Bid(1, own).order
    )


def _one_level_opening_new_suit_rebids(opening: Bid) -> tuple[Bid, ...]:
    return tuple(sorted(
        (Bid(1 if Bid(1, suit).order > opening.order else 2, suit)
         for suit in _SUIT_ORDER if suit is not opening.denomination),
        key=lambda bid: bid.order,
    ))


def _opener_double_reopening_call(context: DecisionContext, rule_id: str) -> Call:
    opening = next(entry.call for entry in context.auction if isinstance(entry.call, Bid))
    suits = _one_level_opening_new_suit_rebids(opening)
    lengths: dict[Denomination, int] = dict(zip(_SUIT_ORDER, context.hand.shape, strict=True))
    candidates: tuple[Call, ...] = (
        *((PassCall.PASS,) if lengths[opening.denomination] >= 4 else ()),
        *(bid for bid in suits if lengths[bid.denomination] >= 4),
    )
    if not candidates:
        raise RuntimeError(f"Rule {rule_id!r} has no qualifying suit.")
    winner = StrengthSimulation.compare(context, rule_id, candidates)
    if winner is PassCall.PASS:
        return winner
    if (
        sum(length >= 3 for length in lengths.values()) >= 3
        and lengths[suits[-1].denomination] > min(lengths.values())
    ):
        return RedoubleCall.REDOUBLE
    return winner


def _opener_double_reopening_dealer_condition(
    context: _PublicRuleContext, observed_call: Call,
) -> DealerCallCondition:
    opening = next(entry.call for entry in context.auction if isinstance(entry.call, Bid))
    seat = _SEAT_NAMES[context.seat]
    lengths: dict[Denomination, str] = {suit: f"{_SUIT_NAMES[suit]}({seat})" for suit in _SUIT_ORDER}
    unbid = _one_level_opening_new_suit_rebids(opening)
    three_suits = " || ".join(
        "(" + " && ".join(f"{lengths[suit]} >= 3" for suit in group) + ")"
        for group in combinations(_SUIT_ORDER, 3)
    )
    highest = lengths[unbid[-1].denomination]
    not_shortest = " || ".join(
        f"{highest} > {lengths[suit]}" for suit in _SUIT_ORDER
        if suit is not unbid[-1].denomination
    )
    four_card_suit = " || ".join(f"{lengths[bid.denomination]} >= 4" for bid in unbid)
    redouble = f"({three_suits}) && ({not_shortest}) && ({four_card_suit})"
    if observed_call is RedoubleCall.REDOUBLE:
        return DealerCallCondition((redouble,), selects_call=True)
    if observed_call is PassCall.PASS:
        return DealerCallCondition((f"{lengths[opening.denomination]} >= 4",), selects_call=True)
    if observed_call in unbid:
        assert isinstance(observed_call, Bid)
        return DealerCallCondition(
            (f"{lengths[observed_call.denomination]} >= 4", f"!({redouble})"),
            selects_call=True,
        )
    return DealerCallCondition()


def _opener_reopening_rules() -> tuple[
    list[BiddingRule], list[PublicAuctionSignal], set[tuple[Call, ...]]
]:
    passed, doubled = PassCall.PASS, DoubleCall.DOUBLE
    rules: list[BiddingRule] = []
    prefixes: set[tuple[Call, ...]] = set()
    for own in _SUIT_ORDER:
        opening = Bid(1, own)
        bids = _one_level_opening_new_suit_rebids(opening)
        for suffix, prefix in (
            ("", (doubled, passed, passed)),
            ("-fourth-seat", (passed, passed, doubled)),
        ):
            prefixes.add((opening, *prefix))
            rules.append(BiddingRule(
                f"{opening}-double-reopen{suffix}",
                RuleCondition(opening_call=opening, after_opening_calls=prefix),
                (passed, RedoubleCall.REDOUBLE, *bids),
                opener_double_reopening=True,
            ))
    return rules, [], prefixes


@dataclass(frozen=True)
class _CompetitiveNewSuitAuction:
    opening: Bid
    prefix: tuple[Call, ...]
    own_suit: Denomination
    cue_suit: Denomination
    unbid_suits: tuple[Denomination, ...]
    response: Bid
    responder_min_hcp: int
    support_length: int
    known_minor_fit: bool = False
    major_rebids_game_forcing: bool = False


def _competitive_new_suit_rebids(
    config: object,
    *,
    minor_cue_raises: bool = False,
) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    source = "competitive_minor_cue_raises" if minor_cue_raises else "competitive_new_suit_rebids"
    if not isinstance(config, list) or not config:
        raise ValueError(f"{source} requires a non-empty array of auctions.")
    auctions = []
    nt = Denomination.NOTRUMP
    for row in config:
        if not isinstance(row, dict):
            raise ValueError(f"{source} entries must be tables.")
        keys = {"auction", "responder_min_hcp"}
        if minor_cue_raises and "major_rebids_game_forcing" in row:
            keys.add("major_rebids_game_forcing")
        _require_keys(row, keys, source)
        major_rebids_game_forcing = row.get("major_rebids_game_forcing", False)
        if not isinstance(major_rebids_game_forcing, bool):
            raise ValueError(f"{source} major_rebids_game_forcing must be a boolean.")
        raw_auction = row["auction"]
        if not isinstance(raw_auction, list) or len(raw_auction) != 3:
            raise ValueError(f"{source} requires [opening, overcall, response].")
        opening, overcall, response = map(_parse_call, raw_auction)
        if (
            not isinstance(opening, Bid) or not isinstance(overcall, Bid)
            or not isinstance(response, Bid)
            or opening.level != 1 or response.level != 2
            or not opening.order < overcall.order < response.order
        ):
            raise ValueError(f"{source} requires ascending suit bids.")
        responder_min = _parse_integer_condition(row, "responder_min_hcp", 0, 37)
        assert responder_min is not None
        own_suit, cue_suit, response_suit = (
            opening.denomination, overcall.denomination, response.denomination,
        )
        if minor_cue_raises:
            if (
                own_suit not in (Denomination.CLUBS, Denomination.DIAMONDS)
                or own_suit == cue_suit or cue_suit == nt
                or response_suit != cue_suit or overcall.level != 1
            ):
                raise ValueError(f"{source} requires a minor opening and a two-level cue raise.")
        elif len({own_suit, cue_suit, response_suit, nt}) != 4:
            raise ValueError(f"{source} requires three different suits.")
        unbid = tuple(suit for suit in _SUIT_ORDER if suit not in (own_suit, cue_suit, response_suit))
        auctions.append(_CompetitiveNewSuitAuction(
            opening, (overcall, response, PassCall.PASS), own_suit, cue_suit,
            unbid, response, responder_min, 3, known_minor_fit=minor_cue_raises,
            major_rebids_game_forcing=major_rebids_game_forcing,
        ))
    return _new_suit_rebid_rules(auctions)


def _overcaller_new_suit_rebids(module: BiddingModule) -> BiddingModule:
    auctions: dict[tuple[Bid, tuple[Call, ...]], _CompetitiveNewSuitAuction] = {}
    for signal in module.public_signals:
        advance = signal.call
        if (
            not signal.establishes_one_round_force or signal.establishes_fit is not None
            or not isinstance(advance, Bid) or advance.level > 2
            or signal.min_hcp is None
        ):
            continue
        length = next((
            minimum for suit, minimum, _ in signal.suit_lengths
            if suit is advance.denomination and minimum is not None
        ), 0)
        if length < 4:
            continue
        openings = (signal.opening_call,) if signal.opening_call is not None else tuple(
            Bid(1, suit) for suit in _SUIT_ORDER
        )
        patterns = signal.after_opening_calls_any or (signal.after_opening_calls,)
        for raw_pattern in patterns:
            pattern = tuple(call for call in raw_pattern if isinstance(call, (Bid, PassCall, DoubleCall)))
            if len(pattern) != len(raw_pattern):
                continue
            if len(pattern) == 2:
                overcall, interference = pattern
                opponents = (interference,)
            elif len(pattern) == 4 and pattern[0] is PassCall.PASS:
                _, first_response, overcall, interference = pattern
                opponents = (first_response, interference)
            else:
                continue
            if not isinstance(overcall, Bid) or overcall.denomination is Denomination.NOTRUMP:
                continue
            for opening in openings:
                enemy_suits = {
                    opening.denomination,
                    *(call.denomination for call in opponents if isinstance(call, Bid)),
                }
                if (
                    opening.order >= overcall.order or advance.order <= overcall.order
                    or advance.denomination in enemy_suits | {overcall.denomination, Denomination.NOTRUMP}
                    or any(isinstance(call, Bid) and call.order >= advance.order for call in opponents)
                ):
                    continue
                unbid = tuple(
                    suit for suit in _SUIT_ORDER
                    if suit not in enemy_suits | {overcall.denomination, advance.denomination}
                )
                prefix = (*pattern, advance, PassCall.PASS)
                key = (opening, prefix)
                existing = auctions.get(key)
                auctions[key] = _CompetitiveNewSuitAuction(
                    opening, prefix, overcall.denomination, opening.denomination, unbid, advance,
                    min(existing.responder_min_hcp, signal.min_hcp) if existing else signal.min_hcp,
                    max(existing.support_length, 8 - length) if existing else 8 - length,
                )
    if not auctions:
        raise ValueError(f"Module {module.module_id!r} has no natural forcing new-suit advances.")
    rules, signals = _new_suit_rebid_rules(
        list(auctions.values()),
        overcaller=True,
    )
    return replace(module, rules=(*module.rules, *rules), public_signals=(*module.public_signals, *signals))


def _new_suit_rebid_rules(
    auctions: Sequence[_CompetitiveNewSuitAuction],
    *,
    overcaller: bool = False,
) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    nt = Denomination.NOTRUMP
    majors = (Denomination.HEARTS, Denomination.SPADES)
    balanced = frozenset({(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)})
    passed = PassCall.PASS
    simple_raise_max = 12 if overcaller else 14
    for auction in auctions:
        opening, prefix, response = auction.opening, auction.prefix, auction.response
        own_suit, cue_suit = auction.own_suit, auction.cue_suit
        response_suit = own_suit if auction.known_minor_fit else response.denomination
        stem = "-".join(map(str, (opening, *prefix[:-1])))
        base = RuleCondition(opening_call=opening, after_opening_calls=prefix)

        def cheapest(suit: Denomination) -> Bid:
            bid = Bid(response.level, suit)
            return bid if bid.order > response.order else Bid(response.level + 1, suit)

        cheapest_nt = cheapest(nt)
        rebid = cheapest(own_suit)
        raise_bid = cheapest(response_suit)
        cue = cheapest(cue_suit)
        support = ((response_suit, auction.support_length, None),)

        def add(name: str, call: Bid, condition: RuleCondition) -> None:
            rules.append(BiddingRule(f"{stem}-{name}", condition, (call,)))

        def describe(
            call: Bid, *, minimum: int | None = None, maximum: int | None = None,
            lengths: tuple[tuple[Denomination, int | None, int | None], ...] = (),
            fit: bool = False, forcing: bool = False, gf: bool = False, limited: bool = False,
        ) -> None:
            signals.append(PublicAuctionSignal(
                prefix, call, None, response_suit if fit else None, None,
                AuctionStrength.GAME_FORCING if gf else None, False,
                opening_call=opening, min_hcp=minimum, max_hcp=maximum,
                suit_lengths=lengths, establishes_one_round_force=forcing,
                add_tags=frozenset({"limited_hand"}) if limited else frozenset(),
            ))

        if response_suit in majors:
            add("simple-raise", raise_bid, replace(base, max_hcp=simple_raise_max, suit_lengths=support))
            limited_raise = cue.order < raise_bid.order or raise_bid.level < 3
            describe(
                raise_bid, maximum=simple_raise_max if limited_raise else None,
                lengths=support, fit=True, limited=limited_raise,
            )
            strong_fit_min = simple_raise_max + 1
            strong_fit = replace(base, min_hcp=strong_fit_min, suit_lengths=support)
            game = Bid(4, response_suit)
            if cue.order < raise_bid.order:
                add("fit-cue", cue, strong_fit)
                describe(cue, minimum=strong_fit_min, lengths=support, fit=True, forcing=True)
                rules.append(BiddingRule(
                    f"{stem}-reply-to-fit-cue",
                    replace(base, after_opening_calls=(*prefix, cue, passed)),
                    (raise_bid, game), evaluate_calls=True,
                ))
            elif raise_bid.level == 3:
                rules.append(BiddingRule(
                    f"{stem}-strong-fit-game-choice", strong_fit, (raise_bid, game),
                    evaluate_calls=True, dealer_constraint_from_when=True,
                ))
                describe(game, minimum=strong_fit_min, lengths=support, fit=True)
            else:
                jump = Bid(raise_bid.level + 1, response_suit)
                add("jump-raise", jump, strong_fit)
                describe(jump, minimum=strong_fit_min, lengths=support, fit=True)

        nt_rebid = replace(
            base, shapes=balanced, stopper_suit=cue_suit, has_stopper=True,
        ) if auction.known_minor_fit else replace(base, shapes=balanced)
        add("minimum-notrump", cheapest_nt, replace(nt_rebid, min_hcp=12, max_hcp=14))
        describe(cheapest_nt, minimum=12, maximum=14)
        three_nt = Bid(3, nt)
        if not overcaller:
            add("strong-notrump", three_nt, replace(nt_rebid, min_hcp=18, max_hcp=19))
            if auction.known_minor_fit:
                describe(three_nt, minimum=18, maximum=19, gf=True)

        for unbid in sorted(auction.unbid_suits, key=lambda suit: (suit not in majors, cheapest(suit).order)):
            natural = cheapest(unbid)
            lengths = ((unbid, 4, None),)
            # For overcallers, an NT rebid unavailable on shape does not block a new suit.
            cheap = natural.order < min(rebid.order, raise_bid.order) and (
                overcaller or natural.order < cheapest_nt.order
            )
            unbalanced = replace(base, excluded_shapes=balanced, suit_lengths=lengths)
            if cheap and not (auction.major_rebids_game_forcing and unbid in majors):
                add(f"cheap-{unbid}", natural, unbalanced)
                describe(natural, lengths=lengths)
            elif unbid in majors:
                gf_min = 24 - auction.responder_min_hcp
                three_of_ours = min(Bid(3, own_suit).order, Bid(3, response_suit).order)
                minimum = (
                    15 if natural.order < three_of_ours and not auction.major_rebids_game_forcing
                    else gf_min
                )
                add(f"costly-{unbid}", natural, replace(unbalanced, min_hcp=minimum))
                describe(natural, minimum=minimum, lengths=lengths, gf=minimum >= gf_min)

        if not overcaller:
            add("minimum-opening-suit", rebid, replace(base, max_hcp=14))
            describe(rebid, maximum=14)
        if auction.known_minor_fit:
            add("strong-return-cue", cue, replace(base, min_hcp=15))
            describe(cue, minimum=15, fit=True, gf=True)
        elif response_suit not in majors and cue.order < raise_bid.order:
            minimum = simple_raise_max + 1
            add("strong-minor-raise", cue, replace(base, min_hcp=minimum, suit_lengths=support))
            describe(cue, minimum=minimum, lengths=support, fit=True, forcing=overcaller, gf=not overcaller)
            if overcaller:
                add(
                    "reply-to-minor-cue", raise_bid,
                    replace(base, after_opening_calls=(*prefix, cue, passed)),
                )
        if overcaller:
            add("repeat-overcall", rebid, base)
        elif not auction.known_minor_fit:
            add("extras-notrump", three_nt, replace(base, min_hcp=15))
            describe(three_nt, minimum=15)
    return rules, signals


def _mark_limited_major_raises(module: BiddingModule) -> BiddingModule:
    def mark(signal: PublicAuctionSignal) -> PublicAuctionSignal:
        raise_bid = signal.call
        if (
            not isinstance(raise_bid, Bid) or raise_bid.level != 3
            or raise_bid.denomination not in (Denomination.HEARTS, Denomination.SPADES)
            or signal.establishes_fit is not raise_bid.denomination
            or signal.max_hcp is None
            or (signal.min_hcp is None and "limited_hand" not in signal.add_tags)
            or signal.establishes_one_round_force or signal.establishes_invitation
            or signal.dealer_constraint_only or signal.sets_auction_strength is not None
            or signal.unpassed_responder is not None
        ):
            return signal
        return replace(
            signal, add_tags=signal.add_tags | {"limited_hand", "limited_major_raise"},
        )

    return replace(module, public_signals=tuple(map(mark, module.public_signals)))


def _advances_over_preempts(
    preempts: frozenset[Bid],
) -> tuple[list[BiddingRule], list[PublicAuctionSignal], set[tuple[Call, ...]]]:
    nt = Denomination.NOTRUMP
    majors = (Denomination.SPADES, Denomination.HEARTS)
    two_nt, three_nt = Bid(2, nt), Bid(3, nt)
    passed, doubled = PassCall.PASS, DoubleCall.DOUBLE
    bids = tuple(Bid(level, suit) for level in range(2, 8) for suit in Denomination)
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    prefixes: set[tuple[Call, ...]] = set()

    for opening in sorted(preempts, key=lambda call: call.order):
        opening_suit = opening.denomination
        for overcall in bids:
            trump = overcall.denomination
            if trump in (opening_suit, nt) or overcall.order > Bid(4, Denomination.DIAMONDS).order:
                continue
            game = Bid(4 if trump in majors else 5, trump)
            partscore = Bid(3 if trump in majors else 4, trump)
            cue = next((call for call in bids if (
                call.denomination == opening_suit and overcall.order < call.order < game.order
            )), None)
            fit = ((trump, 3, None),)
            no_fit = ((trump, None, 2),)
            two_level = overcall.level == 2
            minor = trump not in majors
            by_response_suit: dict[Denomination | None, list[tuple[Call, ...]]] = {}
            for response in (passed, *(call for call in bids if opening.order < call.order < overcall.order)):
                last = opening if response is passed else response
                assert isinstance(last, Bid)
                response_suit = response.denomination if isinstance(response, Bid) else None
                if (
                    overcall.order <= last.order or trump == response_suit
                    or Bid(overcall.level - 1, trump).order > last.order
                ):
                    continue
                fourth = (passed, response, overcall)
                prefixes.add((opening, *fourth))
                by_response_suit.setdefault(response_suit, []).append(fourth)
                if response is passed:
                    prefixes.add((opening, overcall))
                    by_response_suit[None].append((overcall,))

            for response_suit, starts in by_response_suit.items():
                stem = f"{opening}-{overcall}-{response_suit or 'no-response-suit'}"
                opponents = (passed, doubled, *(call for call in bids if call.order > overcall.order))
                cue_rebids: list[tuple[AuctionPatternCall, ...]] = []
                for opponent in opponents:
                    last_bid = opponent if isinstance(opponent, Bid) else overcall
                    opponents_suits = (opening_suit, response_suit, (
                        opponent.denomination if isinstance(opponent, Bid) else None
                    ))
                    patterns = tuple(start + (opponent,) for start in starts)

                    def add(
                        name: str, call: Call, *, minimum: int | None = None,
                        maximum: int | None = None,
                        lengths: tuple[tuple[Denomination, int | None, int | None], ...] = (),
                        stopper: bool = False, shows_fit: bool = False,
                        forcing: bool = False, gf: bool = False, signal_only: bool = False,
                    ) -> None:
                        rule_id = f"{stem}-{opponent}-{name}"
                        if not signal_only:
                            rules.append(BiddingRule(rule_id, RuleCondition(
                                opening_call=opening, after_opening_calls_any=patterns,
                                min_hcp=minimum, max_hcp=maximum, suit_lengths=lengths,
                                stopper_suit=opening_suit if stopper else None,
                                has_stopper=True if stopper else None,
                            ), (call,)))
                        if call is not passed:
                            signals.append(PublicAuctionSignal(
                                (), call, None, trump if shows_fit else None, None,
                                AuctionStrength.GAME_FORCING if gf else None, False,
                                opening_call=opening, after_opening_calls_any=patterns,
                                min_hcp=minimum, max_hcp=maximum, suit_lengths=lengths,
                                establishes_one_round_force=forcing,
                            ))

                    available_cue = cue if cue is not None and cue.order > last_bid.order else None
                    advances = tuple(
                        call for call in bids if call.level <= 3 and call.order > last_bid.order
                        and call.denomination not in (*opponents_suits, nt, trump)
                        and (call.level == 3 or call.denomination in majors)
                    )

                    def natural_suits() -> None:
                        for call in advances:
                            add(f"natural-{call}", call, minimum=8 if call.level == 2 else 12,
                                forcing=call.level == 2, gf=call.level == 3, lengths=(
                                ((call.denomination, 5, None),) if minor
                                else (*no_fit, (call.denomination, 5, None))
                            ))

                    if minor:
                        natural_suits()
                    if available_cue is not None and (minor or two_level):
                        add("strong-raise", available_cue, minimum=10, lengths=fit, shows_fit=True, forcing=True)
                        cue_rebids.extend(
                            (*pattern, available_cue, reply)
                            for pattern in patterns
                            for reply in (passed, doubled, AuctionPatternToken.ANY_BID)
                        )
                    if two_level and partscore.order > last_bid.order:
                        add("simple-raise", partscore, minimum=6, maximum=9, lengths=fit, shows_fit=True)
                    if not minor and not two_level and game.order > last_bid.order:
                        game_advance = available_cue or game
                        rules.append(BiddingRule(
                            f"{stem}-{opponent}-major-game-choice",
                            RuleCondition(opening_call=opening, after_opening_calls_any=patterns, suit_lengths=fit),
                            (partscore, game), evaluate_calls=True, simulate_hypothetical_contracts=True,
                            simulated_call_map=((partscore, passed), (game, game_advance)),
                        ))
                        add("major-game-signal", game_advance, minimum=10 if available_cue else None,
                            lengths=fit, shows_fit=True, gf=available_cue is not None, signal_only=True)
                    if not minor:
                        natural_suits()
                    if two_level and two_nt.order > last_bid.order:
                        add("natural-two-notrump", two_nt, minimum=10, maximum=11, lengths=no_fit, stopper=True)
                    if three_nt.order > last_bid.order:
                        add("natural-three-notrump", three_nt, minimum=13 if minor else 12, lengths=no_fit, gf=True)
                    other_majors = tuple(suit for suit in majors if suit not in (*opponents_suits, trump))
                    candidates = tuple(
                        call for call in (three_nt, game, *(Bid(4, suit) for suit in other_majors))
                        if call.order > last_bid.order
                    )
                    if candidates and (not two_level or available_cue is None or partscore.order <= last_bid.order):
                        rules.append(BiddingRule(
                            f"{stem}-{opponent}-competitive-games",
                            RuleCondition(
                                opening_call=opening, after_opening_calls_any=patterns,
                                min_hcp=(
                                    10 if two_level and partscore.order > last_bid.order
                                    else None
                                ),
                                suit_lengths=fit if two_level and partscore.order > last_bid.order else (),
                            ),
                            (passed, *candidates), evaluate_calls=True,
                            evaluate_suit_lengths=tuple((suit, 5, None) for suit in other_majors),
                        ))
                    add("pass", passed)

                if cue_rebids:
                    candidates = (three_nt, partscore, game) if minor else (partscore, game)
                    rules.append(BiddingRule(
                        f"{stem}-after-strong-cue",
                        RuleCondition(opening_call=opening, after_opening_calls_any=tuple(cue_rebids)),
                        candidates, evaluate_calls=True,
                    ))
                    rules.append(BiddingRule(
                        f"{stem}-after-blocked-strong-cue",
                        RuleCondition(
                            opening_call=opening,
                            after_opening_calls_any=tuple(
                                pattern for pattern in cue_rebids if pattern[-1] is AuctionPatternToken.ANY_BID
                            ),
                        ),
                        (passed,),
                    ))
    return rules, signals, prefixes


def _fourth_seat_advances(module: BiddingModule) -> BiddingModule:
    clubs, diamonds, hearts, spades, nt = (
        Denomination.CLUBS, Denomination.DIAMONDS, Denomination.HEARTS,
        Denomination.SPADES, Denomination.NOTRUMP,
    )
    bids = tuple(sorted(
        (Bid(level, suit) for level in range(1, 8) for suit in (*_SUIT_ORDER, nt)),
        key=lambda call: call.order,
    ))
    passed = PassCall.PASS
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    activation_prefixes: set[tuple[Call, ...]] = set()

    for opening_suit in (clubs, diamonds, hearts, spades):
        opening = Bid(1, opening_suit)
        responses = (passed, *(call for call in bids if call.level <= 2 and call.order > opening.order))
        for overcall in bids:
            suit = overcall.denomination
            if suit in (opening_suit, nt) or overcall.level > 2:
                continue
            major = suit in (hearts, spades)
            if overcall.level == 1:
                family = "advancing-1M-overcall" if major else "advancing-1C-1D-overcall"
            else:
                family = "advancing-1S-2H-overcall" if major else "advancing-2m-overcall"
            if family != module.module_id:
                continue

            for response in responses:
                last_bid = response if isinstance(response, Bid) else opening
                if overcall.order <= last_bid.order or (
                    overcall.level > 1 and Bid(overcall.level - 1, suit).order > last_bid.order
                ):
                    continue
                response_suit = response.denomination if isinstance(response, Bid) else None
                if response_suit == suit:
                    continue
                prefix = (passed, response)
                rule_prefix = f"{opening}-{response}-{overcall}-"
                activation_prefixes.add((opening, *prefix, overcall))
                if major and overcall.level == 2 and (opening, overcall) != (Bid(1, spades), Bid(2, hearts)):
                    extra_rules, extra_signals = _fourth_seat_two_level_major(
                        opening, response_suit, overcall, prefix, rule_prefix, bids,
                    )
                    rules.extend(extra_rules)
                    signals.extend(extra_signals)
                    continue

                higher_club_cue = opening_suit == clubs and overcall == Bid(2, diamonds)
                source_opening = Bid(1, spades) if higher_club_cue else opening
                source_cue = Bid(2, spades)
                club_cue = Bid(3, clubs)

                def mapped_call(call: Call, natural_spades: bool = False) -> Call:
                    return club_cue if higher_club_cue and not natural_spades and call == source_cue else call

                def project(patterns: Sequence[tuple[AuctionPatternCall, ...]]) -> tuple[
                    tuple[AuctionPatternCall, ...], ...
                ]:
                    # The added pair preserves partnership and turn order in every continuation.
                    result: list[tuple[AuctionPatternCall, ...]] = []
                    for pattern in patterns:
                        if len(pattern) < 2 or pattern[0] != overcall:
                            continue
                        opponent = pattern[1]
                        if higher_club_cue and isinstance(opponent, Bid) and opponent.order < club_cue.order:
                            continue
                        tail = tuple(
                            mapped_call(call) if isinstance(call, Bid) and i % 2 == 0 else call
                            for i, call in enumerate(pattern[2:])
                        )
                        opponents = (
                            (passed, Bid(2, hearts), Bid(2, spades), Bid(2, nt))
                            if higher_club_cue and opponent is passed else (opponent,)
                        )
                        result.extend(prefix + (overcall, call) + tail for call in opponents)
                    return tuple(result)

                def allowed(call: Call) -> bool:
                    return not isinstance(call, Bid) or (
                        call.denomination != response_suit
                        or call.denomination in (opening_suit, nt)
                    )

                if higher_club_cue:
                    for opponent in bids:
                        if opponent.order < Bid(3, diamonds).order:
                            continue
                        majors = tuple(
                            major for major in (hearts, spades)
                            if major not in (response_suit, opponent.denomination)
                        )
                        rules.append(BiddingRule(
                            rule_prefix + f"competitive-diamond-game-{opponent}",
                            RuleCondition(
                                opening_call=opening,
                                after_opening_calls=prefix + (overcall, opponent),
                            ),
                            (passed, Bid(5, diamonds), *(Bid(4, major) for major in majors)),
                            evaluate_calls=True,
                            evaluate_suit_lengths=tuple((major, 5, None) for major in majors),
                        ))

                spade_source = Bid(1, hearts)
                for rule in module.rules:
                    when = rule.condition
                    natural_spades = (
                        higher_club_cue and when.opening_call == spade_source
                        and rule.preferred_calls == (source_cue,)
                    )
                    if not natural_spades and when.opening_call not in (None, source_opening):
                        continue
                    patterns = project(
                        (when.after_opening_calls,) if when.after_opening_calls is not None
                        else when.after_opening_calls_any or (),
                    )
                    if not patterns:
                        continue
                    if higher_club_cue and rule.evaluate_calls and rule.preferred_calls[:2] == (
                        passed, Bid(5, diamonds),
                    ):
                        continue
                    candidates = tuple(
                        mapped_call(call, natural_spades) for call in rule.preferred_calls
                        if allowed(mapped_call(call, natural_spades))
                    )
                    if rule.preferred_calls and not candidates:
                        continue
                    rules.append(replace(
                        rule, rule_id=rule_prefix + rule.rule_id, preferred_calls=candidates,
                        condition=replace(
                            when, opening_call=opening, after_opening_calls=None,
                            after_opening_calls_any=patterns,
                            stopper_suit=opening_suit if higher_club_cue and when.stopper_suit else when.stopper_suit,
                        ),
                    ))
                for signal in module.public_signals:
                    natural_spades = (
                        higher_club_cue and signal.opening_call == spade_source
                        and signal.call == source_cue
                    )
                    if not natural_spades and signal.opening_call not in (None, source_opening):
                        continue
                    call = mapped_call(signal.call, natural_spades) if signal.call is not None else None
                    if call is not None and not allowed(call):
                        continue
                    patterns = project(
                        (signal.after_opening_calls,) if signal.after_opening_calls
                        else signal.after_opening_calls_any or (),
                    )
                    if patterns:
                        signals.append(replace(
                            signal, opening_call=opening, call=call,
                            after_opening_calls=(), after_opening_calls_any=patterns,
                        ))
    if not rules and not signals:
        raise ValueError(f"Module {module.module_id!r} does not support fourth-seat advances.")
    return replace(
        module, rules=tuple(rules), public_signals=tuple(signals),
        activation_prefixes=frozenset(activation_prefixes),
    )


def _fourth_seat_two_level_major(
    opening: Bid,
    response_suit: Denomination | None,
    overcall: Bid,
    prefix: tuple[Call, Call],
    rule_prefix: str,
    bids: Sequence[Bid],
) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    suit = overcall.denomination
    partscore, game = Bid(3, suit), Bid(4, suit)
    cue = Bid(3, opening.denomination)
    two_nt, three_nt = Bid(2, Denomination.NOTRUMP), Bid(3, Denomination.NOTRUMP)
    passed = PassCall.PASS
    quiet = (passed, DoubleCall.DOUBLE)
    competitive = tuple(call for call in bids if call.order >= two_nt.order)
    start = prefix + (overcall,)
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []

    def add(
        name: str, patterns: tuple[tuple[Call, ...], ...], call: Call,
        *, minimum: int | None = None, maximum: int | None = None,
        lengths: tuple[tuple[Denomination, int | None, int | None], ...] = (),
        fit: bool = False, forcing: bool = False, gf: bool = False,
    ) -> None:
        rules.append(BiddingRule(rule_prefix + name, RuleCondition(
            opening_call=opening, after_opening_calls_any=patterns,
            min_hcp=minimum, max_hcp=maximum, suit_lengths=lengths,
        ), (call,)))
        if call is not passed:
            signals.append(PublicAuctionSignal(
                (), call, None, suit if fit else None, None,
                AuctionStrength.GAME_FORCING if gf else None, False,
                opening_call=opening, after_opening_calls_any=patterns,
                min_hcp=minimum, max_hcp=maximum, suit_lengths=lengths,
                establishes_one_round_force=forcing,
            ))

    def compare(
        name: str, patterns: tuple[tuple[Call, ...], ...], low: Call, high: Call,
        *, show_fit: bool = False,
    ) -> None:
        if low is passed and high is passed:
            add(name, patterns, passed, lengths=((suit, 3, None),) if show_fit else ())
            return
        rules.append(BiddingRule(
            rule_prefix + name,
            RuleCondition(
                opening_call=opening, after_opening_calls_any=patterns,
                suit_lengths=((suit, 3, None),) if show_fit else (),
            ),
            (partscore, game), evaluate_calls=True, simulate_hypothetical_contracts=True,
            simulated_call_map=((partscore, low), (game, high)),
        ))
        if show_fit:
            for call in (low, high):
                if call is not passed:
                    signals.append(PublicAuctionSignal(
                        (), call, None, suit, None,
                        AuctionStrength.GAME_FORCING if call == cue else None, False,
                        opening_call=opening, after_opening_calls_any=patterns,
                        suit_lengths=((suit, 3, None),),
                    ))

    low_interference = (
        *quiet, *(call for call in bids if overcall.order < call.order < two_nt.order),
    )
    quiet_patterns = tuple(start + (call,) for call in low_interference)
    add("three-card-strong-raise", quiet_patterns, cue, minimum=10,
        lengths=((suit, 3, 3),), fit=True, forcing=True)
    add("four-card-strong-raise", quiet_patterns, two_nt, minimum=10,
        lengths=((suit, 4, None),), fit=True, forcing=True)
    add("simple-raise", quiet_patterns, partscore, minimum=6, maximum=9,
        lengths=((suit, 3, None),), fit=True)
    comparisons: dict[tuple[Call, Call], list[tuple[Call, ...]]] = {}
    for opponent in competitive:
        low = partscore if partscore.order > opponent.order else passed
        high = next((call for call in (cue, game) if call.order > opponent.order), passed)
        comparisons.setdefault((low, high), []).append(start + (opponent,))
    for (low, high), patterns in comparisons.items():
        compare(f"competitive-{low}-{high}", tuple(patterns), low, high, show_fit=True)
    no_fit = ((suit, None, 2),)
    for minor in (Denomination.CLUBS, Denomination.DIAMONDS):
        if minor in (opening.denomination, response_suit):
            continue
        call = Bid(3, minor)
        add(f"natural-{call}", quiet_patterns + tuple(
            start + (opponent,) for opponent in competitive if opponent.order < call.order
        ), call, minimum=12, lengths=(*no_fit, (minor, 5, None)), gf=True)
    add("natural-notrump", quiet_patterns + tuple(
        start + (opponent,) for opponent in competitive if opponent.order < three_nt.order
    ), three_nt, minimum=12, lengths=no_fit, gf=True)
    add("pass-without-advance", quiet_patterns + tuple(start + (call,) for call in competitive), passed)
    comparisons.clear()
    for raise_call in (cue, two_nt):
        for opponent in (*quiet, *(call for call in competitive if call.order > raise_call.order)):
            low = partscore if not isinstance(opponent, Bid) or partscore.order > opponent.order else passed
            high = game if not isinstance(opponent, Bid) or game.order > opponent.order else passed
            for initial in low_interference:
                comparisons.setdefault((low, high), []).append(
                    start + (initial, raise_call, opponent),
                )
    for (low, high), patterns in comparisons.items():
        compare(f"after-strong-raise-{low}-{high}", tuple(patterns), low, high)
    return rules, signals


def _has_relative_continuations(module: BiddingModule) -> bool:
    return (
        module.opponent_opening_calls is None
        and module.uncontested_partner_opening
        and not module.unpassed_responder
        and not module.allow_opening
        and all(
            rule.condition.opening_call is None and (
                rule.condition.after_opening_calls is not None
                or rule.condition.after_opening_calls_any is not None
            )
            for rule in module.rules
        )
        and all(signal.opening_call is None for signal in module.public_signals)
    )


def _prefix_module_auctions(
    module: BiddingModule,
    routes: Sequence[tuple[Bid | None, tuple[Call, ...]]],
    rule_id: Callable[[str, Bid | None, tuple[Call, ...]], str],
) -> BiddingModule:
    return replace(
        module,
        rules=tuple(
            replace(rule, rule_id=rule_id(rule.rule_id, opening, prefix), condition=replace(
                rule.condition,
                opening_call=opening,
                after_opening_calls=(
                    prefix + rule.condition.after_opening_calls
                    if rule.condition.after_opening_calls is not None else None
                ),
                after_opening_calls_any=(
                    tuple(prefix + calls for calls in rule.condition.after_opening_calls_any)
                    if rule.condition.after_opening_calls_any is not None else None
                ),
            ))
            for opening, prefix in routes for rule in module.rules
        ),
        public_signals=tuple(
            replace(
                signal,
                opening_call=opening,
                after_opening_calls=(
                    prefix + signal.after_opening_calls
                    if signal.after_opening_calls_any is None else signal.after_opening_calls
                ),
                after_opening_calls_any=(
                    tuple(prefix + calls for calls in signal.after_opening_calls_any)
                    if signal.after_opening_calls_any is not None else None
                ),
            )
            for opening, prefix in routes for signal in module.public_signals
        ),
    )


@dataclass(frozen=True)
class _ModuleReference:
    module_id: str
    version: str
    path: Path
    label: str
    owner: str
    strengths: Mapping[str, tuple[int | None, int | None] | None] | None
    declares_strengths: bool
    options: Mapping[str, object]

    @property
    def rule_id_prefix(self) -> str:
        prefix = self.options.get("rule_id_prefix", "")
        if not isinstance(prefix, str) or ("rule_id_prefix" in self.options and not prefix.strip()):
            raise ValueError(f"{self.label} rule_id_prefix must be a non-empty string.")
        return prefix


def _parse_module_reference(
    reference: object,
    owner_path: Path,
    label: str,
    *,
    system_reference: bool = False,
    strength_overrides: Mapping[str, tuple[int | None, int | None] | None] | None = None,
) -> _ModuleReference:
    if not isinstance(reference, dict):
        raise ValueError(f"{label} must be a table.")
    optional_keys = {
        "game_force_activation_strengths", "game_force_activation_after_game_openings",
        "enabled_auctions", "enabled_by_tags", "after_partner_limited_the_hand_auctions",
        "overcaller_new_suit_rebids", "mark_limited_major_raises", "fourth_seat_notrump",
    } if system_reference else {
        "strength_ranges", "after_opening_prefix", "after_reopening_notrump",
        "partner_opening_calls", "rule_hcp_ranges", "rule_id_prefix", "auction_remap",
        "exclude_rule_ids", "rule_call_overrides", "after_opponent_opening_overcall",
        "fourth_seat_advances", "also_after_jump_overcall", "rule_stopper_requirements",
    }
    _require_keys(reference, {"id", "version", "path"} | (optional_keys & reference.keys()), label)
    module_id = reference["id"]
    module_version = reference["version"]
    path_text = reference["path"]
    if (
        not isinstance(module_id, str)
        or not module_id.strip()
        or not isinstance(module_version, str)
        or not module_version.strip()
        or not isinstance(path_text, str)
        or not path_text.strip()
    ):
        raise ValueError(f"{label} is invalid.")
    module_path = Path(path_text)
    if not module_path.is_absolute():
        module_path = owner_path.parent / module_path
    declares_strengths = "strength_ranges" in reference
    if strength_overrides and declares_strengths:
        raise ValueError(f"{label} cannot override inherited strength ranges.")
    reference_strengths = (
        _parse_strength_ranges(reference["strength_ranges"])
        if declares_strengths else strength_overrides
    )
    return _ModuleReference(
        module_id, module_version, module_path, label, "System" if system_reference else "Module",
        reference_strengths, declares_strengths, reference,
    )


def _load_module_reference(
    reference: _ModuleReference, loading_paths: tuple[Path, ...],
) -> BiddingModule:
    module = _load_module(
        reference.path, loading_paths, reference.strengths,
        require_strength_overrides=reference.declares_strengths,
    )
    if module.module_id != reference.module_id:
        raise ValueError(
            f"{reference.owner} expected module {reference.module_id!r}, but {reference.path} "
            f"declares {module.module_id!r}."
        )
    if module.version != reference.version:
        raise ValueError(
            f"{reference.owner} pins {reference.module_id!r} at {reference.version}, but {reference.path} "
            f"contains version {module.version}."
        )

    options, label = reference.options, reference.label
    # Rule edits address source IDs, before routing and prefixing can rename them.
    rules = _edit_referenced_rules(module.rules, options, label)
    if rules is not module.rules:
        module = replace(module, rules=rules)
    if "auction_remap" in options:
        module = _remap_module_auction(
            module, options["auction_remap"], label,
            has_prefix_options="after_opening_prefix" in options or "partner_opening_calls" in options,
        )
    module = _adapt_referenced_auctions(module, options, label)
    module = _apply_reference_conventions(module, options, label)
    if prefix := reference.rule_id_prefix:
        module = replace(module, rules=tuple(
            replace(rule, rule_id=prefix + rule.rule_id) for rule in module.rules
        ))
    return _apply_reference_activation(module, options, label)


def _edit_referenced_rules(
    rules: tuple[BiddingRule, ...], options: Mapping[str, object], label: str,
) -> tuple[BiddingRule, ...]:
    for key, edit in (
        ("rule_hcp_ranges", _override_rule_hcp),
        ("exclude_rule_ids", _exclude_rules),
        ("rule_call_overrides", _override_rule_calls),
        ("rule_stopper_requirements", _require_rule_stoppers),
    ):
        if key in options:
            rules = edit(rules, options[key], label)
    return rules


def _override_rule_hcp(
    rules: tuple[BiddingRule, ...], value: object, label: str,
) -> tuple[BiddingRule, ...]:
    overrides = _parse_strength_ranges(value)
    if any(bounds is None for bounds in overrides.values()):
        raise ValueError(f"{label} cannot disable a rule HCP range.")
    rule_ranges = {name: bounds for name, bounds in overrides.items() if bounds is not None}
    unknown = set(overrides) - {rule.rule_id for rule in rules}
    if unknown:
        raise ValueError(f"{label} overrides unknown rules: {', '.join(sorted(unknown))}.")
    return tuple(
        replace(rule, condition=replace(
            rule.condition,
            min_hcp=rule_ranges[rule.rule_id][0],
            max_hcp=rule_ranges[rule.rule_id][1],
        )) if rule.rule_id in rule_ranges else rule
        for rule in rules
    )


def _exclude_rules(
    rules: tuple[BiddingRule, ...], value: object, label: str,
) -> tuple[BiddingRule, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{label} exclude_rule_ids must be an array of rule IDs.")
    excluded = set(value)
    if excluded - {rule.rule_id for rule in rules}:
        raise ValueError(f"{label} excludes unknown rules.")
    return tuple(rule for rule in rules if rule.rule_id not in excluded)


def _override_rule_calls(
    rules: tuple[BiddingRule, ...], value: object, label: str,
) -> tuple[BiddingRule, ...]:
    if not isinstance(value, dict) or set(value) - {rule.rule_id for rule in rules}:
        raise ValueError(f"{label} rule_call_overrides contains unknown rules.")
    if any(
        rule.rule_id in value
        and (len(rule.preferred_calls) != 1 or rule.evaluate_calls or rule.simulated_call_map)
        for rule in rules
    ):
        raise ValueError(f"{label} can only override a single direct rule call.")
    calls = {key: _parse_call(call) for key, call in value.items()}
    return tuple(
        replace(rule, preferred_calls=(calls[rule.rule_id],))
        if rule.rule_id in calls else rule for rule in rules
    )


def _require_rule_stoppers(
    rules: tuple[BiddingRule, ...], value: object, label: str,
) -> tuple[BiddingRule, ...]:
    if not isinstance(value, dict) or set(value) - {rule.rule_id for rule in rules}:
        raise ValueError(f"{label} rule_stopper_requirements contains unknown rules.")
    if any(not isinstance(suit, str) for suit in value.values()):
        raise ValueError(f"{label} rule_stopper_requirements must map rule IDs to suits.")
    stoppers = {rule_id: _parse_suit(suit, 0) for rule_id, suit in value.items()}
    return tuple(
        replace(rule, condition=replace(
            rule.condition,
            additional_stopper_suits=tuple(dict.fromkeys(
                (*rule.condition.additional_stopper_suits, stoppers[rule.rule_id])
            )),
        )) if rule.rule_id in stoppers else rule
        for rule in rules
    )


@dataclass(frozen=True)
class _AuctionRemap:
    opening: Bid
    target_opening: Bid
    source_calls: tuple[Call, ...]
    target_calls: tuple[Call, ...]
    include_descendants: bool
    include_unscoped: bool
    jumps_only: bool
    standing_bid: Bid
    previously_bid_suits: frozenset[Denomination]

    def matches_opening(self, opening: Bid | None) -> bool:
        return opening == self.opening or (self.include_unscoped and opening is None)

    def matches_prefix(self, calls: tuple[AuctionPatternCall, ...]) -> bool:
        if self.jumps_only:
            if (
                len(calls) < 3 or not isinstance(calls[2], Bid)
                or calls[2].denomination is Denomination.NOTRUMP
                or calls[2].denomination in self.previously_bid_suits
            ):
                return False
            jump = calls[2]
            cheapest = next(
                (Bid(level, jump.denomination) for level in range(1, 8)
                 if Bid(level, jump.denomination).order > self.standing_bid.order),
                None,
            )
            if cheapest is None or jump.level <= cheapest.level:
                return False
        prefix = calls[:len(self.source_calls)] if self.include_descendants else calls
        return _auction_call_pattern_matches(prefix, self.source_calls)

    def rewrite(self, calls: tuple[AuctionPatternCall, ...] | None) -> tuple[AuctionPatternCall, ...] | None:
        if calls is None or not self.matches_prefix(calls):
            return None
        return self.target_calls + calls[len(self.source_calls):]

    def rewrite_alternatives(
        self, patterns: tuple[tuple[AuctionPatternCall, ...], ...] | None,
    ) -> tuple[tuple[AuctionPatternCall, ...], ...] | None:
        return tuple(
            rewritten for calls in patterns or () if (rewritten := self.rewrite(calls)) is not None
        ) or None


def _parse_auction_remap(
    module: BiddingModule, remap: Mapping[str, object], label: str, *, has_prefix_options: bool,
) -> _AuctionRemap:
    opening = _parse_call(remap["opening_call"])
    if not isinstance(opening, Bid):
        raise ValueError(f"{label} auction_remap opening_call must be a bid.")
    target_opening = _parse_call(remap.get("target_opening_call", remap["opening_call"]))
    if not isinstance(target_opening, Bid):
        raise ValueError(f"{label} auction_remap target_opening_call must be a bid.")
    source, target = remap["from"], remap["to"]
    seats_error = f"{label} auction_remap requires nonempty call arrays with matching seats."
    if not isinstance(source, list) or not isinstance(target, list) or not source or not target:
        raise ValueError(seats_error)
    source_calls = tuple(_parse_call(call) for call in source)
    target_calls = tuple(_parse_call(call) for call in target)
    if target_opening == opening:
        valid_seats = (len(source_calls) - len(target_calls)) % 4 == 0
    else:
        offset = len(target_calls) - len(source_calls)
        valid_seats = (
            offset > 0 and offset % 4 == 3
            and target_calls[offset - 1] == opening
            and target_calls[offset:] == source_calls
            and module.partner_opening_calls is None
            and target_opening in _parse_partner_opening_calls(remap["partner_opening_calls"])
        )
    if not valid_seats:
        raise ValueError(seats_error)
    if (
        (module.partner_opening_calls is not None and opening not in module.partner_opening_calls)
        or module.opponent_opening_calls is not None
        or module.unpassed_responder or module.allow_opening or has_prefix_options
    ):
        raise ValueError(f"{label} cannot remap this module's auction.")
    include_descendants = remap.get("include_descendants", False) is True
    include_unscoped = remap.get("include_unscoped", False) is True
    jumps_only = remap.get("fourth_seat_jumps_only", False) is True
    if jumps_only and (len(source_calls) != 2 or len(target_calls) != 2 or not include_descendants):
        raise ValueError(f"{label} fourth_seat_jumps_only requires a two-call prefix and descendants.")
    standing_bid = max(
        (call for call in (target_opening, *target_calls) if isinstance(call, Bid)),
        key=lambda call: call.order,
    )
    previously_bid_suits = frozenset(
        call.denomination for call in (target_opening, *target_calls)
        if isinstance(call, Bid) and call.denomination is not Denomination.NOTRUMP
    )
    return _AuctionRemap(
        opening, target_opening, source_calls, target_calls, include_descendants,
        include_unscoped, jumps_only, standing_bid, previously_bid_suits,
    )


def _remap_module_auction(
    module: BiddingModule, value: object, label: str, *, has_prefix_options: bool,
) -> BiddingModule:
    required_fields = {"opening_call", "from", "to", "partner_opening_calls"}
    if (
        not isinstance(value, dict)
        or not required_fields <= set(value)
        or set(value) - required_fields - {
            "include_descendants", "exclude_signal_calls", "include_unscoped",
            "target_opening_call", "fourth_seat_jumps_only",
        }
        or not isinstance(value.get("include_descendants", False), bool)
        or not isinstance(value.get("include_unscoped", False), bool)
        or not isinstance(value.get("fourth_seat_jumps_only", False), bool)
    ):
        raise ValueError(f"{label} auction_remap has invalid fields.")
    remap = _parse_auction_remap(module, value, label, has_prefix_options=has_prefix_options)
    rules = _remap_auction_rules(module.rules, remap)
    excluded_signals = value.get("exclude_signal_calls", [])
    if not isinstance(excluded_signals, list):
        raise ValueError(f"{label} exclude_signal_calls must be an array.")
    signals = _remap_auction_signals(
        module.public_signals, remap, {_parse_call(call) for call in excluded_signals},
    )
    if not rules:
        raise ValueError(f"{label} auction_remap matches no rules.")
    partner_openings = _parse_partner_opening_calls(value["partner_opening_calls"])
    prefix_length = 3 if len(remap.target_calls) >= 3 else 1
    prefixes = (
        frozenset(((remap.target_opening, *remap.target_calls[:prefix_length]),))
        if module.activation_prefixes else frozenset()
    )
    return replace(
        module, partner_opening_calls=partner_openings, uncontested_partner_opening=False,
        activation_prefixes=prefixes, rules=rules, public_signals=signals,
    )


def _remap_auction_rules(
    rules: tuple[BiddingRule, ...], remap: _AuctionRemap,
) -> tuple[BiddingRule, ...]:
    offset = len(remap.target_calls) - len(remap.source_calls)
    result: list[BiddingRule] = []
    for rule in rules:
        condition = rule.condition
        if not remap.matches_opening(condition.opening_call):
            continue
        pattern = remap.rewrite(condition.after_opening_calls)
        alternatives = remap.rewrite_alternatives(condition.after_opening_calls_any)
        if pattern is None and alternatives is None:
            continue
        result.append(replace(
            rule,
            unbid_suit_opening_offset=(
                offset if remap.target_opening != remap.opening else rule.unbid_suit_opening_offset
            ),
            condition=replace(
                condition, opening_call=remap.target_opening,
                after_opening_calls=pattern, after_opening_calls_any=alternatives,
            ),
        ))
    return tuple(result)


def _remap_auction_signals(
    signals: tuple[PublicAuctionSignal, ...], remap: _AuctionRemap, excluded: set[Call],
) -> tuple[PublicAuctionSignal, ...]:
    result: list[PublicAuctionSignal] = []
    for signal in signals:
        if not remap.matches_opening(signal.opening_call) or signal.call in excluded:
            continue
        pattern = remap.rewrite(signal.after_opening_calls)
        alternatives = remap.rewrite_alternatives(signal.after_opening_calls_any)
        if pattern is None and alternatives is None:
            continue
        result.append(replace(
            signal, opening_call=remap.target_opening,
            after_opening_calls=pattern or (), after_opening_calls_any=alternatives,
        ))
    return tuple(result)


def _adapt_referenced_auctions(
    module: BiddingModule, reference: Mapping[str, object], label: str,
) -> BiddingModule:
    if ("after_opening_prefix" in reference) != ("partner_opening_calls" in reference):
        raise ValueError(f"{label} must provide both an auction prefix and partner openings.")
    if "after_opponent_opening_overcall" in reference:
        module = _adapt_module_to_overcalls(
            module, reference["after_opponent_opening_overcall"], label,
            conflicts="after_opening_prefix" in reference or "auction_remap" in reference,
        )
    reopening_nt = "after_reopening_notrump" in reference
    if "after_opening_prefix" in reference or reopening_nt:
        module = _adapt_module_to_opening_prefix(module, reference, label, reopening_nt=reopening_nt)
    return module


def _adapt_module_to_overcalls(
    module: BiddingModule, value: object, label: str, *, conflicts: bool,
) -> BiddingModule:
    openings: tuple[Bid | None, ...] = (None,)
    include_balancing = False
    if isinstance(value, dict):
        _require_keys(value, {"call", "opening_calls", "include_balancing"}, label)
        overcall = _parse_call(value["call"])
        specified_openings: tuple[Bid, ...] = tuple(sorted(
            _parse_partner_opening_calls(value["opening_calls"]), key=lambda bid: bid.order,
        ))
        openings = specified_openings
        include_balancing = value["include_balancing"]
        if not isinstance(include_balancing, bool):
            raise ValueError(f"{label} include_balancing must be a boolean.")
    else:
        overcall = _parse_call(value)
    if (
        not isinstance(overcall, Bid)
        or any(opening is not None and opening.order >= overcall.order for opening in openings)
        or module.partner_opening_calls != frozenset((overcall,))
        or not _has_relative_continuations(module)
        or conflicts
    ):
        raise ValueError(f"{label} cannot adapt this module to an overcall.")
    prefixes: tuple[tuple[Call, ...], ...] = ((overcall,),)
    if include_balancing:
        prefixes += ((PassCall.PASS, PassCall.PASS, overcall),)
    adapted = replace(
        module, partner_opening_calls=None, uncontested_partner_opening=False,
        activation_prefixes=frozenset(
            (opening, *prefix) for opening in openings if opening is not None for prefix in prefixes
        ),
    )
    return _prefix_module_auctions(
        adapted, tuple((opening, prefix) for opening in openings for prefix in prefixes),
        lambda rule_id, opening, prefix: (
            f"{rule_id}-over-{opening}{'-balancing' if len(prefix) > 1 else ''}"
            if opening is not None else rule_id
        ),
    )


def _adapt_module_to_opening_prefix(
    module: BiddingModule, reference: Mapping[str, object], label: str, *, reopening_nt: bool,
) -> BiddingModule:
    routes: tuple[tuple[Bid | None, tuple[Call, ...]], ...]
    if reopening_nt:
        if (
            reference["after_reopening_notrump"] is not True
            or "after_opening_prefix" in reference
            or module.partner_opening_calls not in (
                frozenset({Bid(1, Denomination.NOTRUMP)}),
                frozenset({Bid(2, Denomination.NOTRUMP)}),
            )
        ):
            raise ValueError(f"{label} after_reopening_notrump requires a 1NT or 2NT response module.")
        assert module.partner_opening_calls is not None
        nt = next(iter(module.partner_opening_calls))
        routes = tuple(
            (opening, (*prefix, nt))
            for opening, overcall in _reopening_suit_overcalls() if overcall.level == nt.level
            for prefix in (
                (overcall, PassCall.PASS, PassCall.PASS),
                (PassCall.PASS, PassCall.PASS, overcall),
            )
        )
        partner_openings = frozenset(Bid(1, suit) for suit in _SUIT_ORDER)
    else:
        raw_prefix = reference["after_opening_prefix"]
        if not isinstance(raw_prefix, list) or not raw_prefix or len(raw_prefix) % 2:
            raise ValueError(f"{label} auction prefix must contain complete call pairs.")
        prefix = tuple(_parse_call(call) for call in raw_prefix)
        if (
            any(prefix[index] is not PassCall.PASS for index in range(0, len(prefix), 2))
            or any(not isinstance(prefix[index], Bid) for index in range(1, len(prefix), 2))
            or module.partner_opening_calls != frozenset((prefix[-1],))
        ):
            raise ValueError(f"{label} cannot adapt this module to the auction prefix.")
        routes = ((None, prefix),)
        partner_openings = _parse_partner_opening_calls(reference["partner_opening_calls"])
    if not _has_relative_continuations(module):
        raise ValueError(f"{label} cannot adapt this module to the auction prefix.")
    adapted = replace(
        module, partner_opening_calls=partner_openings, uncontested_partner_opening=not reopening_nt,
        activation_prefixes=frozenset(
            (opening, *prefix[:3]) for opening, prefix in routes if opening is not None
        ) if reopening_nt else module.activation_prefixes,
    )
    return _prefix_module_auctions(
        adapted, routes,
        lambda rule_id, opening, prefix: (
            f"{opening}-{prefix[2]}-fourth-{rule_id}"
            if opening and prefix[0] is PassCall.PASS else
            f"{opening}-{prefix[0]}-{rule_id}" if opening else rule_id
        ),
    )


def _apply_reference_conventions(
    module: BiddingModule, reference: Mapping[str, object], label: str,
) -> BiddingModule:
    if "fourth_seat_advances" in reference:
        if reference["fourth_seat_advances"] is not True:
            raise ValueError(f"{label} fourth_seat_advances must be true.")
        module = _fourth_seat_advances(module)
    if "also_after_jump_overcall" in reference:
        if reference["also_after_jump_overcall"] is not True or module.module_id != "responding-to-preempts":
            raise ValueError(f"{label} also_after_jump_overcall requires the preempt response module.")
        module = replace(
            module,
            rules=tuple(
                replace(rule, condition=replace(rule.condition, also_after_jump_overcall=True))
                for rule in module.rules
            ),
            public_signals=tuple(
                replace(signal, also_after_jump_overcall=True) for signal in module.public_signals
            ),
        )
    if "mark_limited_major_raises" in reference:
        if reference["mark_limited_major_raises"] is not True:
            raise ValueError(f"{label} mark_limited_major_raises must be true.")
        module = _mark_limited_major_raises(module)
    if "fourth_seat_notrump" in reference:
        if reference["fourth_seat_notrump"] is not True or module.module_id != "1nt-system":
            raise ValueError(f"{label} fourth_seat_notrump requires the 1NT system module.")
        module = replace(module, fourth_seat_notrump=True)
    if "overcaller_new_suit_rebids" in reference:
        if reference["overcaller_new_suit_rebids"] is not True:
            raise ValueError(f"{label} overcaller_new_suit_rebids must be true.")
        module = _overcaller_new_suit_rebids(module)
    return module


def _apply_reference_activation(
    module: BiddingModule, reference: Mapping[str, object], label: str,
) -> BiddingModule:
    if "game_force_activation_strengths" in reference:
        module = replace(
            module,
            game_force_activation_strengths=_parse_auction_strength_set(
                reference["game_force_activation_strengths"], label,
            ),
        )
    if "game_force_activation_after_game_openings" in reference:
        module = replace(
            module,
            game_force_activation_after_game_openings=_parse_partner_opening_calls(
                reference["game_force_activation_after_game_openings"],
            ),
        )
    limited_auctions_key = "after_partner_limited_the_hand_auctions"
    if limited_auctions_key in reference:
        if module.module_id != "after-partner-limited-the-hand":
            raise ValueError(f"{label} {limited_auctions_key} is only valid for after-partner-limited-the-hand.")
        if "enabled_auctions" in reference:
            raise ValueError(f"{label} cannot specify both enabled_auctions and {limited_auctions_key}.")
    auctions_key = limited_auctions_key if limited_auctions_key in reference else "enabled_auctions"
    if auctions_key in reference:
        module = replace(
            module,
            enabled_auctions=_parse_enabled_auctions(reference[auctions_key], f"{label} {auctions_key}"),
        )
    if "enabled_by_tags" in reference:
        module = replace(
            module,
            enabled_by_tags=_parse_tag_requirements(reference["enabled_by_tags"], f"{label} enabled_by_tags"),
        )
    return module


def _parse_enabled_auctions(value: object, label: str) -> tuple[tuple[AuctionPatternCall, ...], ...]:
    if not isinstance(value, list) or any(not isinstance(auction, list) or not auction for auction in value):
        raise ValueError(f"{label} must be an array of non-empty call arrays.")
    auctions = tuple(tuple(_parse_auction_pattern_call(call) for call in auction) for auction in value)
    if any(not isinstance(auction[0], Bid) for auction in auctions):
        raise ValueError(f"{label} must start with an opening bid.")
    if len(set(auctions)) != len(auctions):
        raise ValueError(f"{label} cannot contain duplicates.")
    return auctions


def _load_composite_system(
    system_path: Path,
    config: dict[str, object],
) -> CompositeBiddingSystem:
    expected = {
        "schema_version",
        "kind",
        "id",
        "version",
        "name",
        "on_no_match",
        "modules",
    }
    _require_keys(config, expected, f"system file {system_path}")
    if config["schema_version"] != 1:
        raise ValueError("Modular systems must use schema_version 1.")
    system_id, version, name = _validate_metadata(config)
    raw_modules = config["modules"]
    if not isinstance(raw_modules, list):
        raise ValueError("System modules must be an array of tables.")

    modules: list[BiddingModule] = []
    fourth_seat_notrump: BiddingModule | None = None
    seen_ids: set[str] = set()
    for index, raw_reference in enumerate(raw_modules):
        reference = _parse_module_reference(
            raw_reference, system_path, f"System module reference {index}", system_reference=True,
        )
        module = _load_module_reference(reference, ())
        if module.module_id in seen_ids:
            raise ValueError(
                f"System includes module {module.module_id!r} more than once."
            )
        if module.fourth_seat_notrump:
            fourth_seat_notrump = _fourth_seat_notrump(module)
            module = replace(module, fourth_seat_notrump=False)
        modules.append(module)
        seen_ids.add(module.module_id)
    if fourth_seat_notrump is not None:
        modules.insert(0, fourth_seat_notrump)

    return CompositeBiddingSystem(
        system_id=system_id,
        version=version,
        name=name,
        modules=tuple(modules),
        fallback=_parse_fallback(config["on_no_match"]),
    )


def _load_legacy_system(
    system_path: Path,
    config: dict[str, object],
) -> CompositeBiddingSystem:
    schema_version = config.get("schema_version")
    out_of_book_mode = _out_of_book_mode(config)
    common_keys = {"schema_version", "id", "version", "name"}
    if schema_version == 2:
        common_keys.add("out_of_book")

    strategy = config.get("strategy")
    if strategy is not None:
        raise ValueError(f"Unsupported legacy system strategy: {strategy!r}.")

    expected = common_keys | {"rule"}
    if out_of_book_mode == "never":
        expected.add("default_call")
    _require_keys(config, expected, f"system file {system_path}")
    system_id, version, name = _validate_metadata(config)
    default_call = (
        config.get("default_call")
        if out_of_book_mode == "never"
        else None
    )
    if out_of_book_mode == "never" and default_call != PassCall.PASS.value:
        raise ValueError("The supported system's default_call must be PASS.")

    raw_rule = config["rule"]
    if not isinstance(raw_rule, dict):
        raise ValueError("System rule must be a TOML table.")
    _require_keys(
        raw_rule,
        {"id", "call", "min_hcp", "max_hcp", "balanced_shapes"},
        "system rule",
    )
    rule_id = raw_rule["id"]
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise ValueError("System rule id must be a non-empty string.")
    min_hcp, max_hcp = _parse_hcp_range(raw_rule["min_hcp"], raw_rule["max_hcp"])
    raw_shapes = raw_rule["balanced_shapes"]
    if not isinstance(raw_shapes, list) or not raw_shapes:
        raise ValueError("balanced_shapes must be a non-empty TOML array.")
    rule = BiddingRule(
        rule_id=rule_id,
        condition=RuleCondition(
            min_hcp=min_hcp,
            max_hcp=max_hcp,
            shapes=frozenset(_parse_shape(shape) for shape in raw_shapes),
        ),
        preferred_calls=(_parse_call(raw_rule["call"]),),
    )
    fallback = (
        OutOfBookDecision.OUT_OF_BOOK
        if out_of_book_mode == "when_no_rule_matches"
        else PassCall.PASS
    )
    return _legacy_system(system_id, version, name, (rule,), fallback)


def _legacy_system(
    system_id: str,
    version: str,
    name: str,
    rules: tuple[BiddingRule, ...],
    fallback: Call | OutOfBookDecision,
) -> CompositeBiddingSystem:
    module = BiddingModule(
        module_id=system_id,
        version=version,
        name=name,
        rules=rules,
    )
    return CompositeBiddingSystem(
        system_id=system_id,
        version=version,
        name=name,
        modules=(module,),
        fallback=fallback,
    )


def _parse_strength_simulation(value: object, index: int) -> StrengthSimulation:
    if isinstance(value, dict) and "restricted_game" in value:
        return _parse_conditional_strength_simulation(value, index)
    if not isinstance(value, dict) or set(value) != {
        "partscores", "games", "invitations", "fallback_invitation", "fit_requirements",
    }:
        raise ValueError(f"Module rule {index} strength_simulation has invalid fields.")

    def calls(key: str) -> tuple[Call, ...]:
        raw = value[key]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"Module rule {index} {key} must be a non-empty array.")
        parsed = tuple(_parse_call(call) for call in raw)
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"Module rule {index} {key} repeats a call.")
        return parsed

    partscores, games, invitations = (calls(key) for key in ("partscores", "games", "invitations"))
    fallback = _parse_call(value["fallback_invitation"])
    raw_requirements = value["fit_requirements"]
    if not isinstance(raw_requirements, dict) or not raw_requirements:
        raise ValueError(f"Module rule {index} fit_requirements must be a non-empty table.")
    requirements = tuple(
        (_parse_call(call), _parse_suit(suit, index))
        for call, suit in raw_requirements.items()
        if isinstance(suit, str)
    )
    if (
        len(requirements) != len(raw_requirements)
        or any(call not in (*partscores, *games, *invitations) for call, _ in requirements)
        or any(call not in dict(requirements) for call in invitations)
        or fallback in (*partscores, *games, *invitations)
        or not any(call not in dict(requirements) for call in partscores)
        or not any(call not in dict(requirements) for call in games)
    ):
        raise ValueError(f"Module rule {index} has incompatible strength_simulation calls.")
    return StrengthSimulation(partscores, games, invitations, fallback, requirements)


def _parse_conditional_strength_simulation(value: dict, index: int) -> StrengthSimulation:
    required = {
        "stopper_suits", "partscores", "games", "restricted_game",
        "restricted_game_when", "restricted_game_unconditional", "restricted_game_fallback",
        "invitations", "dealer_select_calls",
    }
    if set(value) != required:
        raise ValueError(f"Module rule {index} conditional strength_simulation has invalid fields.")

    def calls(raw: object, label: str) -> tuple[Call, ...]:
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{label} must be a non-empty array of calls.")
        result = tuple(_parse_call(call) for call in raw)
        if len(set(result)) != len(result):
            raise ValueError(f"{label} cannot repeat calls.")
        return result

    def candidates(raw: object, label: str) -> tuple[SimulationCandidate, ...]:
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{label} must be a non-empty array.")
        result = []
        for group in raw:
            if not isinstance(group, dict) or "options" not in group or set(group) - {
                "options", "legal_only", "requires_partscore",
            }:
                raise ValueError(f"Invalid candidate group in {label}.")
            options = group["options"]
            if not isinstance(options, list) or not options:
                raise ValueError(f"{label} candidate options must be a non-empty array.")
            parsed = []
            for option in options:
                if not isinstance(option, dict) or "call" not in option or set(option) - {"call", "when"}:
                    raise ValueError(f"Invalid candidate option in {label}.")
                parsed.append((
                    _parse_call(option["call"]),
                    _parse_condition(option["when"], index, {}) if "when" in option else RuleCondition(),
                ))
            if len({call for call, _ in parsed}) != len(parsed):
                raise ValueError(f"{label} candidate options cannot repeat calls.")
            legal_only = group.get("legal_only", False)
            if not isinstance(legal_only, bool):
                raise ValueError(f"{label} legal_only must be a boolean.")
            required_calls = (
                calls(group["requires_partscore"], f"{label} requires_partscore")
                if "requires_partscore" in group else ()
            )
            result.append(SimulationCandidate(tuple(parsed), legal_only, required_calls))
        return tuple(result)

    raw_suits = value["stopper_suits"]
    if not isinstance(raw_suits, list) or any(not isinstance(suit, str) for suit in raw_suits):
        raise ValueError("stopper_suits must be an array of suit names.")
    suits = tuple(_parse_suit(suit, index) for suit in raw_suits)
    if len(set(suits)) != len(suits):
        raise ValueError("stopper_suits cannot repeat suits.")
    unrestricted = value["restricted_game_unconditional"]
    if not isinstance(unrestricted, bool):
        raise ValueError("restricted_game_unconditional must be a boolean.")
    partscores = candidates(value["partscores"], "partscores")
    games = candidates(value["games"], "games")
    raw_invitations = value["invitations"]
    if not isinstance(raw_invitations, list):
        raise ValueError("invitations must be an array.")
    invitations = []
    for raw in raw_invitations:
        if not isinstance(raw, dict) or "calls" not in raw or set(raw) - {
            "calls", "when", "best_game", "requires_partscore", "require_stoppers",
        }:
            raise ValueError("Invalid simulation invitation.")
        require_stoppers = raw.get("require_stoppers", False)
        if not isinstance(require_stoppers, bool):
            raise ValueError("invitation require_stoppers must be a boolean.")
        invitations.append(SimulationInvitation(
            calls(raw["calls"], "invitation calls"),
            _parse_condition(raw["when"], index, {}) if "when" in raw else RuleCondition(),
            _parse_call(raw["best_game"]) if "best_game" in raw else None,
            calls(raw["requires_partscore"], "invitation requires_partscore")
            if "requires_partscore" in raw else (),
            require_stoppers,
        ))
    if any(group.requires_partscore for group in partscores):
        raise ValueError("partscores cannot require another partscore.")
    partscore_calls = {call for group in partscores for call, _ in group.options}
    game_calls = {call for group in games for call, _ in group.options}
    restricted_game = _parse_call(value["restricted_game"])
    if restricted_game not in game_calls:
        raise ValueError("restricted_game must be a configured game.")
    if any(set(group.requires_partscore) - partscore_calls for group in games):
        raise ValueError("candidate requires an unconfigured partscore.")
    if any(
        set(invitation.requires_partscore) - partscore_calls
        or (invitation.best_game is not None and invitation.best_game not in game_calls)
        for invitation in invitations
    ):
        raise ValueError("invitation references an unconfigured call.")
    fallback = _parse_call(value["restricted_game_fallback"])
    dealer_calls = calls(value["dealer_select_calls"], "dealer_select_calls")
    possible_calls = partscore_calls | game_calls | {fallback} | {
        call for invitation in invitations for call in invitation.calls
    }
    if set(dealer_calls) - possible_calls:
        raise ValueError("dealer_select_calls references an unconfigured call.")
    return StrengthSimulation(
        (), (), (), fallback, (),
        partscore_candidates=partscores,
        game_candidates=games,
        stopper_suits=suits,
        restricted_game=restricted_game,
        restricted_game_when=_parse_condition(value["restricted_game_when"], index, {}),
        restricted_game_unconditional=unrestricted,
        restricted_game_fallback=fallback,
        invitation_rules=tuple(invitations),
        dealer_select_calls=dealer_calls,
    )


def _parse_rule(
    value: object,
    index: int,
    strength_ranges: dict[str, tuple[int | None, int | None] | None],
) -> BiddingRule:
    if not isinstance(value, dict):
        raise ValueError(f"Module rule {index} must be a TOML table.")
    required = {"id", "when"}
    allowed = required | _VALUE_ACTION_KEYS | _BOOLEAN_ACTION_KEYS | {
        "additional_limited_calls",
        "game_force_extra_length",
        "maas_1m_2nt_continuation",
        "describe_limited_game",
        "competitive_pass_blast",
        "private_only",
        "preemptive_opening",
        "systemic_preempt_overcall",
        "opposite_hcp_range",
        "simulated_call_map",
        "evaluate_suit_lengths",
        "evaluate_unbid_suit_min_length",
        "invite_in_unbid_suits",
        "map_to_cheapest_legal",
        "simulate_partner_declarer",
        "simulate_hypothetical_contracts",
        "dealer_constraint_from_when",
        "allow_forcing_pass",
        "require_configured_simulation",
        "explanation",
    }
    missing = required - set(value)
    unknown = set(value) - allowed
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing keys: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown keys: {', '.join(sorted(unknown))}")
        raise ValueError(f"Invalid module rule {index} ({'; '.join(details)}).")
    jump_to_game_in_gf = value.get("jump_to_game_in_gf", False)
    if not isinstance(jump_to_game_in_gf, bool):
        raise ValueError(
            f"Module rule {index} jump_to_game_in_gf must be a boolean."
        )
    respond_to_one_round_force = value.get("respond_to_one_round_force", False)
    if not isinstance(respond_to_one_round_force, bool):
        raise ValueError(
            f"Module rule {index} respond_to_one_round_force must be a boolean."
        )
    show_extra_suit_length = value.get("show_extra_suit_length", False)
    if not isinstance(show_extra_suit_length, bool):
        raise ValueError(
            f"Module rule {index} show_extra_suit_length must be a boolean."
        )
    game_force_extra_length = value.get("game_force_extra_length", False)
    if not isinstance(game_force_extra_length, bool):
        raise ValueError(f"Module rule {index} game_force_extra_length must be a boolean.")
    maas_1m_2nt_continuation = value.get("maas_1m_2nt_continuation", False)
    if not isinstance(maas_1m_2nt_continuation, bool):
        raise ValueError(
            f"Module rule {index} maas_1m_2nt_continuation must be a boolean."
        )
    staged_simulation = value.get("staged_simulation")
    if staged_simulation is not None and not isinstance(staged_simulation, str):
        raise ValueError(f"Module rule {index} staged_simulation must name a simulation plan.")
    after_partner_limited = value.get("after_partner_limited", False)
    if not isinstance(after_partner_limited, bool):
        raise ValueError(f"Module rule {index} after_partner_limited must be a boolean.")
    describe_limited_game = value.get("describe_limited_game", False)
    if not isinstance(describe_limited_game, bool) or (describe_limited_game and not after_partner_limited):
        raise ValueError(f"Module rule {index} describe_limited_game requires after_partner_limited = true.")
    pass_blast_invite = value.get("pass_blast_invite", False)
    if not isinstance(pass_blast_invite, bool):
        raise ValueError(f"Module rule {index} pass_blast_invite must be a boolean.")
    competitive_pass_blast = value.get("competitive_pass_blast", False)
    if not isinstance(competitive_pass_blast, bool) or (
        competitive_pass_blast and not pass_blast_invite
    ):
        raise ValueError(
            f"Module rule {index} competitive_pass_blast requires pass_blast_invite."
        )
    xynt_major_simulation = value.get("xynt_major_simulation", False)
    private_only = value.get("private_only", False)
    if not isinstance(xynt_major_simulation, bool) or not isinstance(private_only, bool):
        raise ValueError(f"Module rule {index} private simulation flags must be booleans.")
    if xynt_major_simulation and not private_only:
        raise ValueError(f"Module rule {index} XYNT simulation must be private_only.")
    two_level_preempt_response = value.get("two_level_preempt_response", False)
    if not isinstance(two_level_preempt_response, bool):
        raise ValueError(f"Module rule {index} two_level_preempt_response must be a boolean.")
    if two_level_preempt_response and not private_only:
        raise ValueError(f"Module rule {index} preempt response simulation must be private_only.")
    preemptive_opening = value.get("preemptive_opening", False)
    systemic_preempt_overcall = value.get("systemic_preempt_overcall", False)
    if not isinstance(preemptive_opening, bool) or not isinstance(
        systemic_preempt_overcall, bool
    ):
        raise ValueError(
            f"Module rule {index} preemptive_opening and "
            "systemic_preempt_overcall must be booleans."
        )
    call_modes = (
        len(_VALUE_ACTION_KEYS & value.keys())
        + sum(value.get(key) is True for key in _BOOLEAN_ACTION_KEYS)
        + int(maas_1m_2nt_continuation)
    )
    if call_modes != 1:
        raise ValueError(
            f"Module rule {index} must define exactly one of call, try_calls, "
            "evaluate_calls, respond_to_one_round_force, jump_to_game_in_gf, or "
            "show_extra_suit_length, staged_simulation, after_partner_limited, "
            "pass_blast_invite, xynt_major_simulation, two_level_preempt_response, "
            "strength_simulation, or evaluate_expected_fit."
        )
    evaluate_calls = "evaluate_calls" in value
    dealer_constraint_from_when = value.get("dealer_constraint_from_when", False)
    if not isinstance(dealer_constraint_from_when, bool):
        raise ValueError(f"Module rule {index} dealer_constraint_from_when must be a boolean.")
    if dealer_constraint_from_when and not evaluate_calls:
        raise ValueError(
            f"Module rule {index} dealer_constraint_from_when requires evaluate_calls."
        )
    opposite_hcp_range = (
        _parse_opposite_hcp_range(value["opposite_hcp_range"], index)
        if "opposite_hcp_range" in value
        else None
    )
    if opposite_hcp_range is not None and not evaluate_calls:
        raise ValueError(
            f"Module rule {index} opposite_hcp_range requires evaluate_calls."
        )
    simulate_partner_declarer = value.get("simulate_partner_declarer", False)
    if not isinstance(simulate_partner_declarer, bool):
        raise ValueError(
            f"Module rule {index} simulate_partner_declarer must be a boolean."
        )
    if simulate_partner_declarer and (not evaluate_calls or opposite_hcp_range is not None):
        raise ValueError(
            f"Module rule {index} simulate_partner_declarer requires evaluate_calls "
            "without opposite_hcp_range."
        )

    rule_id = value["id"]
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise ValueError(f"Module rule {index} id must be a non-empty string.")
    raw_condition = value["when"]
    condition = _parse_condition(raw_condition, index, strength_ranges)
    if (
        two_level_preempt_response
        and condition.opening_call not in _preempt_response_policy().opening_partscores
    ):
        raise ValueError(f"Module rule {index} preempt responses require a configured weak-two opening.")
    if two_level_preempt_response:
        condition = replace(condition, two_level_preempt_response=True)
    if xynt_major_simulation:
        expected = {
            (PassCall.PASS, Bid(1, major), PassCall.PASS,
             Bid(1, Denomination.NOTRUMP), PassCall.PASS)
            for major in (Denomination.HEARTS, Denomination.SPADES)
        }
        configured = (
            (condition.after_opening_calls,) if condition.after_opening_calls is not None
            else condition.after_opening_calls_any or ()
        )
        if not configured or not set(configured) <= expected:
            raise ValueError(f"Module rule {index} XYNT simulation requires a 1M-1NT auction.")
    if (
        jump_to_game_in_gf
        and condition.auction_strength is not AuctionStrength.GAME_FORCING
    ):
        raise ValueError(
            f"Module rule {index} jump_to_game_in_gf requires "
            "auction_strength = 'game_forcing'."
        )
    if game_force_extra_length and (
        not show_extra_suit_length or condition.auction_strength is not AuctionStrength.GAME_FORCING
    ):
        raise ValueError(
            f"Module rule {index} game_force_extra_length requires "
            "show_extra_suit_length = true and auction_strength = 'game_forcing'."
        )
    if "additional_limited_calls" in value and not after_partner_limited:
        raise ValueError(
            f"Module rule {index} additional_limited_calls requires after_partner_limited."
        )
    if maas_1m_2nt_continuation and (
        condition.opening_call not in (
            Bid(1, Denomination.HEARTS),
            Bid(1, Denomination.SPADES),
        )
        or condition.after_opening_calls
        != (PassCall.PASS, Bid(2, Denomination.NOTRUMP), PassCall.PASS)
    ):
        raise ValueError(
            f"Module rule {index} maas_1m_2nt_continuation requires an "
            "uncontested 1M-PASS-2NT-PASS auction."
        )
    if maas_1m_2nt_continuation:
        staged_simulation = "maas-major-raise"
    if staged_simulation is not None:
        _compile_staged_simulation(staged_simulation).steps_for(condition.opening_call)
    if "additional_limited_calls" in value:
        raw_calls = value["additional_limited_calls"]
        if not isinstance(raw_calls, list) or not raw_calls:
            raise ValueError(
                f"Module rule {index} additional_limited_calls must be a non-empty array."
            )
        preferred_calls = tuple(_parse_call(call) for call in raw_calls)
        if len(set(preferred_calls)) != len(preferred_calls):
            raise ValueError(f"Module rule {index} has duplicate additional_limited_calls.")
    elif (
        jump_to_game_in_gf
        or respond_to_one_round_force
        or show_extra_suit_length
        or staged_simulation is not None
        or after_partner_limited
        or pass_blast_invite
        or xynt_major_simulation
        or two_level_preempt_response
        or "strength_simulation" in value
    ):
        preferred_calls = ()
    elif "call" in value:
        preferred_calls = (_parse_call(value["call"]),)
    elif evaluate_calls or "evaluate_expected_fit" in value:
        raw_calls = value["evaluate_calls" if evaluate_calls else "evaluate_expected_fit"]
        if not isinstance(raw_calls, list) or not raw_calls:
            raise ValueError(
                f"Module rule {index} evaluate_calls must be a non-empty array."
            )
        preferred_calls = tuple(_parse_call(call) for call in raw_calls)
        if len(set(preferred_calls)) != len(preferred_calls):
            raise ValueError(f"Module rule {index} has duplicate evaluate_calls.")
    else:
        raw_calls = value["try_calls"]
        if not isinstance(raw_calls, list) or not raw_calls:
            raise ValueError(f"Module rule {index} try_calls must be a non-empty array.")
        preferred_calls = tuple(_parse_call(call) for call in raw_calls)
        if len(set(preferred_calls)) != len(preferred_calls):
            raise ValueError(f"Module rule {index} has duplicate try_calls.")
    if preemptive_opening and (
        condition.no_contract_bid is not True
        or len(preferred_calls) != 1
        or not isinstance(preferred_calls[0], Bid)
        or condition.dealer_expression(Seat.NORTH) is None
    ):
        raise ValueError(
            f"Module rule {index} preemptive_opening requires a single contract "
            "call, no_contract_bid = true, and Dealer-expressible conditions."
        )
    if systemic_preempt_overcall and (
        condition.opponent_opening_calls is None
        or not preferred_calls
        or any(not isinstance(call, Bid) for call in preferred_calls)
    ):
        raise ValueError(
            f"Module rule {index} systemic_preempt_overcall requires opponent "
            "opening calls and one or more contract bids."
        )
    if (
        condition.balancing_one_level_min_hcp is not None
        and not (systemic_preempt_overcall or condition.suit_overcall_tiers)
    ):
        raise ValueError(
            f"Module rule {index} balancing_one_level_min_hcp requires a "
            "systemic preempt overcall or suit overcall tiers."
        )
    simulated_call_map: tuple[tuple[Call, Call], ...] = ()
    evaluate_suit_lengths = _parse_suit_lengths(value.get("evaluate_suit_lengths"), index)
    invite_in_unbid_suits = value.get("invite_in_unbid_suits", False)
    if type(invite_in_unbid_suits) is not bool or (
        invite_in_unbid_suits and value.get("evaluate_unbid_suit_min_length") != 4
    ):
        raise ValueError(f"Module rule {index} invite_in_unbid_suits requires a four-card unbid suit.")
    evaluate_unbid_suit_min_length = value.get("evaluate_unbid_suit_min_length")
    if evaluate_unbid_suit_min_length is not None:
        if (
            type(evaluate_unbid_suit_min_length) is not int
            or not 1 <= evaluate_unbid_suit_min_length <= 13
            or not evaluate_calls
            or (invite_in_unbid_suits and preferred_calls != (Bid(1, Denomination.NOTRUMP),))
            or (not invite_in_unbid_suits and any(
                call not in (PassCall.PASS, Bid(3, Denomination.NOTRUMP)) for call in preferred_calls
            ))
            or evaluate_suit_lengths
            or value.get("simulate_hypothetical_contracts", False)
            or value.get("map_to_cheapest_legal", False)
            or dealer_constraint_from_when
        ):
            raise ValueError(
                f"Module rule {index} evaluate_unbid_suit_min_length requires a length from 1 to 13 "
                "and compatible evaluate_calls, without other candidate modifiers."
            )
        preferred_calls += tuple(
            Bid(level, suit) for level in range(1 if invite_in_unbid_suits else 2, 6)
            for suit in _SUIT_ORDER
        )
    map_to_cheapest_legal = value.get("map_to_cheapest_legal", False)
    if not isinstance(map_to_cheapest_legal, bool):
        raise ValueError(f"Module rule {index} map_to_cheapest_legal must be a boolean.")
    if evaluate_suit_lengths and not evaluate_calls:
        raise ValueError(f"Module rule {index} evaluate_suit_lengths requires evaluate_calls.")
    if "simulated_call_map" in value:
        raw_map = value["simulated_call_map"]
        if not evaluate_calls or invite_in_unbid_suits or not isinstance(raw_map, dict) or not raw_map:
            raise ValueError(
                f"Module rule {index} simulated_call_map requires evaluate_calls "
                "and a non-empty table."
            )
        simulated_call_map = tuple(
            (_parse_call(source), _parse_call(target))
            for source, target in raw_map.items()
        )
        if (
            len({source for source, _ in simulated_call_map}) != len(simulated_call_map)
            or any(source not in preferred_calls for source, _ in simulated_call_map)
        ):
            raise ValueError(
                f"Module rule {index} simulated_call_map keys must be unique "
                "configured simulation calls."
            )
    if map_to_cheapest_legal and (
        not simulated_call_map or any(
            not isinstance(source, Bid) or not isinstance(target, Bid)
            or source.denomination is not target.denomination
            for source, target in simulated_call_map
        )
    ):
        raise ValueError(
            f"Module rule {index} map_to_cheapest_legal requires a same-strain bid map."
        )
    simulate_hypothetical_contracts = value.get("simulate_hypothetical_contracts", False)
    if not isinstance(simulate_hypothetical_contracts, bool):
        raise ValueError(f"Module rule {index} simulate_hypothetical_contracts must be a boolean.")
    if simulate_hypothetical_contracts and (
        not simulated_call_map
        or {source for source, _ in simulated_call_map} != set(preferred_calls)
        or any(not isinstance(call, Bid) for call in preferred_calls)
        or simulate_partner_declarer
        or opposite_hcp_range is not None
        or map_to_cheapest_legal
    ):
        raise ValueError(
            f"Module rule {index} simulate_hypothetical_contracts requires a fixed "
            "call mapping for every candidate contract and cannot use other simulation modes."
        )
    if condition.suit_opening_min_lengths:
        opening_suits = {
            call.denomination
            for call in preferred_calls
            if isinstance(call, Bid) and call.level == 1
        }
        configured_suits = {
            suit for suit, _ in condition.suit_opening_min_lengths
        }
        if (
            len(opening_suits) != len(preferred_calls)
            or opening_suits != configured_suits
        ):
            raise ValueError(
                f"Module rule {index} suit opening lengths must match its "
                "level-one suit try_calls."
            )
    explanation = value.get("explanation")
    if explanation is not None and not isinstance(explanation, str):
        raise ValueError(f"Module rule {index} explanation must be a string.")
    allow_forcing_pass = value.get("allow_forcing_pass", False)
    if not isinstance(allow_forcing_pass, bool) or (
        allow_forcing_pass and not (
            ("call" in value and preferred_calls == (PassCall.PASS,))
            or (
                evaluate_calls and PassCall.PASS in preferred_calls
                and all(source == target for source, target in simulated_call_map)
                and evaluate_unbid_suit_min_length is None
            )
        )
    ):
        raise ValueError(
            f"Module rule {index} allow_forcing_pass requires a fixed Pass call "
            "or a direct simulation including Pass."
        )
    require_configured_simulation = value.get("require_configured_simulation", False)
    if not isinstance(require_configured_simulation, bool) or (
        require_configured_simulation and not evaluate_calls
    ):
        raise ValueError(
            f"Module rule {index} require_configured_simulation requires evaluate_calls."
        )
    return BiddingRule(
        rule_id,
        condition,
        preferred_calls,
        explanation,
        evaluate_calls,
        jump_to_game_in_gf,
        respond_to_one_round_force,
        show_extra_suit_length,
        staged_simulation,
        opposite_hcp_range,
        simulated_call_map,
        simulate_partner_declarer,
        after_partner_limited,
        dealer_constraint_from_when,
        pass_blast_invite,
        xynt_major_simulation,
        private_only,
        preemptive_opening,
        systemic_preempt_overcall,
        evaluate_suit_lengths,
        map_to_cheapest_legal,
        two_level_preempt_response,
        simulate_hypothetical_contracts,
        game_force_extra_length,
        describe_limited_game,
        evaluate_unbid_suit_min_length=evaluate_unbid_suit_min_length,
        invite_in_unbid_suits=invite_in_unbid_suits,
        allow_forcing_pass=allow_forcing_pass,
        competitive_pass_blast=competitive_pass_blast,
        require_configured_simulation=require_configured_simulation,
        expected_fit_runout="evaluate_expected_fit" in value,
        strength_simulation=(
            _parse_strength_simulation(value["strength_simulation"], index)
            if "strength_simulation" in value else None
        ),
    )


def _parse_tags(value: object, label: str) -> frozenset[str]:
    if not isinstance(value, list) or not value or any(
        not isinstance(tag, str) or not tag or tag != tag.strip() for tag in value
    ):
        raise ValueError(f"{label} must be a non-empty array of non-empty tag strings.")
    if len(set(value)) != len(value):
        raise ValueError(f"{label} cannot repeat a tag.")
    return frozenset(value)


def _parse_tag_requirements(
    value: object, label: str,
) -> tuple[tuple[str, frozenset[str]], ...]:
    roles = {"self", "partner", "left_opponent", "right_opponent"}
    if not isinstance(value, dict) or not value or set(value) - roles:
        raise ValueError(f"{label} must map seat roles to tag arrays.")
    return tuple(
        (role, _parse_tags(tags, f"{label}.{role}")) for role, tags in value.items()
    )


def _parse_public_signals(
    value: object,
    strength_ranges: Mapping[str, tuple[int | None, int | None] | None],
) -> tuple[PublicAuctionSignal, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise ValueError("public_signals must be a non-empty array of tables.")

    signals: list[PublicAuctionSignal] = []
    allowed = {
        "after_opening_calls",
        "after_opening_calls_any",
        "after_opening_call_count",
        "opening_call",
        "unpassed_responder",
        "min_hcp",
        "max_hcp",
        "strength",
        "suit_lengths",
        "dealer_constraint_only",
        "call",
        "call_above",
        "establishes_fit",
        "rejects_fit",
        "sets_auction_strength",
        "establishes_game_force",
        "establishes_invitation",
        "establishes_one_round_force",
        "uncontested_continuation",
        "continuation_responder_passed",
        "add_tags",
        "remove_tags",
        "on_opening",
        "length_on_non_bid",
        "stopper_suits",
        "dealer_excludes",
        "balanced",
        "denies_balanced_stopped",
        "denies_all_stoppers",
        "selects_call",
    }
    for index, signal in enumerate(value):
        if not isinstance(signal, dict):
            raise ValueError(f"Public signal {index} must be a TOML table.")
        unknown = set(signal) - allowed
        if unknown:
            raise ValueError(
                f"Unknown fields in public signal {index}: "
                f"{', '.join(sorted(unknown))}."
            )
        if not any(
            key in signal
            for key in (
                "after_opening_calls",
                "after_opening_calls_any",
                "after_opening_call_count",
            )
        ):
            raise ValueError(
                f"Public signal {index} must define an auction pattern or call count."
            )
        unpassed_responder = signal.get("unpassed_responder")
        if (
            unpassed_responder is not None
            and not isinstance(unpassed_responder, bool)
        ):
            raise ValueError(
                f"Public signal {index} unpassed_responder must be a boolean."
            )
        after_opening_call_count = _parse_integer_condition(signal, "after_opening_call_count", 0, 318)
        if sum(
            key in signal
            for key in (
                "after_opening_calls",
                "after_opening_calls_any",
                "after_opening_call_count",
            )
        ) != 1:
            raise ValueError(
                "Public signals must define exactly one of exact calls, "
                "alternative patterns, or a call count."
            )
        raw_calls = signal.get("after_opening_calls", [])
        if not isinstance(raw_calls, list):
            raise ValueError(
                f"Public signal {index} after_opening_calls must be an array."
            )
        after_opening_calls = tuple(_parse_call(call) for call in raw_calls)
        after_opening_calls_any: tuple[
            tuple[AuctionPatternCall, ...], ...
        ] | None = None
        if "after_opening_calls_any" in signal:
            raw_alternatives = signal["after_opening_calls_any"]
            if (
                not isinstance(raw_alternatives, list)
                or not raw_alternatives
                or any(not isinstance(calls, list) or not calls for calls in raw_alternatives)
            ):
                raise ValueError(
                    f"Public signal {index} after_opening_calls_any must be a "
                    "non-empty array of non-empty call arrays."
                )
            after_opening_calls_any = tuple(
                tuple(_parse_auction_pattern_call(call) for call in calls)
                for calls in raw_alternatives
            )
        opening_call: Bid | None = None
        if "opening_call" in signal:
            parsed_opening_call = _parse_call(signal["opening_call"])
            if not isinstance(parsed_opening_call, Bid):
                raise ValueError(
                    f"Public signal {index} opening_call must be a contract bid."
                )
            opening_call = parsed_opening_call
        if ("call" in signal) == ("call_above" in signal):
            raise ValueError(
                f"Public signal {index} must define exactly one of call "
                "or call_above."
            )
        call: Call | None = None
        call_above: Bid | None = None
        if "call" in signal:
            call = _parse_call(signal["call"])
        else:
            parsed_call = _parse_call(signal["call_above"])
            if not isinstance(parsed_call, Bid):
                raise ValueError(
                    f"Public signal {index} call_above must be a contract bid."
                )
            call_above = parsed_call
        on_opening = signal.get("on_opening", False)
        if not isinstance(on_opening, bool):
            raise ValueError(f"Public signal {index} on_opening must be a boolean.")
        if on_opening and (
            after_opening_calls or after_opening_calls_any is not None
            or after_opening_call_count is not None or opening_call is not None
            or unpassed_responder is not None or not isinstance(call, Bid)
        ):
            raise ValueError(f"Public signal {index} on_opening requires a bid and empty after_opening_calls.")
        establishes_fit: Denomination | None = None
        if "establishes_fit" in signal:
            raw_fit = signal["establishes_fit"]
            if not isinstance(raw_fit, str):
                raise ValueError(
                    f"Public signal {index} establishes_fit must name a suit."
                )
            establishes_fit = _parse_suit(raw_fit, index)
        rejects_fit: Denomination | None = None
        if "rejects_fit" in signal:
            raw_rejected_fit = signal["rejects_fit"]
            if not isinstance(raw_rejected_fit, str):
                raise ValueError(
                    f"Public signal {index} rejects_fit must name a suit."
                )
            rejects_fit = _parse_suit(raw_rejected_fit, index)
        if establishes_fit is not None and rejects_fit is not None:
            raise ValueError(
                f"Public signal {index} cannot establish and reject the same fit."
            )
        sets_auction_strength = (
            _parse_auction_strength(
                signal["sets_auction_strength"],
                f"Public signal {index}",
            )
            if "sets_auction_strength" in signal
            else None
        )
        establishes_game_force = signal.get("establishes_game_force", False)
        if not isinstance(establishes_game_force, bool):
            raise ValueError(
                f"Public signal {index} establishes_game_force must be a boolean."
            )
        if establishes_game_force:
            if (
                sets_auction_strength is not None
                and sets_auction_strength is not AuctionStrength.GAME_FORCING
            ):
                raise ValueError(
                    f"Public signal {index} sets conflicting auction strengths."
                )
            sets_auction_strength = AuctionStrength.GAME_FORCING
        establishes_invitation = signal.get("establishes_invitation", False)
        if not isinstance(establishes_invitation, bool):
            raise ValueError(
                f"Public signal {index} establishes_invitation must be a boolean."
            )
        establishes_one_round_force = signal.get("establishes_one_round_force", False)
        if not isinstance(establishes_one_round_force, bool):
            raise ValueError(f"Public signal {index} establishes_one_round_force must be a boolean.")
        add_tags = _parse_tags(signal["add_tags"], f"Public signal {index} add_tags") if "add_tags" in signal else frozenset()
        remove_tags = _parse_tags(signal["remove_tags"], f"Public signal {index} remove_tags") if "remove_tags" in signal else frozenset()
        if add_tags & remove_tags:
            raise ValueError(f"Public signal {index} cannot add and remove the same tag.")
        uncontested_continuation = signal.get("uncontested_continuation", False)
        continuation_responder_passed = signal.get("continuation_responder_passed", False)
        if not isinstance(uncontested_continuation, bool) or not isinstance(continuation_responder_passed, bool):
            raise ValueError(f"Public signal {index} continuation flags must be booleans.")
        if uncontested_continuation and (
            opening_call is None
            or after_opening_calls_any is not None
            or after_opening_call_count is not None
            or not (
                after_opening_calls == (DoubleCall.DOUBLE,)
                or (
                    len(after_opening_calls) == 3
                    and after_opening_calls[0] is DoubleCall.DOUBLE
                    and isinstance(after_opening_calls[1], Bid)
                    and after_opening_calls[2] is PassCall.PASS
                )
            )
            or not isinstance(call, Bid)
        ):
            raise ValueError(f"Public signal {index} continuation requires an opening, double, and bid.")
        if continuation_responder_passed and (
            not uncontested_continuation or after_opening_calls != (DoubleCall.DOUBLE,)
        ):
            raise ValueError(f"Public signal {index} passed continuation requires an uncontested continuation.")
        min_hcp, max_hcp = _parse_hcp_range(
            signal.get("min_hcp"),
            signal.get("max_hcp"),
        )
        if "strength" in signal:
            strength = signal["strength"]
            if (
                not isinstance(strength, str)
                or strength not in strength_ranges
                or strength_ranges[strength] is None
                or "min_hcp" in signal
                or "max_hcp" in signal
            ):
                raise ValueError(
                    f"Public signal {index} strength must reference an enabled "
                    "strength range and cannot be combined with HCP bounds."
                )
            bounds = strength_ranges[strength]
            assert bounds is not None
            min_hcp, max_hcp = bounds
        suit_lengths = _parse_suit_lengths(signal.get("suit_lengths"), index)
        length_on_non_bid = signal.get("length_on_non_bid", False)
        if not isinstance(length_on_non_bid, bool):
            raise ValueError(f"Public signal {index} length_on_non_bid must be a boolean.")
        raw_stoppers = signal.get("stopper_suits", [])
        if not isinstance(raw_stoppers, list) or any(not isinstance(suit, str) for suit in raw_stoppers):
            raise ValueError(f"Public signal {index} stopper_suits must be an array of suits.")
        stopper_suits = tuple(_parse_suit(suit, index) for suit in raw_stoppers)
        if len(set(stopper_suits)) != len(stopper_suits):
            raise ValueError(f"Public signal {index} stopper_suits cannot repeat suits.")
        flags = {}
        for key in ("balanced", "denies_balanced_stopped", "denies_all_stoppers", "selects_call"):
            flags[key] = signal.get(key, False)
            if not isinstance(flags[key], bool):
                raise ValueError(f"Public signal {index} {key} must be a boolean.")
        if flags["denies_all_stoppers"] and not stopper_suits:
            raise ValueError(f"Public signal {index} denies_all_stoppers requires stopper_suits.")
        raw_excludes = signal.get("dealer_excludes", [])
        if not isinstance(raw_excludes, list):
            raise ValueError(f"Public signal {index} dealer_excludes must be an array of conditions.")
        dealer_excludes = tuple(
            _parse_condition(condition, index, dict(strength_ranges)) for condition in raw_excludes
        )
        if any(condition.dealer_expression(Seat.NORTH) is None for condition in dealer_excludes):
            raise ValueError(f"Public signal {index} dealer_excludes requires hand conditions.")
        dealer_constraint_only = signal.get("dealer_constraint_only", False)
        if not isinstance(dealer_constraint_only, bool):
            raise ValueError(
                f"Public signal {index} dealer_constraint_only must be a boolean."
            )
        if dealer_constraint_only and flags["selects_call"]:
            raise ValueError(f"Public signal {index} cannot select a call and only constrain Dealer.")
        if dealer_constraint_only and not (
            min_hcp is not None or max_hcp is not None or suit_lengths
        ):
            raise ValueError(
                f"Public signal {index} dealer_constraint_only requires "
                "a public hand constraint."
            )
        if (
            establishes_fit is None
            and rejects_fit is None
            and sets_auction_strength is None
            and not establishes_invitation
            and not establishes_one_round_force
            and not add_tags
            and not remove_tags
            and not uncontested_continuation
            and min_hcp is None
            and max_hcp is None
            and not suit_lengths
            and not stopper_suits
            and not flags["balanced"]
            and not flags["denies_balanced_stopped"]
            and not flags["selects_call"]
        ):
            raise ValueError(
                f"Public signal {index} must update a fit, auction strength, "
                "invitation, or public hand constraint."
            )
        if (
            (establishes_fit is not None or rejects_fit is not None)
            and call_above is not None
        ):
            raise ValueError(
                f"Public signal {index} cannot update a fit using call_above."
            )
        signals.append(
            PublicAuctionSignal(
                after_opening_calls,
                call,
                call_above,
                establishes_fit,
                rejects_fit,
                sets_auction_strength,
                establishes_invitation,
                opening_call,
                unpassed_responder,
                min_hcp,
                max_hcp,
                suit_lengths,
                dealer_constraint_only,
                establishes_one_round_force,
                uncontested_continuation,
                continuation_responder_passed,
                add_tags,
                remove_tags,
                on_opening,
                after_opening_call_count,
                after_opening_calls_any=after_opening_calls_any,
                length_on_non_bid=length_on_non_bid,
                stopper_suits=stopper_suits,
                dealer_excludes=dealer_excludes,
                balanced=flags["balanced"],
                denies_balanced_stopped=flags["denies_balanced_stopped"],
                denies_all_stoppers=flags["denies_all_stoppers"],
            )
        )
    return tuple(signals)


def _parse_condition(
    value: object,
    index: int,
    strength_ranges: dict[str, tuple[int | None, int | None] | None],
) -> RuleCondition:
    if not isinstance(value, dict):
        raise ValueError(f"Module rule {index} when must be a TOML table.")
    allowed = {
        "min_hcp",
        "max_hcp",
        "strengths",
        "min_rule_of_20",
        "shapes",
        "exclude_shapes",
        "passout_seat",
        "no_contract_bid",
        "opponent_opening_calls",
        "opponent_opening_position",
        "balancing_one_level_min_hcp",
        "suit",
        "min_suit_length",
        "max_suit_length",
        "min_suit_hcp",
        "max_suit_hcp",
        "has_ace_or_king",
        "min_top_three_honors",
        "max_outside_major_length",
        "longest_qualifying_suit_min_length",
        "longest_preempt_suit",
        "suit_tie_order",
        "suit_lengths",
        "suit_length_comparisons",
        "suit_quality_tiebreak",
        "suit_opening_min_lengths",
        "stopper_suit",
        "has_stopper",
        "stopper_strength",
        "additional_stopper_suits",
        "nonjump_new_suit_overcall",
        "suit_overcall_tiers",
        "after_opening_calls",
        "after_opening_calls_any",
        "after_opening_call_count",
        "opening_call",
        "unpassed_responder",
        "auction_strength",
        "game_force",
        "invitation",
        "pass_blast_invitation",
        "tags",
    }
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"Unknown conditions in module rule {index}: {', '.join(sorted(unknown))}."
        )
    if not value:
        raise ValueError(f"Module rule {index} must define at least one condition.")

    min_hcp: int | None = None
    max_hcp: int | None = None
    if "min_hcp" in value or "max_hcp" in value:
        min_hcp, max_hcp = _parse_hcp_range(
            value.get("min_hcp"),
            value.get("max_hcp"),
        )
    hcp_ranges = _parse_strength_references(
        value.get("strengths"),
        strength_ranges,
        index,
    )
    min_rule_of_20 = _parse_integer_condition(
        value,
        "min_rule_of_20",
        0,
        50,
    )

    shapes: frozenset[tuple[int, int, int, int]] | None = None
    if "shapes" in value:
        raw_shapes = value["shapes"]
        if not isinstance(raw_shapes, list) or not raw_shapes:
            raise ValueError(f"Module rule {index} shapes must be a non-empty array.")
        shapes = frozenset(_parse_shape(shape) for shape in raw_shapes)
    excluded_shapes: frozenset[tuple[int, int, int, int]] = frozenset()
    if "exclude_shapes" in value:
        raw_excluded_shapes = value["exclude_shapes"]
        if not isinstance(raw_excluded_shapes, list) or not raw_excluded_shapes:
            raise ValueError(
                f"Module rule {index} exclude_shapes must be a non-empty array."
            )
        excluded_shapes = frozenset(
            _parse_shape(shape) for shape in raw_excluded_shapes
        )
    if shapes is not None and shapes & excluded_shapes:
        raise ValueError(
            f"Module rule {index} shapes and exclude_shapes cannot overlap."
        )

    passout_seat = value.get("passout_seat")
    if passout_seat is not None and not isinstance(passout_seat, bool):
        raise ValueError(f"Module rule {index} passout_seat must be a boolean.")
    no_contract_bid = value.get("no_contract_bid")
    if no_contract_bid is not None and not isinstance(no_contract_bid, bool):
        raise ValueError(f"Module rule {index} no_contract_bid must be a boolean.")
    opponent_opening_calls = (
        _parse_opponent_opening_calls(value["opponent_opening_calls"])
        if "opponent_opening_calls" in value
        else None
    )
    opponent_opening_position = value.get("opponent_opening_position", "direct")
    if opponent_opening_position not in {"direct", "balancing", "any"}:
        raise ValueError(
            f"Module rule {index} opponent_opening_position must be direct, balancing, or any."
        )
    raw_suit = value.get("suit")
    suit: Denomination | None = None
    if raw_suit is not None:
        if not isinstance(raw_suit, str):
            raise ValueError(f"Module rule {index} suit must be a suit name.")
        suit = _parse_suit(raw_suit, index)
    has_ace_or_king = value.get("has_ace_or_king")
    if has_ace_or_king is not None and not isinstance(has_ace_or_king, bool):
        raise ValueError(f"Module rule {index} has_ace_or_king must be a boolean.")
    if has_ace_or_king is not None and suit is None:
        raise ValueError(f"Module rule {index} has_ace_or_king requires a suit.")
    longest_preempt_suit = value.get("longest_preempt_suit", False)
    if not isinstance(longest_preempt_suit, bool):
        raise ValueError(
            f"Module rule {index} longest_preempt_suit must be a boolean."
        )
    min_suit_length = _parse_integer_condition(value, "min_suit_length", 0, 13)
    max_suit_length = _parse_integer_condition(value, "max_suit_length", 0, 13)
    min_suit_hcp = _parse_integer_condition(value, "min_suit_hcp", 0, 10)
    max_suit_hcp = _parse_integer_condition(value, "max_suit_hcp", 0, 10)
    min_top_three_honors = _parse_integer_condition(value, "min_top_three_honors", 1, 3)
    max_outside_major_length = _parse_integer_condition(value, "max_outside_major_length", 0, 13)
    longest_qualifying_suit_min_length = _parse_integer_condition(
        value, "longest_qualifying_suit_min_length", 0, 13,
    )
    suit_tie_order: tuple[Denomination, ...] | None = None
    if "suit_tie_order" in value:
        raw_tie_order = value["suit_tie_order"]
        if not isinstance(raw_tie_order, list) or len(raw_tie_order) != 4:
            raise ValueError(
                f"Module rule {index} suit_tie_order must list all four suits."
            )
        suit_tie_order = tuple(
            _parse_suit(suit_name, index) for suit_name in raw_tie_order
        )
        if len(set(suit_tie_order)) != 4:
            raise ValueError(
                f"Module rule {index} suit_tie_order must not repeat a suit."
            )
    suit_lengths = _parse_suit_lengths(value.get("suit_lengths"), index)
    suit_length_comparisons = _parse_suit_length_comparisons(
        value.get("suit_length_comparisons"),
        index,
    )
    suit_quality_tiebreak = _parse_suit_quality_tiebreak(
        value.get("suit_quality_tiebreak"),
        index,
    )
    suit_opening_min_lengths = _parse_suit_opening_min_lengths(
        value.get("suit_opening_min_lengths"),
        index,
    )
    raw_stopper_suit = value.get("stopper_suit")
    stopper_suit: Denomination | None = None
    if raw_stopper_suit is not None:
        if not isinstance(raw_stopper_suit, str):
            raise ValueError(f"Module rule {index} stopper_suit must be a suit name.")
        stopper_suit = _parse_suit(raw_stopper_suit, index)
    has_stopper = value.get("has_stopper")
    if has_stopper is not None and not isinstance(has_stopper, bool):
        raise ValueError(f"Module rule {index} has_stopper must be a boolean.")
    if (stopper_suit is None) != (has_stopper is None):
        raise ValueError(
            f"Module rule {index} must define stopper_suit and has_stopper together."
        )
    raw_additional_stoppers = value.get("additional_stopper_suits", [])
    if not isinstance(raw_additional_stoppers, list) or any(
        not isinstance(suit, str) for suit in raw_additional_stoppers
    ):
        raise ValueError(f"Module rule {index} additional_stopper_suits must be an array of suits.")
    additional_stopper_suits = tuple(_parse_suit(suit, index) for suit in raw_additional_stoppers)
    if additional_stopper_suits and (
        stopper_suit is None or has_stopper is not True
        or stopper_suit in additional_stopper_suits
        or len(set(additional_stopper_suits)) != len(additional_stopper_suits)
    ):
        raise ValueError(f"Module rule {index} has invalid additional stopper suits.")
    stopper_strength = value.get("stopper_strength", "full")
    if stopper_strength not in ("full", "half") or (
        stopper_suit is None and "stopper_strength" in value
    ):
        raise ValueError(
            f"Module rule {index} stopper_strength must be full or half "
            "and requires stopper_suit."
        )
    nonjump_new_suit_overcall = value.get("nonjump_new_suit_overcall", False)
    if not isinstance(nonjump_new_suit_overcall, bool):
        raise ValueError(
            f"Module rule {index} nonjump_new_suit_overcall must be a boolean."
        )
    suit_overcall_tiers = _parse_suit_overcall_tiers(
        value.get("suit_overcall_tiers"),
        index,
    )
    after_opening_calls: tuple[Call, ...] | None = None
    after_opening_calls_any: tuple[tuple[AuctionPatternCall, ...], ...] | None = None
    if "after_opening_calls" in value and "after_opening_calls_any" in value:
        raise ValueError(
            f"Module rule {index} cannot combine after_opening_calls "
            "and after_opening_calls_any."
        )
    if "after_opening_calls" in value:
        raw_calls = value["after_opening_calls"]
        if not isinstance(raw_calls, list):
            raise ValueError(
                f"Module rule {index} after_opening_calls must be an array."
            )
        after_opening_calls = tuple(_parse_call(call) for call in raw_calls)
    if "after_opening_calls_any" in value:
        raw_alternatives = value["after_opening_calls_any"]
        if (
            not isinstance(raw_alternatives, list)
            or not raw_alternatives
            or any(not isinstance(calls, list) for calls in raw_alternatives)
        ):
            raise ValueError(
                f"Module rule {index} after_opening_calls_any must be a "
                "non-empty array of call arrays."
            )
        after_opening_calls_any = tuple(
            tuple(_parse_auction_pattern_call(call) for call in calls)
            for calls in raw_alternatives
        )
    opening_call: Bid | None = None
    if "opening_call" in value:
        parsed_opening_call = _parse_call(value["opening_call"])
        if not isinstance(parsed_opening_call, Bid):
            raise ValueError(
                f"Module rule {index} opening_call must be a contract bid."
            )
        opening_call = parsed_opening_call
    unpassed_responder = value.get("unpassed_responder")
    if (
        unpassed_responder is not None
        and not isinstance(unpassed_responder, bool)
    ):
        raise ValueError(
            f"Module rule {index} unpassed_responder must be a boolean."
        )
    if "auction_strength" in value and "game_force" in value:
        raise ValueError(
            f"Module rule {index} must not combine auction_strength and game_force."
        )
    auction_strength = (
        _parse_auction_strength(
            value["auction_strength"],
            f"Module rule {index}",
        )
        if "auction_strength" in value
        else None
    )
    if "game_force" in value:
        game_force = value["game_force"]
        if not isinstance(game_force, bool):
            raise ValueError(f"Module rule {index} game_force must be a boolean.")
        auction_strength = (
            AuctionStrength.GAME_FORCING
            if game_force
            else AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
        )
    invitation = value.get("invitation")
    if invitation is not None and not isinstance(invitation, bool):
        raise ValueError(f"Module rule {index} invitation must be a boolean.")
    pass_blast_invitation = value.get("pass_blast_invitation")
    if pass_blast_invitation is not None and not isinstance(pass_blast_invitation, bool):
        raise ValueError(f"Module rule {index} pass_blast_invitation must be a boolean.")
    required_tags: tuple[tuple[str, frozenset[str]], ...] = ()
    if "tags" in value:
        required_tags = _parse_tag_requirements(value["tags"], f"Module rule {index} tags")
    if suit_overcall_tiers and not nonjump_new_suit_overcall:
        raise ValueError(
            f"Module rule {index} suit_overcall_tiers require "
            "nonjump_new_suit_overcall = true."
        )
    if suit_overcall_tiers and suit_tie_order is None:
        raise ValueError(
            f"Module rule {index} suit_overcall_tiers require suit_tie_order."
        )
    if suit_opening_min_lengths and suit_tie_order is None:
        raise ValueError(
            f"Module rule {index} suit_opening_min_lengths require suit_tie_order."
        )
    if suit is None and any(item is not None for item in (
        min_suit_length, max_suit_length, min_suit_hcp, max_suit_hcp,
        min_top_three_honors, max_outside_major_length, longest_qualifying_suit_min_length,
    )):
        raise ValueError(f"Module rule {index} suit conditions require a suit.")
    if min_suit_length is not None and max_suit_length is not None and min_suit_length > max_suit_length:
        raise ValueError("min_suit_length cannot be greater than max_suit_length.")
    if min_suit_hcp is not None and max_suit_hcp is not None and min_suit_hcp > max_suit_hcp:
        raise ValueError("min_suit_hcp cannot be greater than max_suit_hcp.")
    if (
        longest_qualifying_suit_min_length is not None
        and (
            min_suit_hcp is None
            or max_outside_major_length is None
            or suit_tie_order is None
        )
    ):
        raise ValueError(
            "longest_qualifying_suit_min_length requires min_suit_hcp and "
            "max_outside_major_length and suit_tie_order."
        )
    if (
        suit_tie_order is not None
        and longest_qualifying_suit_min_length is None
        and not suit_overcall_tiers
        and not suit_opening_min_lengths
        and not longest_preempt_suit
    ):
        raise ValueError(
            "suit_tie_order requires a longest-suit or suit-overcall condition."
        )
    if longest_preempt_suit and (
        suit is None
        or suit_tie_order is None
        or min_suit_length is None
        or min_suit_length < 6
    ):
        raise ValueError(
            f"Module rule {index} longest_preempt_suit requires a suit, "
            "suit_tie_order, and min_suit_length of at least 6."
        )
    return RuleCondition(
        min_hcp=min_hcp,
        max_hcp=max_hcp,
        hcp_ranges=hcp_ranges,
        disabled_strengths="strengths" in value and not hcp_ranges,
        min_rule_of_20=min_rule_of_20,
        shapes=shapes,
        excluded_shapes=excluded_shapes,
        passout_seat=passout_seat,
        no_contract_bid=no_contract_bid,
        opponent_opening_calls=opponent_opening_calls,
        opponent_opening_position=opponent_opening_position,
        balancing_one_level_min_hcp=_parse_integer_condition(
            value, "balancing_one_level_min_hcp", 0, 37,
        ),
        suit=suit,
        has_ace_or_king=has_ace_or_king,
        suit_tie_order=suit_tie_order,
        longest_preempt_suit=longest_preempt_suit,
        suit_lengths=suit_lengths,
        suit_length_comparisons=suit_length_comparisons,
        suit_quality_tiebreak=suit_quality_tiebreak,
        suit_opening_min_lengths=suit_opening_min_lengths,
        stopper_suit=stopper_suit,
        has_stopper=has_stopper,
        stopper_strength=stopper_strength,
        additional_stopper_suits=additional_stopper_suits,
        nonjump_new_suit_overcall=nonjump_new_suit_overcall,
        suit_overcall_tiers=suit_overcall_tiers,
        after_opening_calls=after_opening_calls,
        after_opening_calls_any=after_opening_calls_any,
        opening_call=opening_call,
        unpassed_responder=unpassed_responder,
        auction_strength=auction_strength,
        invitation=invitation,
        pass_blast_invitation=pass_blast_invitation,
        required_tags=required_tags,
        after_opening_call_count=_parse_integer_condition(value, "after_opening_call_count", 0, 318),
        min_suit_length=min_suit_length,
        max_suit_length=max_suit_length,
        min_suit_hcp=min_suit_hcp,
        max_suit_hcp=max_suit_hcp,
        min_top_three_honors=min_top_three_honors,
        max_outside_major_length=max_outside_major_length,
        longest_qualifying_suit_min_length=longest_qualifying_suit_min_length,
    )


def _parse_auction_strength(value: object, source: str) -> AuctionStrength:
    if not isinstance(value, str):
        raise ValueError(
            f"{source} auction strength must be one of "
            f"{', '.join(strength.value for strength in AuctionStrength)}."
        )
    try:
        return AuctionStrength(value)
    except ValueError as error:
        raise ValueError(
            f"{source} auction strength must be one of "
            f"{', '.join(strength.value for strength in AuctionStrength)}."
        ) from error


def _parse_auction_strength_set(
    value: object,
    source: str,
) -> frozenset[AuctionStrength]:
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"{source} game_force_activation_strengths must be a non-empty array."
        )
    strengths = tuple(
        _parse_auction_strength(strength, source)
        for strength in value
    )
    if len(set(strengths)) != len(strengths):
        raise ValueError(
            f"{source} game_force_activation_strengths cannot repeat a strength."
        )
    return frozenset(strengths)


def _parse_opposite_hcp_range(value: object, index: int) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(
            not isinstance(points, int)
            or isinstance(points, bool)
            or not 0 <= points <= 37
            for points in value
        )
    ):
        raise ValueError(
            f"Module rule {index} opposite_hcp_range must be an inclusive "
            "two-integer range from 0 to 37."
        )
    minimum, maximum = value
    if minimum > maximum:
        raise ValueError(
            f"Module rule {index} opposite_hcp_range minimum exceeds maximum."
        )
    return minimum, maximum


def _parse_integer_condition(
    conditions: dict[str, object],
    name: str,
    minimum: int,
    maximum: int,
) -> int | None:
    value = conditions.get(name)
    if value is None:
        return None
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}.")
    return value


def _parse_suit(value: str, index: int) -> Denomination:
    suits = {
        "clubs": Denomination.CLUBS,
        "diamonds": Denomination.DIAMONDS,
        "hearts": Denomination.HEARTS,
        "spades": Denomination.SPADES,
    }
    try:
        return suits[value.lower()]
    except KeyError as error:
        raise ValueError(
            f"Module rule {index} suit must be clubs, diamonds, hearts, or spades."
        ) from error


def _parse_suit_lengths(
    value: object,
    index: int,
) -> tuple[tuple[Denomination, int | None, int | None], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Module rule {index} suit_lengths must be a non-empty table.")
    lengths: list[tuple[Denomination, int | None, int | None]] = []
    for suit_name, bounds in value.items():
        if not isinstance(suit_name, str) or not isinstance(bounds, dict):
            raise ValueError(
                f"Module rule {index} suit_lengths must map suit names to bounds."
            )
        suit = _parse_suit(suit_name, index)
        if set(bounds) - {"min", "max"} or not bounds:
            raise ValueError(
                f"Module rule {index} suit length bounds must use min and/or max."
            )
        minimum = _parse_integer_condition(bounds, "min", 0, 13)
        maximum = _parse_integer_condition(bounds, "max", 0, 13)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                f"Module rule {index} suit length minimum cannot exceed maximum."
            )
        lengths.append((suit, minimum, maximum))
    if len({suit for suit, _, _ in lengths}) != len(lengths):
        raise ValueError(f"Module rule {index} suit_lengths repeats a suit.")
    return tuple(lengths)


def _parse_suit_length_comparisons(
    value: object,
    index: int,
) -> tuple[tuple[Denomination, str, Denomination, int | None, int], ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Module rule {index} suit_length_comparisons must be a non-empty array."
        )
    comparisons: list[
        tuple[Denomination, str, Denomination, int | None, int]
    ] = []
    required = {"suit", "comparison", "other_suit"}
    allowed = required | {"other_min_length", "other_offset"}
    for comparison in value:
        if (
            not isinstance(comparison, dict)
            or required - set(comparison)
            or set(comparison) - allowed
        ):
            raise ValueError(
                f"Module rule {index} suit length comparison must define "
                "suit, comparison, and other_suit, with optional "
                "other_min_length and other_offset."
            )
        suit_name = comparison["suit"]
        relation = comparison["comparison"]
        other_suit_name = comparison["other_suit"]
        if not isinstance(suit_name, str) or not isinstance(other_suit_name, str):
            raise ValueError(
                f"Module rule {index} suit length comparison suit names "
                "must be strings."
            )
        if not isinstance(relation, str) or relation not in {">", ">=", "=="}:
            raise ValueError(
                f"Module rule {index} suit length comparison must use >, >=, or ==."
            )
        suit = _parse_suit(suit_name, index)
        other_suit = _parse_suit(other_suit_name, index)
        if suit is other_suit:
            raise ValueError(
                f"Module rule {index} cannot compare a suit with itself."
            )
        other_min_length = _parse_integer_condition(
            comparison,
            "other_min_length",
            0,
            13,
        )
        offset = _parse_integer_condition(comparison, "other_offset", -13, 13)
        comparisons.append((suit, relation, other_suit, other_min_length, offset if offset is not None else 0))
    if len(set(comparisons)) != len(comparisons):
        raise ValueError(
            f"Module rule {index} repeats a suit length comparison."
        )
    return tuple(comparisons)


def _parse_suit_quality_tiebreak(
    value: object,
    index: int,
) -> tuple[Denomination, Denomination, bool] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {
        "suit",
        "compared_to",
        "strict",
    }:
        raise ValueError(
            f"Module rule {index} suit_quality_tiebreak must define "
            "suit, compared_to, and strict."
        )
    preferred_suit_value = value["suit"]
    other_suit_value = value["compared_to"]
    strict = value["strict"]
    if not isinstance(preferred_suit_value, str) or not isinstance(
        other_suit_value,
        str,
    ):
        raise ValueError(
            f"Module rule {index} suit_quality_tiebreak suit names must be strings."
        )
    if not isinstance(strict, bool):
        raise ValueError(
            f"Module rule {index} suit_quality_tiebreak strict must be a boolean."
        )
    preferred_suit = _parse_suit(preferred_suit_value, index)
    other_suit = _parse_suit(other_suit_value, index)
    if preferred_suit is other_suit:
        raise ValueError(
            f"Module rule {index} suit_quality_tiebreak must compare different suits."
        )
    return preferred_suit, other_suit, strict


def _parse_suit_opening_min_lengths(
    value: object,
    index: int,
) -> tuple[tuple[Denomination, int], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict) or not value:
        raise ValueError(
            f"Module rule {index} suit_opening_min_lengths must be a non-empty table."
        )
    lengths: list[tuple[Denomination, int]] = []
    for suit_name, minimum in value.items():
        if not isinstance(suit_name, str):
            raise ValueError(
                f"Module rule {index} suit opening keys must be suit names."
            )
        suit = _parse_suit(suit_name, index)
        if (
            not isinstance(minimum, int)
            or isinstance(minimum, bool)
            or not 1 <= minimum <= 13
        ):
            raise ValueError(
                f"Module rule {index} suit opening minimum lengths must be "
                "integers from 1 to 13."
            )
        lengths.append((suit, minimum))
    return tuple(lengths)


def _parse_suit_overcall_tiers(
    value: object,
    index: int,
) -> tuple[tuple[int, int, int, int | None], ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Module rule {index} suit_overcall_tiers must be a non-empty array."
        )
    tiers: list[tuple[int, int, int, int | None]] = []
    for tier in value:
        required_keys = {"level", "min_hcp", "min_suit_length"}
        if (
            not isinstance(tier, dict)
            or not required_keys.issubset(tier)
            or set(tier) - required_keys - {"min_suit_hcp"}
        ):
            raise ValueError(
                f"Module rule {index} suit overcall tiers must define level, "
                "min_hcp, and min_suit_length, with optional min_suit_hcp."
            )
        level = _parse_integer_condition(tier, "level", 1, 7)
        minimum_hcp = _parse_integer_condition(tier, "min_hcp", 0, 37)
        minimum_length = _parse_integer_condition(tier, "min_suit_length", 0, 13)
        minimum_suit_hcp = _parse_integer_condition(tier, "min_suit_hcp", 0, 10)
        if level is None or minimum_hcp is None or minimum_length is None:
            raise ValueError(f"Module rule {index} has an incomplete suit overcall tier.")
        tiers.append((level, minimum_hcp, minimum_length, minimum_suit_hcp))
    return tuple(tiers)


def _parse_opponent_opening_calls(value: object) -> frozenset[Bid]:
    if not isinstance(value, list) or not value:
        raise ValueError("opponent_opening_calls must be a non-empty array.")
    calls = tuple(_parse_call(call) for call in value)
    if any(not isinstance(call, Bid) for call in calls):
        raise ValueError(
            "opponent_opening_calls must contain suit bids at the 1- to 5-level."
        )
    opening_calls = tuple(call for call in calls if isinstance(call, Bid))
    if any(
        call.level > 5 or call.denomination is Denomination.NOTRUMP
        for call in opening_calls
    ):
        raise ValueError(
            "opponent_opening_calls must contain suit bids at the 1- to 5-level."
        )
    if len(set(calls)) != len(calls):
        raise ValueError("opponent_opening_calls must not repeat a bid.")
    return frozenset(opening_calls)


def _call_matches_rule(
    context: _PublicRuleContext,
    call: Call,
    condition: RuleCondition,
) -> bool:
    if not condition.nonjump_new_suit_overcall:
        return True
    if (
        not isinstance(call, Bid)
        or not _is_nonjump_new_suit_overcall(context, call)
        or (condition.suit is not None and call.denomination is not condition.suit)
    ):
        return False
    return True


def _is_nonjump_new_suit_overcall(
    context: _PublicRuleContext,
    call: Bid,
) -> bool:
    if not context.auction:
        return False
    last_entry = context.auction[-1]
    if (
        not isinstance(last_entry.call, Bid)
        or last_entry.seat.next is not context.seat
        or _same_partnership(last_entry.seat, context.seat)
    ) and _balancing_opponent_opening(context) is None:
        return False
    if (
        call.denomination is Denomination.NOTRUMP
        or any(
            isinstance(entry.call, Bid)
            and entry.call.denomination is call.denomination
            for entry in context.auction
        )
    ):
        return False
    cheapest_in_suit = min(
        (
            legal_call
            for legal_call in context.legal_calls
            if isinstance(legal_call, Bid)
            and legal_call.denomination is call.denomination
        ),
        key=lambda legal_call: legal_call.order,
        default=None,
    )
    return cheapest_in_suit == call


def _systemic_preempt_opening_bid(context: _PublicRuleContext) -> Bid | None:
    opening_index = next(
        (
            index
            for index, entry in enumerate(context.auction)
            if entry.call is not PassCall.PASS
        ),
        None,
    )
    if opening_index is None:
        return None
    opening = context.auction[opening_index]
    if (
        not isinstance(opening.call, Bid)
        or opening.call.denomination is Denomination.NOTRUMP
        or opening.call.level not in (1, 2)
    ):
        return None

    calls_after_opening = context.auction[opening_index + 1 :]
    if len(calls_after_opening) == 0:
        expected_seat = opening.seat.next
    elif (
        len(calls_after_opening) == 2
        and all(entry.call is PassCall.PASS for entry in calls_after_opening)
    ):
        expected_seat = opening.seat.next.next.next
    elif (
        len(calls_after_opening) == 2
        and calls_after_opening[0].seat is opening.seat.next
        and calls_after_opening[0].call is PassCall.PASS
        and calls_after_opening[1].seat is opening.seat.next.next
        and isinstance(calls_after_opening[1].call, Bid)
    ):
        expected_seat = opening.seat.next.next.next
    else:
        return None
    return opening.call if context.seat is expected_seat else None


def _systemic_preempt_overcall_opening(
    context: _PublicRuleContext,
    condition: RuleCondition,
) -> Bid | None:
    opening = _systemic_preempt_opening_bid(context)
    if (
        opening is None
        or (
            condition.opponent_opening_calls is not None
            and opening not in condition.opponent_opening_calls
        )
    ):
        return None
    return opening


def _systemic_preempt_overcall_condition_matches(
    context: DecisionContext,
    condition: RuleCondition,
) -> bool:
    if _systemic_preempt_overcall_opening(context, condition) is None:
        return False
    return replace(condition, opponent_opening_calls=None).matches(context)


def _systemic_preempt_overcall_public_context_matches(
    context: _PublicRuleContext,
    condition: RuleCondition,
) -> bool:
    if _systemic_preempt_overcall_opening(context, condition) is None:
        return False
    return replace(
        condition, opponent_opening_calls=None,
    ).matches_public_context(context)


def _preempt_opening_context(context: _PublicRuleContext) -> _PublicRuleContext:
    opening_calls = frozenset(
        {
            PassCall.PASS,
            *(
                Bid(level, denomination)
                for level in range(1, 8)
                for denomination in Denomination
            ),
        }
    )
    observation = PublicAuctionObservation(
        auction=(),
        legal_calls=opening_calls,
        seat=context.seat,
        dealer=context.dealer,
        vulnerability=context.vulnerability,
    )
    if isinstance(context, DecisionContext):
        return DecisionContext(
            context.hand, observation.auction, observation.legal_calls,
            observation.seat, observation.dealer, observation.vulnerability,
        )
    return _PublicInferenceContext.from_observation(observation)


def _systemic_preemptive_opening_call(
    context: DecisionContext,
    modules: Sequence[BiddingModule],
) -> Bid | None:
    if _systemic_preempt_opening_bid(context) is None:
        return None
    opening_context = _preempt_opening_context(context)
    assert isinstance(opening_context, DecisionContext)
    for module in modules:
        decision = module.choose(opening_context)
        if decision is None:
            continue
        rule = next(rule for rule in module.rules if rule.rule_id == decision.rule_id)
        if rule.preemptive_opening and isinstance(decision.call, Bid):
            return decision.call
        return None
    return None


def _systemic_preemptive_opening_call_conditions(
    context: DecisionContext | _PublicInferenceContext,
    modules: Sequence[BiddingModule],
) -> tuple[tuple[Bid, str], ...]:
    if _systemic_preempt_opening_bid(context) is None:
        return ()
    opening_context = _preempt_opening_context(context)
    conditions: list[tuple[Bid, str]] = []
    preempt_calls = tuple(
        dict.fromkeys(
            rule.preferred_calls[0]
            for module in modules
            for rule in module.rules
            if rule.preemptive_opening
        )
    )
    preempt_calls = tuple(
        call
        for call in preempt_calls
        if isinstance(call, Bid) and _is_jump_new_suit_overcall(context, call)
    )
    for call in preempt_calls:
        opening_condition = _dealer_call_condition(
            modules,
            call,
            opening_context,
            call,
            "systemic preempt opening",
        )
        if not opening_condition.selects_call:
            continue
        if not opening_condition.expressions:
            raise RuntimeError(
                f"Preempt opening {call!s} has no Dealer constraint expression."
            )
        expression = " && ".join(opening_condition.expressions)
        conditions.append((call, expression))
    return tuple(conditions)


def _is_jump_new_suit_overcall(
    context: _PublicRuleContext,
    call: Bid,
) -> bool:
    if (
        call not in context.legal_calls
        or call.denomination is Denomination.NOTRUMP
        or any(
            isinstance(entry.call, Bid)
            and entry.call.denomination is call.denomination
            for entry in context.auction
        )
    ):
        return False
    cheapest_in_suit = min(
        (
            legal_call
            for legal_call in context.legal_calls
            if isinstance(legal_call, Bid)
            and legal_call.denomination is call.denomination
        ),
        key=lambda legal_call: legal_call.order,
        default=None,
    )
    return cheapest_in_suit is not None and call.order > cheapest_in_suit.order


def _context_for_observed_suit_call(
    context: _AuctionContext,
    call: Call,
) -> _AuctionContext | None:
    if not isinstance(call, Bid) or call.denomination is Denomination.NOTRUMP:
        return None
    standing = next(
        (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
        None,
    )
    if standing is None:
        return None
    legal_calls = frozenset(
        candidate
        for level in range(1, 8)
        if (candidate := Bid(level, call.denomination)).order > standing.order
    )
    return replace(context, legal_calls=legal_calls)


def _public_overcall_matches(
    context: _PublicRuleContext,
    rule: BiddingRule,
    call: Call,
) -> bool:
    if not rule.systemic_preempt_overcall and not rule.condition.nonjump_new_suit_overcall:
        return rule.condition.matches_public_context(context)
    observed_context = _context_for_observed_suit_call(context, call)
    if observed_context is None:
        return False
    if rule.systemic_preempt_overcall:
        return (
            _systemic_preempt_overcall_public_context_matches(context, rule.condition)
            and isinstance(call, Bid)
            and _is_jump_new_suit_overcall(observed_context, call)
        )
    return (
        rule.condition.matches_public_context(context)
        and _call_matches_rule(observed_context, call, rule.condition)
    )


def _systemic_preempt_public_sources(
    context: DecisionContext | _PublicInferenceContext,
    modules: Sequence[BiddingModule],
    call: Call,
) -> tuple[BiddingRule, ...]:
    opening_context = _preempt_opening_context(context)
    sources = []
    for module in modules:
        module_context = module._context_for_activation(opening_context)
        if not _matches_module_opening(module_context, module):
            continue
        sources.extend(
            rule for rule in module.rules
            if rule.preemptive_opening
            and call in rule.preferred_calls
            and rule.condition.matches_public_context(module_context)
        )
    return tuple(sources)


def _systemic_preempt_overcall_call(
    context: DecisionContext,
    preferred_calls: Sequence[Call],
) -> Bid | None:
    if _systemic_preempt_opening_bid(context) is None:
        return None
    call = context.systemic_preempt_call
    if (
        call is None
        or call not in preferred_calls
        or not _is_jump_new_suit_overcall(context, call)
    ):
        return None
    return call


def _systemic_preempt_overcall_dealer_condition(
    context: _PublicRuleContext,
    observed_call: Call,
    preferred_calls: Sequence[Call],
    minimum_hcp: int | None,
) -> DealerCallCondition:
    if _systemic_preempt_opening_bid(context) is None:
        return DealerCallCondition()
    preempt_calls = tuple(
        (call, expression)
        for call, expression in context.systemic_preempt_call_conditions
        if call in preferred_calls and _is_jump_new_suit_overcall(context, call)
    )
    if not preempt_calls:
        return DealerCallCondition()
    if minimum_hcp is not None:
        hcp = f"hcp({_SEAT_NAMES[context.seat]}) >= {minimum_hcp}"
        preempt_calls = tuple(
            (call, f"({hcp}) && ({expression})") for call, expression in preempt_calls
        )
    matching = tuple(
        expression for call, expression in preempt_calls if call == observed_call
    )
    if matching:
        return DealerCallCondition(
            ("(" + " || ".join(f"({expression})" for expression in matching) + ")",),
            selects_call=True,
        )
    active = " || ".join(f"({expression})" for _, expression in preempt_calls)
    return DealerCallCondition((f"!({active})",))


def _suit_overcall_qualifies(
    context: DecisionContext,
    call: Bid,
    condition: RuleCondition,
) -> bool:
    suit_index = _SUIT_ORDER.index(call.denomination)
    suit_length = context.hand.shape[suit_index]
    suit_hcp = context.hand.suit_hcp
    for level, minimum_hcp, minimum_length, minimum_suit_hcp in (
        condition.suit_overcall_tiers
    ):
        if (
            call.level != level
            or context.hand.hcp < minimum_hcp
            or suit_length < minimum_length
        ):
            continue
        if minimum_suit_hcp is None:
            return True
        if suit_hcp is None:
            raise ValueError(
                "This bidding rule requires per-suit HCP, which is unavailable "
                "in this hand profile."
            )
        if suit_hcp[suit_index] >= minimum_suit_hcp:
            return True
    return False


def _suit_overcall_dealer_expression(
    seat: Seat,
    call: Bid,
    condition: RuleCondition,
) -> str:
    seat_name = _SEAT_NAMES[seat]
    suit_name = _SUIT_NAMES[call.denomination]
    alternatives: list[str] = []
    for level, minimum_hcp, minimum_length, minimum_suit_hcp in (
        condition.suit_overcall_tiers
    ):
        if level != call.level:
            continue
        expression = (
            f"(hcp({seat_name}) >= {minimum_hcp}) && "
            f"({suit_name}({seat_name}) >= {minimum_length})"
        )
        if minimum_suit_hcp is not None:
            expression += (
                f" && (hcp({seat_name}, {suit_name}) >= {minimum_suit_hcp})"
            )
        alternatives.append(f"({expression})")
    return "(" + " || ".join(alternatives) + ")"


def _parse_strength_references(
    value: object,
    strength_ranges: dict[str, tuple[int | None, int | None] | None],
    index: int,
) -> tuple[tuple[int | None, int | None], ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise ValueError(f"Module rule {index} strengths must be a non-empty array.")
    if any(
        not isinstance(name, str) or name not in strength_ranges
        for name in value
    ):
        raise ValueError(
            f"Module rule {index} strengths must reference ranges declared "
            "in strength_ranges."
        )
    if len(set(value)) != len(value):
        raise ValueError(f"Module rule {index} strengths must not repeat a range.")
    return tuple(
        bounds for name in value if (bounds := strength_ranges[name]) is not None
    )


def _parse_strength_ranges(
    value: object,
) -> dict[str, tuple[int | None, int | None] | None]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not value:
        raise ValueError("strength_ranges must be a non-empty table.")
    ranges: dict[str, tuple[int | None, int | None] | None] = {}
    for name, bounds in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Strength range names must be non-empty strings.")
        if isinstance(bounds, dict) and set(bounds) == {"disabled"} and bounds["disabled"] is True:
            ranges[name] = None
            continue
        if (
            not isinstance(bounds, dict)
            or not bounds
            or set(bounds) - {"min_hcp", "max_hcp"}
        ):
            raise ValueError(
                f"Strength range {name!r} must define min_hcp and/or max_hcp."
            )
        hcp_range = _parse_hcp_range(
            bounds.get("min_hcp"),
            bounds.get("max_hcp"),
        )
        if hcp_range == (None, None):
            raise ValueError(
                f"Strength range {name!r} must have at least one HCP bound."
            )
        ranges[name] = hcp_range
    return ranges


def _parse_partner_opening_calls(value: object) -> frozenset[Bid]:
    if not isinstance(value, list) or not value:
        raise ValueError("partner_opening_calls must be a non-empty array.")
    calls = tuple(_parse_call(call) for call in value)
    if any(not isinstance(call, Bid) for call in calls):
        raise ValueError("partner_opening_calls must contain contract bids.")
    opening_calls = tuple(call for call in calls if isinstance(call, Bid))
    if len(set(opening_calls)) != len(opening_calls):
        raise ValueError("partner_opening_calls must not repeat a bid.")
    return frozenset(opening_calls)


def _matches_required_tags(
    context: _PublicRuleContext, requirements: Sequence[tuple[str, frozenset[str]]],
) -> bool:
    if not requirements:
        return True
    seats = {
        "self": context.seat,
        "left_opponent": context.seat.next,
        "partner": context.seat.next.next,
        "right_opponent": context.seat.next.next.next,
    }
    return all(
        tags <= context.public_tags.get(seats[role], frozenset())
        for role, tags in requirements
    )


def _matches_enabled_auction(context: _PublicRuleContext, module: BiddingModule) -> bool:
    first_call = next(
        (index for index, entry in enumerate(context.auction) if entry.call is not PassCall.PASS),
        None,
    )
    return (
        module.enabled_auctions is not None
        and first_call is not None
        and any(
            _auction_call_pattern_matches(
                pattern,
                tuple(entry.call for entry in context.auction[first_call:]),
            )
            for pattern in module.enabled_auctions
        )
    )


def _matches_module_opening(
    context: _PublicRuleContext,
    module: BiddingModule,
) -> bool:
    if module.nonforcing_only and (
        context.one_round_forcing or context.game_reached
        or context.auction_strength in (AuctionStrength.GAME_FORCING, AuctionStrength.SLAM_INTEREST)
    ):
        return False
    if module.activation_prefixes:
        start = next(
            (i for i, entry in enumerate(context.auction) if entry.call is not PassCall.PASS),
            len(context.auction),
        )
        prefix = tuple(entry.call for entry in context.auction[start:start + 4])
        if prefix not in module.activation_prefixes and prefix[:2] not in module.activation_prefixes:
            return False
    if module.enabled_auctions is not None or module.enabled_by_tags:
        if not _matches_enabled_auction(context, module) and not (
            module.enabled_by_tags and _matches_required_tags(context, module.enabled_by_tags)
        ):
            return False
    if module.stop_after_major_fit and any(
        context.fit_states[suit].public is PublicFitState.FIT_ESTABLISHED
        for suit in (Denomination.HEARTS, Denomination.SPADES)
    ):
        return False
    if not _matches_opponent_opening(context, module.opponent_opening_calls):
        return False
    if module.allow_opening and all(
        entry.call is PassCall.PASS for entry in context.auction
    ):
        return True
    return _matches_partner_opening(
        context,
        module.partner_opening_calls,
        module.uncontested_partner_opening,
        module.unpassed_responder,
    )


def _uncontested_continuation_context(
    context: _AuctionContext, modules: Sequence[BiddingModule],
) -> _AuctionContext:
    opening_index = next(
        (index for index, entry in enumerate(context.auction) if entry.call is not PassCall.PASS),
        None,
    )
    if opening_index is None or len(context.auction) < opening_index + 3:
        return context
    opening, interference = context.auction[opening_index:opening_index + 2]
    if not _same_partnership(context.seat, opening.seat):
        return context
    if (
        opening.call == Bid(1, Denomination.NOTRUMP)
        and interference.call is PassCall.PASS
        and len(context.auction) >= opening_index + 5
    ):
        request, overcall, reply = context.auction[opening_index + 2:opening_index + 5]
        if (
            isinstance(overcall.call, Bid)
            and isinstance(reply.call, Bid)
            and any(
                rule.condition.after_opening_calls == (PassCall.PASS, request.call, overcall.call)
                and reply.call in rule.preferred_calls
                for module in modules if module.fourth_seat_notrump for rule in module.rules
            )
        ):
            # Keep real legality and scoring while restoring the convention's normal auction.
            entries = list(context.auction)
            entries[opening_index + 3] = replace(overcall, call=PassCall.PASS)
            return replace(context, auction=tuple(entries))
    if interference.call is not DoubleCall.DOUBLE:
        return context
    for module in modules:
        for signal in module.public_signals:
            if not signal.uncontested_continuation:
                continue
            call_index = opening_index + 1 + len(signal.after_opening_calls)
            if call_index >= len(context.auction):
                continue
            entry = context.auction[call_index]
            before_signal = replace(
                context, seat=entry.seat, auction=context.auction[:call_index],
            )
            if _matches_module_opening(before_signal, module) and _public_signal_matches(
                before_signal, entry.call, signal,
            ):
                # Only the bidding context is remapped; the real auction stays intact.
                entries = list(context.auction)
                entries[opening_index + 1] = replace(interference, call=PassCall.PASS)
                return replace(
                    context, auction=tuple(entries),
                    responder_unpassed_override=(
                        False if signal.continuation_responder_passed
                        else context.responder_unpassed_override
                    ),
                )
    return context


def _is_forced_passed_continuation(
    context: _PublicRuleContext, continuation: _PublicRuleContext,
) -> bool:
    opening_index = next(
        (index for index, entry in enumerate(context.auction) if entry.call is not PassCall.PASS),
        None,
    )
    return (
        opening_index is not None
        and len(context.auction) == opening_index + 4
        and context.auction[-1].call is PassCall.PASS
        and continuation.responder_unpassed_override is False
    )


def _context_with_public_signals(
    context: DecisionContext,
    modules: Sequence[BiddingModule],
    fallback: Call | OutOfBookDecision | None = None,
) -> DecisionContext:
    return AuctionStateGenerator(modules, context, fallback=fallback).context_for(context)


class AuctionStateGenerator:
    """Track public auction information as calls are appended."""

    def __init__(
        self,
        modules: Sequence[BiddingModule],
        initial_context: DecisionContext | _PublicInferenceContext | None = None,
        *,
        fallback: Call | OutOfBookDecision | None = None,
    ) -> None:
        self.modules = tuple(modules)
        self._fallback = fallback
        self._track_hcp = any(
            rule._action in (
                _RuleAction.LIMITED_HAND, _RuleAction.PASS_BLAST_INVITE, _RuleAction.XYNT_MAJOR,
                _RuleAction.STAGED_SIMULATION, _RuleAction.INVITE_IN_UNBID_SUITS,
            )
            for module in modules for rule in module.rules
        ) or any(
            (signal.min_hcp is not None or signal.max_hcp is not None)
            and not signal.dealer_constraint_only
            for module in modules for signal in module.public_signals
        )
        self._advertised_hcp = {seat: (0, 37) for seat in Seat}
        self._strengths = {
            0: AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
            1: AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
        }
        self._advertised_lengths = {
            seat: {suit: SuitLengthRange() for suit in _SUIT_ORDER}
            for seat in Seat
        }
        self._opening_shapes: dict[Seat, set[tuple[int, int, int, int]]] = {}
        self._public_fit_updates: dict[
            int, dict[Denomination, PublicFitState]
        ] = {0: {}, 1: {}}
        self._game_reached = {0: False, 1: False}
        self._invitation_signal_seat: Seat | None = None
        self._invitation_active = False
        self._pass_blast_invitation_seat: Seat | None = None
        self._one_round_force_targets: set[Seat] = set()
        self._public_tags: dict[Seat, set[str]] = {seat: set() for seat in Seat}
        self._processed_calls = 0
        self._public_replay: PublicAuctionObservation | None = None
        self._can_replay_publicly = initial_context is None

        if initial_context is None:
            return

        current_partnership = _partnership_key(initial_context.seat)
        if (
            initial_context.auction_strength
            is not AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
        ):
            self._strengths[current_partnership] = (
                initial_context.auction_strength
            )
        partner = initial_context.seat.next.next
        if initial_context.partner_hcp_range is not None:
            self._advertised_hcp[partner] = initial_context.partner_hcp_range
        for suit, assessment in initial_context.fit_states.items():
            if assessment.public is not PublicFitState.FIT_UNKNOWN:
                self._public_fit_updates[current_partnership][suit] = (
                    assessment.public
                )
            if assessment.partner_length != SuitLengthRange():
                self._advertised_lengths[partner][suit] = (
                    assessment.partner_length
                )

        for index, entry in enumerate(initial_context.auction):
            prefix_context = replace(
                initial_context,
                auction=initial_context.auction[:index],
                seat=entry.seat,
            )
            self.advance(entry, prefix_context)

    def replay_observation(self, observation: PublicAuctionObservation) -> _PublicInferenceContext:
        """Advance a matching public prefix using the target's legal calls throughout."""
        preceding = self._public_replay
        if (
            not self._can_replay_publicly
            or self._processed_calls != (0 if preceding is None else len(preceding.auction))
            or (
                preceding is not None and (
                    preceding.dealer is not observation.dealer
                    or preceding.vulnerability is not observation.vulnerability
                    or preceding.legal_calls != observation.legal_calls
                    or preceding.auction != observation.auction[:self._processed_calls]
                )
            )
        ):
            raise ValueError("The observation must extend the same public auction replay.")
        context = _PublicInferenceContext.from_observation(observation)
        # The historical full replay changes the seat and prefix but not
        # the target's legal-call set, even if an earlier call wasn't legal then.
        self._can_replay_publicly = False
        for index in range(self._processed_calls, len(context.auction)):
            entry = context.auction[index]
            self.advance(entry, replace(context, auction=context.auction[:index], seat=entry.seat))
        self._public_replay = observation
        self._can_replay_publicly = True
        return self.context_for(context)

    def advance(
        self,
        entry: AuctionEntry,
        context: DecisionContext | _PublicInferenceContext,
    ) -> None:
        if len(context.auction) != self._processed_calls:
            raise ValueError(
                "The context auction must contain exactly the calls already "
                "processed by this state generator."
            )
        if context.seat is not entry.seat:
            raise ValueError("The context seat must match the new auction entry.")
        was_forced = entry.seat in self._one_round_force_targets
        self._one_round_force_targets.discard(entry.seat)
        if entry.call is not PassCall.PASS:
            self._one_round_force_targets = {
                target for target in self._one_round_force_targets
                if _same_partnership(target, entry.seat)
            }

        before_call = _context_from_auction_state(
            context,
            self._strengths,
            self._advertised_lengths,
            self._public_fit_updates,
            self._game_reached,
            self._invitation_signal_seat,
            self._invitation_active,
            self._advertised_hcp,
        )
        before_call = replace(
            before_call,
            pass_blast_invitation=(
                before_call.invitation
                and self._pass_blast_invitation_seat is before_call.seat.next.next
            ),
            public_tags={seat: frozenset(tags) for seat, tags in self._public_tags.items()},
            one_round_forcing=context.one_round_forcing or was_forced,
        )
        continuation = _uncontested_continuation_context(before_call, self.modules)
        if not _is_forced_passed_continuation(before_call, continuation):
            before_call = continuation
        orders = _PublicInferenceRuleOrders(before_call)
        if self._track_hcp:
            inferred_hcp = _infer_public_hcp_range(
                before_call, self.modules, entry.call, self._fallback, orders=orders,
            )
            minimum, maximum = self._advertised_hcp[entry.seat]
            self._advertised_hcp[entry.seat] = (
                max(minimum, inferred_hcp[0]),
                min(maximum, inferred_hcp[1]),
            )
        if isinstance(entry.call, Bid):
            if not any(isinstance(item.call, Bid) for item in context.auction):
                shapes = _opening_call_shapes(
                    before_call, self.modules, entry.call, self._fallback,
                )
                if shapes is not None:
                    self._opening_shapes[entry.seat] = shapes
        inferred_ranges: dict[Denomination, SuitLengthRange] = {}
        if isinstance(entry.call, Bid):
            inferred_ranges = _infer_public_suit_lengths(
                before_call,
                self.modules,
                entry.call,
                orders=orders,
            )
        elif entry.call in (PassCall.PASS, DoubleCall.DOUBLE, RedoubleCall.REDOUBLE):
            _apply_public_suit_length_signals(
                before_call, self.modules, entry.call, inferred_ranges, stolen_only=True,
            )
        if inferred_ranges or isinstance(entry.call, Bid):
            for suit, inferred_range in inferred_ranges.items():
                current_range = self._advertised_lengths[entry.seat][suit]
                minimum = max(current_range.minimum, inferred_range.minimum)
                maximum = min(current_range.maximum, inferred_range.maximum)
                if minimum > maximum:
                    raise RuntimeError(
                        f"Auction call {entry.call!s} contradicts the "
                        f"advertised {suit.value} length for {entry.seat.name}."
                    )
                self._advertised_lengths[entry.seat][suit] = SuitLengthRange(
                    minimum,
                    maximum,
                )
            if entry.seat in self._opening_shapes:
                ranges = self._advertised_lengths[entry.seat]
                shapes = {
                    shape for shape in self._opening_shapes[entry.seat]
                    if all(
                        ranges[suit].minimum <= shape[index] <= ranges[suit].maximum
                        for index, suit in enumerate(_SUIT_ORDER)
                    )
                }
                if not shapes:
                    raise RuntimeError(
                        f"Auction call {entry.call!s} contradicts the opening shape."
                    )
                self._opening_shapes[entry.seat] = shapes
                for index, suit in enumerate(_SUIT_ORDER):
                    self._advertised_lengths[entry.seat][suit] = SuitLengthRange(
                        min(shape[index] for shape in shapes),
                        max(shape[index] for shape in shapes),
                    )

        if self._invitation_signal_seat is not None and self._invitation_active:
            if (
                _same_partnership(self._invitation_signal_seat, entry.seat)
                or entry.call is not PassCall.PASS
            ):
                self._invitation_active = False
                self._pass_blast_invitation_seat = None

        partnership = _partnership_key(entry.seat)
        fit_transfer = False
        if _pass_blast_public_signal(before_call, self.modules, entry.call, orders=orders):
            assert isinstance(entry.call, Bid)
            self._public_fit_updates[partnership][
                entry.call.denomination
            ] = PublicFitState.FIT_ESTABLISHED
            if entry.call.level == 3:
                self._invitation_signal_seat = entry.seat
                self._invitation_active = True
        if isinstance(entry.call, Bid) and entry.call.level == 3:
            rule = _unbid_suit_invite_rule(before_call, self.modules)
            if rule is not None:
                public_context = rule._unbid_suit_public_context(before_call)
                candidates = rule._unbid_suit_simulation_candidates(public_context)
                if entry.call in rule._unbid_suit_invitations(public_context, candidates).values():
                    self._invitation_signal_seat = entry.seat
                    self._invitation_active = True
        if _pass_blast_notrump_signal(before_call, self.modules, entry.call, orders=orders):
            if entry.call == Bid(2, Denomination.NOTRUMP):
                self._invitation_signal_seat = entry.seat
                self._pass_blast_invitation_seat = entry.seat
                self._invitation_active = True
            else:
                self._strengths[partnership] = AuctionStrength.GAME_FORCING
        if _limited_hand_game_signal(before_call, self.modules, entry.call, orders=orders):
            self._strengths[partnership] = AuctionStrength.GAME_FORCING
        if _pass_blast_response_signal(before_call, self.modules, entry.call, orders=orders):
            assert isinstance(entry.call, Bid)
            self._public_fit_updates[partnership][entry.call.denomination] = (
                PublicFitState.FIT_ESTABLISHED
            )
        added_tags: set[str] = set()
        removed_tags: set[str] = set()
        for module in self.modules:
            if (
                not module.public_signals
                or not _matches_module_opening(before_call, module)
            ):
                continue
            for signal in module.public_signals:
                if not _public_signal_matches(before_call, entry.call, signal):
                    continue
                if signal.establishes_fit is not None:
                    self._public_fit_updates[partnership][
                        signal.establishes_fit
                    ] = PublicFitState.FIT_ESTABLISHED
                    if (
                        isinstance(entry.call, Bid)
                        and entry.call.denomination is not signal.establishes_fit
                    ):
                        fit_transfer = True
                if signal.rejects_fit is not None:
                    self._public_fit_updates[partnership][
                        signal.rejects_fit
                    ] = PublicFitState.FIT_REJECTED
                if signal.sets_auction_strength is not None:
                    self._strengths[partnership] = signal.sets_auction_strength
                if signal.establishes_invitation:
                    self._invitation_signal_seat = entry.seat
                    self._invitation_active = True
                if signal.establishes_one_round_force:
                    self._one_round_force_targets.add(entry.seat.next.next)
                added_tags.update(signal.add_tags)
                removed_tags.update(signal.remove_tags)

        if added_tags & removed_tags:
            raise RuntimeError(f"Auction call {entry.call!s} both adds and removes a public tag.")
        self._public_tags[entry.seat].difference_update(removed_tags)
        self._public_tags[entry.seat].update(
            _unambiguous_public_tags(
                before_call, self.modules, entry.call, self._fallback, added_tags,
                orders=orders,
            )
        )
        if (
            self._strengths[partnership] not in (
                AuctionStrength.GAME_FORCING, AuctionStrength.SLAM_INTEREST,
            )
            and _two_hcp_call_is_limited(
                before_call, self.modules, entry.call, self._fallback, orders=orders,
            )
        ):
            self._public_tags[entry.seat].add("limited_hand")

        if (
            isinstance(entry.call, Bid)
            and _is_game_bid(entry.call)
            and not fit_transfer
        ):
            self._game_reached[partnership] = True
        self._processed_calls += 1

    def context_for(self, context: _AuctionContext) -> _AuctionContext:
        if len(context.auction) != self._processed_calls:
            raise ValueError(
                "The context auction must contain exactly the calls already "
                "processed by this state generator."
            )
        partner = context.seat.next.next
        minimum, maximum = self._advertised_hcp[partner]
        if minimum > maximum:
            raise RuntimeError(
                f"Auction contradicts the advertised HCP range for {partner.name}."
            )
        result = _context_from_auction_state(
            context,
            self._strengths,
            self._advertised_lengths,
            self._public_fit_updates,
            self._game_reached,
            self._invitation_signal_seat,
            self._invitation_active,
            self._advertised_hcp,
            preserve_explicit_game_reached=True,
        )
        return replace(
            result,
            pass_blast_invitation=(
                result.invitation
                and self._pass_blast_invitation_seat is result.seat.next.next
            ),
            one_round_forcing=context.one_round_forcing or context.seat in self._one_round_force_targets,
            public_tags={seat: frozenset(tags) for seat, tags in self._public_tags.items()},
        )


def _tighten_public_suit_lengths(
    advertised_lengths: Mapping[Seat, Mapping[Denomination, SuitLengthRange]],
) -> Mapping[Seat, Mapping[Denomination, SuitLengthRange]]:
    unconstrained = SuitLengthRange()
    if all(
        bounds == unconstrained
        for lengths in advertised_lengths.values() for bounds in lengths.values()
    ):
        return advertised_lengths
    lengths = {seat: dict(advertised_lengths[seat]) for seat in Seat}
    while True:
        hand_minimums = {
            seat: sum(bounds.minimum for bounds in hand.values())
            for seat, hand in lengths.items()
        }
        hand_maximums = {
            seat: sum(bounds.maximum for bounds in hand.values())
            for seat, hand in lengths.items()
        }
        suit_minimums = {
            suit: sum(hand[suit].minimum for hand in lengths.values())
            for suit in _SUIT_ORDER
        }
        suit_maximums = {
            suit: sum(hand[suit].maximum for hand in lengths.values())
            for suit in _SUIT_ORDER
        }
        changed = False
        for seat, hand in lengths.items():
            for suit, current in hand.items():
                minimum = max(
                    current.minimum,
                    13 - hand_maximums[seat] + current.maximum,
                    13 - suit_maximums[suit] + current.maximum,
                )
                maximum = min(
                    current.maximum,
                    13 - hand_minimums[seat] + current.minimum,
                    13 - suit_minimums[suit] + current.minimum,
                )
                if minimum > maximum:
                    raise RuntimeError(
                        f"Auction has inconsistent {suit.value} length constraints "
                        f"for {seat.name}."
                    )
                if (minimum, maximum) != (current.minimum, current.maximum):
                    hand[suit] = SuitLengthRange(minimum, maximum)
                    changed = True
        if not changed:
            return lengths


def _context_from_auction_state(
    context: _AuctionContext,
    strengths: Mapping[int, AuctionStrength],
    advertised_lengths: Mapping[Seat, Mapping[Denomination, SuitLengthRange]],
    public_fit_updates: Mapping[int, Mapping[Denomination, PublicFitState]],
    game_reached_by_partnership: Mapping[int, bool],
    invitation_signal_seat: Seat | None,
    invitation_active: bool,
    advertised_hcp: Mapping[Seat, tuple[int, int]],
    *,
    preserve_explicit_game_reached: bool = False,
) -> _AuctionContext:
    announced_lengths = advertised_lengths[context.seat]
    advertised_lengths = _tighten_public_suit_lengths(advertised_lengths)
    partnership = _partnership_key(context.seat)
    partner = context.seat.next.next
    fit_states: dict[Denomination, SuitFitAssessment] = {}
    for suit in _SUIT_ORDER:
        own_range = advertised_lengths[context.seat][suit]
        partner_range = advertised_lengths[partner][suit]
        public_fit = public_fit_updates[partnership].get(
            suit,
            _derive_public_fit(
                own_range, partner_range,
                tuple(advertised_lengths[seat][suit] for seat in (
                    context.seat.next, partner.next,
                )),
            ),
        )
        if public_fit is PublicFitState.FIT_ESTABLISHED:
            private_fit = PrivateFitState.FIT
        elif public_fit is PublicFitState.FIT_REJECTED:
            private_fit = PrivateFitState.NO_FIT
        elif not isinstance(context, DecisionContext):
            private_fit = PrivateFitState.NOT_YET_KNOWN
        elif context.hand.shape[_SUIT_ORDER.index(suit)] + partner_range.minimum >= 8:
            private_fit = PrivateFitState.FIT
        elif context.hand.shape[_SUIT_ORDER.index(suit)] + partner_range.maximum < 8:
            private_fit = PrivateFitState.NO_FIT
        else:
            private_fit = PrivateFitState.NOT_YET_KNOWN
        fit_states[suit] = SuitFitAssessment(
            public_fit,
            private_fit,
            partner_range,
        )

    invitation = (
        invitation_active
        and invitation_signal_seat is not None
        and invitation_signal_seat is not context.seat
        and _same_partnership(invitation_signal_seat, context.seat)
    )
    game_reached = game_reached_by_partnership[partnership]
    if preserve_explicit_game_reached:
        game_reached = game_reached or context.game_reached
    return replace(
        context,
        auction_strength=strengths[partnership],
        fit_states=fit_states,
        own_suit_lengths=dict(advertised_lengths[context.seat]),
        announced_suit_lengths=dict(announced_lengths),
        game_reached=game_reached,
        invitation=invitation,
        partner_hcp_range=(
            advertised_hcp[partner]
            if advertised_hcp[partner][0] <= advertised_hcp[partner][1]
            else None
        ),
        own_hcp_range=advertised_hcp[context.seat],
    )


def _derive_public_fit(
    own_range: SuitLengthRange,
    partner_range: SuitLengthRange,
    opponent_ranges: Sequence[SuitLengthRange] = (),
) -> PublicFitState:
    minimum = own_range.minimum + partner_range.minimum
    maximum = own_range.maximum + partner_range.maximum
    if opponent_ranges:
        minimum = max(minimum, 13 - sum(bounds.maximum for bounds in opponent_ranges))
        maximum = min(maximum, 13 - sum(bounds.minimum for bounds in opponent_ranges))
    if minimum >= 8:
        return PublicFitState.FIT_ESTABLISHED
    if maximum < 8:
        return PublicFitState.FIT_REJECTED
    return PublicFitState.FIT_UNKNOWN


def _public_signal_matches(
    context: _PublicRuleContext,
    observed_call: Call,
    signal: PublicAuctionSignal,
) -> bool:
    if signal.also_after_jump_overcall:
        context = _preempt_continuation_context(context)
    if signal.preempt_response_stage is not None:
        stage = _two_level_preempt_stage(context)
        if signal.preempt_response_stage == "blocked_initial":
            if stage != "initial" or _preempt_response_policy().inquiry in context.legal_calls:
                return False
        elif stage != signal.preempt_response_stage:
            return False
    opening_index = next(
        (
            index
            for index, entry in enumerate(context.auction)
            if entry.call is not PassCall.PASS
        ),
        None,
    )
    if opening_index is None:
        return (
            signal.on_opening
            and observed_call == signal.call
            and isinstance(observed_call, Bid)
        )
    if signal.on_opening:
        return False
    if (
        signal.unpassed_responder is not None
        and _is_unpassed_responder(context, opening_index)
        is not signal.unpassed_responder
    ):
        return False
    if (
        signal.opening_call is not None
        and context.auction[opening_index].call != signal.opening_call
    ):
        return False
    auction_after_opening = tuple(
        entry.call for entry in context.auction[opening_index + 1 :]
    )
    if signal.after_opening_call_count is not None:
        if len(auction_after_opening) != signal.after_opening_call_count:
            return False
    elif signal.after_opening_calls_any is not None:
        if not any(
            _auction_call_pattern_matches(pattern, auction_after_opening)
            for pattern in signal.after_opening_calls_any
        ):
            return False
    elif auction_after_opening != signal.after_opening_calls:
        return False
    if signal.call is not None and observed_call != signal.call:
        return False
    if signal.call_above is not None and (
        not isinstance(observed_call, Bid)
        or observed_call.order <= signal.call_above.order
    ):
        return False
    return True


def _public_signal_dealer_condition(
    signals: Sequence[PublicAuctionSignal],
    context: _PublicRuleContext,
    observed_call: Call,
) -> DealerCallCondition | None:
    matching_signals = [
        _preempt_reply_signal(signal, context, observed_call)
        for signal in signals
        if (
            signal.min_hcp is not None
            or signal.max_hcp is not None
            or signal.suit_lengths
            or signal.balanced
            or signal.stopper_suits
            or signal.denies_balanced_stopped
            or signal.denies_all_stoppers
            or signal.sets_auction_strength is AuctionStrength.SLAM_INTEREST
            or signal.preempt_response_stage is not None
        )
        and _public_signal_matches(context, observed_call, signal)
    ]
    if not matching_signals:
        return None

    seat_name = _SEAT_NAMES[context.seat]
    branches: list[tuple[str, ...]] = []
    constraints: list[str] = []
    for signal in matching_signals:
        expressions = []
        if signal.min_hcp is not None:
            expressions.append(f"(hcp({seat_name}) >= {signal.min_hcp})")
        if signal.max_hcp is not None:
            expressions.append(f"(hcp({seat_name}) <= {signal.max_hcp})")
        for suit, minimum, maximum in signal.suit_lengths:
            suit_name = _SUIT_NAMES[suit]
            if minimum is not None:
                expressions.append(f"({suit_name}({seat_name}) >= {minimum})")
            if maximum is not None:
                expressions.append(f"({suit_name}({seat_name}) <= {maximum})")
        if signal.balanced:
            expressions.append(f"shape({seat_name}, any 4333 + any 4432 + any 5332)")
        expressions.extend(
            _dealer_stopper_expression(seat_name, suit)
            for suit in signal.stopper_suits
            if not signal.denies_balanced_stopped and not signal.denies_all_stoppers
        )
        if signal.denies_balanced_stopped:
            requirements = [f"shape({seat_name}, any 4333 + any 4432 + any 5332)"]
            requirements.extend(
                _dealer_stopper_expression(seat_name, suit)
                for suit in signal.stopper_suits
            )
            expressions.append("!(" + " && ".join(requirements) + ")")
        if signal.denies_all_stoppers:
            expressions.append("!(" + " && ".join(
                _dealer_stopper_expression(seat_name, suit)
                for suit in signal.stopper_suits
            ) + ")")
        for condition in signal.dealer_excludes:
            expression = condition.dealer_expression(context.seat)
            if expression is None:
                raise RuntimeError("A Dealer exclusion must have a condition.")
            expressions.append(f"!({expression})")
        if signal.dealer_constraint_only:
            constraints.extend(expressions)
        else:
            branches.append(tuple(expressions))

    if not branches:
        return DealerCallCondition(tuple(constraints))
    if any(not branch for branch in branches):
        return DealerCallCondition(tuple(constraints), selects_call=True)
    if len(branches) == 1:
        return DealerCallCondition((*constraints, *branches[0]), selects_call=True)
    alternatives = [
        "(" + " && ".join(branch) + ")"
        for branch in branches
    ]
    return DealerCallCondition(
        (*constraints, "(" + " || ".join(alternatives) + ")"),
        selects_call=True,
    )


def _extra_length_candidates(
    context: _PublicRuleContext,
    *,
    require_legal: bool = True,
    game_force: bool = False,
    defer_to_penalty: bool = True,
) -> dict[Bid, SuitLengthRange]:
    bids = tuple(entry for entry in context.auction if isinstance(entry.call, Bid))
    own_bids = tuple(entry.call for entry in bids if entry.seat is context.seat)
    if context.game_reached or not bids or (not game_force and len(own_bids) < 2):
        return {}
    if game_force and defer_to_penalty and _is_defending_doubled_contract(context):
        return {}
    shown_suits = {bid.denomination for bid in own_bids if isinstance(bid, Bid)}
    bid_suits = {entry.call.denomination for entry in bids if isinstance(entry.call, Bid)}
    opponent_suits = {
        entry.call.denomination for entry in bids
        if isinstance(entry.call, Bid) and not _same_partnership(entry.seat, context.seat)
    }
    highest_bid = max(
        (entry.call for entry in bids if isinstance(entry.call, Bid)),
        key=lambda bid: bid.order,
    )
    candidates: dict[Bid, SuitLengthRange] = {}
    for suit in _SUIT_ORDER:
        prior = context.own_suit_lengths[suit]
        if game_force:
            announced = (
                context.announced_suit_lengths[suit]
                if context.announced_suit_lengths is not None else prior
            )
            if suit in opponent_suits or prior.minimum >= prior.maximum:
                continue
            if announced.minimum:
                length = SuitLengthRange(prior.minimum + 1, prior.maximum)
            elif announced.maximum < 13:
                if announced.maximum > prior.maximum:
                    continue
                length = SuitLengthRange(announced.maximum, announced.maximum)
            elif suit not in bid_suits:
                length = SuitLengthRange(max(4, prior.minimum + 1), prior.maximum)
                if length.minimum > length.maximum:
                    continue
            else:
                continue
        else:
            if suit not in shown_suits or prior.minimum == 0:
                continue
            length = SuitLengthRange(prior.minimum + 1)
        for level in range(1, 4):
            call = Bid(level, suit)
            if (
                highest_bid.order < call.order < Bid(3, Denomination.NOTRUMP).order
                and (not require_legal or call in context.legal_calls)
            ):
                candidates[call] = length
                break
    return dict(sorted(candidates.items(), key=lambda candidate: candidate[0].order))


def _extra_length_call(context: DecisionContext, *, game_force: bool) -> Bid | None:
    if not game_force and any(
        context.fit_states[suit].private is PrivateFitState.FIT
        for suit in (Denomination.HEARTS, Denomination.SPADES)
    ):
        return None
    for call, length in _extra_length_candidates(context, game_force=game_force).items():
        if length.minimum <= context.hand.shape[_SUIT_ORDER.index(call.denomination)] <= length.maximum:
            return call
    return None


def _extra_length_dealer_condition(
    context: _PublicRuleContext,
    observed_call: Call,
    common: str | None,
    *,
    game_force: bool,
) -> DealerCallCondition:
    candidates = _extra_length_candidates(context, game_force=game_force)
    no_major_fit = None if game_force else " && ".join(
        f"({_SUIT_NAMES[suit]}({_SEAT_NAMES[context.seat]}) + "
        f"{context.fit_states[suit].partner_length.minimum} < 8)"
        for suit in (Denomination.HEARTS, Denomination.SPADES)
    )
    return _description_dealer_condition(context, observed_call, candidates, common, no_major_fit)


def _description_dealer_condition(
    context: _PublicRuleContext,
    observed_call: Call,
    candidates: Mapping[Bid, SuitLengthRange],
    common: str | None,
    no_major_fit: str | None = None,
) -> DealerCallCondition:
    if not candidates:
        return DealerCallCondition()
    seat = _SEAT_NAMES[context.seat]
    qualifiers: dict[Bid, str] = {}
    for call, bounds in candidates.items():
        length = f"{_SUIT_NAMES[call.denomination]}({seat})"
        if bounds.minimum == bounds.maximum:
            qualifiers[call] = f"({length} == {bounds.minimum})"
        elif bounds.maximum < 13:
            qualifiers[call] = f"({length} >= {bounds.minimum} && {length} <= {bounds.maximum})"
        else:
            qualifiers[call] = f"({length} >= {bounds.minimum})"
    if observed_call not in qualifiers:
        any_extra = " || ".join(qualifiers.values())
        active = any_extra if no_major_fit is None else f"({no_major_fit}) && ({any_extra})"
        if common is not None:
            active = f"({common}) && ({active})"
        return DealerCallCondition((f"!({active})",))
    earlier = [
        expression for call, expression in qualifiers.items()
        if call.order < observed_call.order
    ]
    selection = qualifiers[observed_call]
    if no_major_fit is not None:
        selection = f"({no_major_fit}) && {selection}"
    if earlier:
        selection += " && !(" + " || ".join(earlier) + ")"
    if common is not None:
        selection = f"({common}) && ({selection})"
    return DealerCallCondition((selection,), selects_call=True)


def _unbid_suits(
    context: _PublicRuleContext, opening_offset: int = 0,
) -> tuple[Denomination, ...]:
    start = next(
        (index for index, entry in enumerate(context.auction) if entry.call is not PassCall.PASS),
        0,
    )
    bid_suits = {
        entry.call.denomination
        for entry in context.auction[start + opening_offset:]
        if isinstance(entry.call, Bid)
    }
    return tuple(suit for suit in _SUIT_ORDER if suit not in bid_suits)


def _unbid_suit_invite_rule(
    context: _PublicRuleContext, modules: Sequence[BiddingModule],
) -> BiddingRule | None:
    return next(
        (
            rule for module in modules if _matches_module_opening(context, module)
            for rule in module.rules
            if rule._action is _RuleAction.INVITE_IN_UNBID_SUITS and rule.condition.matches_public_context(context)
        ),
        None,
    )


def _infer_public_suit_lengths(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Bid,
    *,
    orders: _PublicInferenceRuleOrders | None = None,
) -> dict[Denomination, SuitLengthRange]:
    invite_rule = _unbid_suit_invite_rule(context, modules)
    if invite_rule is not None:
        if observed_call == Bid(1, Denomination.NOTRUMP):
            return {
                suit: SuitLengthRange(0, 3)
                for suit in _unbid_suits(context, invite_rule.unbid_suit_opening_offset)
            }
        if (
            observed_call.denomination in _SUIT_ORDER
            and invite_rule.dealer_call_condition(
                invite_rule._unbid_suit_public_context(context), observed_call,
            ).selects_call
        ):
            return {observed_call.denomination: SuitLengthRange(4, 13)}
    if orders is None:
        orders = _PublicInferenceRuleOrders(context)
    modules = orders.get(modules, descriptions=True).modules
    alternatives: list[dict[Denomination, SuitLengthRange]] = []
    for module in modules:
        if not _matches_module_opening(context, module):
            continue
        for rule in module.rules:
            if rule.private_only:
                continue
            if not _public_overcall_matches(context, rule, observed_call):
                continue
            if rule._action is _RuleAction.LIMITED_HAND:
                if rule.condition.matches_public_context(context) and _partner_limited_applies(context):
                    descriptions = _limited_game_descriptions(context, rule, require_legal=False)
                    if observed_call in descriptions or _limited_hand_may_select(
                        context, observed_call, rule.preferred_calls,
                    ):
                        alternatives.append({
                            suit: descriptions.get(observed_call, SuitLengthRange())
                            if suit is observed_call.denomination else SuitLengthRange()
                            for suit in _SUIT_ORDER
                        })
                continue
            if rule._action is _RuleAction.EXTRA_SUIT_LENGTH:
                rule_context = module._context_for_activation(context) if rule.game_force_extra_length else context
                if rule.condition.matches_public_context(rule_context):
                    length = _extra_length_candidates(
                        rule_context, require_legal=False, game_force=rule.game_force_extra_length,
                    ).get(observed_call)
                    if length is not None:
                        alternatives.append({
                            suit: length if suit is observed_call.denomination else SuitLengthRange()
                            for suit in _SUIT_ORDER
                        })
                continue
            if rule._action in (_RuleAction.GAME_FORCE, _RuleAction.ONE_ROUND_FORCE_RESPONSE):
                continue
            if rule.simulated_call_map and not rule._call_simulation.constrain_from_when:
                continue
            if observed_call not in rule._declared_calls:
                continue
            sources = (
                _systemic_preempt_public_sources(context, modules, observed_call)
                if rule.systemic_preempt_overcall else (rule,)
            )
            for source in sources:
                ranges = (
                    {suit: SuitLengthRange() for suit in _SUIT_ORDER}
                    if source.private_only
                    else _rule_suit_length_ranges(source.condition, observed_call)
                )
                if ranges is not None:
                    alternatives.append(ranges)
    inferred = {
        suit: SuitLengthRange(
            min(option[suit].minimum for option in alternatives),
            max(option[suit].maximum for option in alternatives),
        )
        for suit in _SUIT_ORDER
    } if alternatives else {}
    _apply_public_suit_length_signals(context, modules, observed_call, inferred)
    if (
        _pass_blast_public_signal(context, modules, observed_call, orders=orders)
        or _pass_blast_response_signal(context, modules, observed_call, orders=orders)
    ):
        assessment = context.fit_states[observed_call.denomination]
        if assessment.public is not PublicFitState.FIT_ESTABLISHED:
            current = inferred.get(observed_call.denomination, SuitLengthRange())
            inferred[observed_call.denomination] = SuitLengthRange(
                max(current.minimum, 8 - assessment.partner_length.minimum),
                current.maximum,
            )
    if _pass_blast_notrump_signal(context, modules, observed_call, orders=orders):
        for suit in (Denomination.HEARTS, Denomination.SPADES):
            assessment = context.fit_states[suit]
            if assessment.public is PublicFitState.FIT_REJECTED:
                continue
            current = inferred.get(suit, SuitLengthRange())
            inferred[suit] = SuitLengthRange(
                current.minimum, min(current.maximum, 7 - assessment.partner_length.minimum),
            )
    return inferred


def _apply_public_suit_length_signals(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Call,
    inferred: dict[Denomination, SuitLengthRange],
    *,
    stolen_only: bool = False,
) -> None:
    for module in modules:
        if not _matches_module_opening(context, module):
            continue
        matching = [
            _preempt_reply_signal(signal, context, observed_call)
            for signal in module.public_signals
            if (signal.suit_lengths or signal.preempt_response_stage == "opener")
            and (not stolen_only or signal.stolen_bid or signal.length_on_non_bid)
            and _public_signal_matches(context, observed_call, signal)
        ]
        if not matching:
            continue
        selecting = [signal for signal in matching if not signal.dealer_constraint_only]
        groups = ([selecting] if selecting else []) + [
            [signal] for signal in matching if signal.dealer_constraint_only
        ]
        for group in groups:
            for suit in _SUIT_ORDER:
                ranges = [
                    next(
                        (
                            SuitLengthRange(
                                minimum if minimum is not None else 0,
                                maximum if maximum is not None else 13,
                            )
                            for signal_suit, minimum, maximum in signal.suit_lengths
                            if signal_suit is suit
                        ),
                        SuitLengthRange(),
                    )
                    for signal in group
                ]
                signal_minimum = min(item.minimum for item in ranges)
                signal_maximum = max(item.maximum for item in ranges)
                current = inferred.get(suit, SuitLengthRange())
                minimum = max(current.minimum, signal_minimum)
                maximum = min(current.maximum, signal_maximum)
                if minimum > maximum:
                    raise RuntimeError(
                        f"Auction call {observed_call!s} has contradictory "
                        f"public {suit.value} length constraints."
                    )
                inferred[suit] = SuitLengthRange(minimum, maximum)


def _opening_call_shapes(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Bid,
    fallback: Call | OutOfBookDecision | None,
) -> set[tuple[int, int, int, int]] | None:
    if fallback is None or fallback is OutOfBookDecision.OUT_OF_BOOK or fallback == observed_call:
        return None
    alternatives: list[tuple[BiddingRule, dict[Denomination, SuitLengthRange]]] = []
    for module in modules:
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        for rule in module.rules:
            if rule.private_only:
                continue
            if not rule.condition.matches_public_context(module_context):
                continue
            if rule._action in (_RuleAction.GAME_FORCE, _RuleAction.ONE_ROUND_FORCE_RESPONSE) or rule.simulated_call_map:
                return None
            if observed_call not in rule.preferred_calls:
                continue
            ranges = _rule_suit_length_ranges(rule.condition, observed_call)
            if ranges is not None:
                alternatives.append((rule, ranges))
    if not alternatives:
        return None
    result: set[tuple[int, int, int, int]] = set()
    for spades in range(14):
        for hearts in range(14 - spades):
            for diamonds in range(14 - spades - hearts):
                shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                for rule, ranges in alternatives:
                    condition = rule.condition
                    sorted_shape = tuple(sorted(shape, reverse=True))
                    if (
                        (condition.shapes is not None and sorted_shape not in condition.shapes)
                        or sorted_shape in condition.excluded_shapes
                        or any(
                            not ranges[suit].minimum <= shape[index] <= ranges[suit].maximum
                            for index, suit in enumerate(_SUIT_ORDER)
                        )
                    ):
                        continue
                    if condition.suit_opening_min_lengths:
                        minimums = dict(condition.suit_opening_min_lengths)
                        order = condition.suit_tie_order
                        if order is None:
                            raise RuntimeError("Suit opening choices must define a tie order.")
                        order_index = {suit: index for index, suit in enumerate(order)}
                        candidates = [
                            call for call in rule.preferred_calls
                            if isinstance(call, Bid)
                            and call.denomination in minimums
                            and shape[_SUIT_ORDER.index(call.denomination)] >= minimums[call.denomination]
                        ]
                        selected = min(
                            candidates,
                            key=lambda call: (
                                -shape[_SUIT_ORDER.index(call.denomination)],
                                order_index[call.denomination],
                            ),
                            default=None,
                        )
                        if selected != observed_call:
                            continue
                    result.add(shape)
                    break
    return result or None


def _infer_public_hcp_range(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Call,
    fallback: Call | OutOfBookDecision | None,
    *,
    include_private_rules: bool = False,
    orders: _PublicInferenceRuleOrders | None = None,
) -> tuple[int, int]:
    if (
        observed_call == Bid(1, Denomination.NOTRUMP)
        and _unbid_suit_invite_rule(context, modules) is not None
    ):
        return (10, 37)
    if orders is None:
        orders = _PublicInferenceRuleOrders(context)
    order = orders.get(modules)
    modules = order.modules
    alternatives: list[tuple[int, int]] = []
    if fallback is None or fallback is OutOfBookDecision.OUT_OF_BOOK or fallback == observed_call:
        alternatives.append((0, 37))
    for module in order.selectable_modules():
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        for rule in module.rules:
            if rule.private_only and not include_private_rules:
                continue
            if not _public_overcall_matches(module_context, rule, observed_call):
                continue
            if not _rule_can_select_call(
                rule, module_context, observed_call, consider_xynt=include_private_rules,
            ):
                continue
            sources = (
                _systemic_preempt_public_sources(module_context, modules, observed_call)
                if rule.systemic_preempt_overcall else (rule,)
            )
            for source in sources:
                if source.private_only and not include_private_rules:
                    alternatives.append((0, 37))
                    continue
                condition = source.condition
                for minimum, maximum in condition.hcp_ranges or ((None, None),):
                    low = max(
                        condition.min_hcp or 0, minimum or 0,
                        rule.condition.minimum_hcp_in_context(module_context) or 0,
                    )
                    if condition.min_rule_of_20 is not None:
                        low = max(low, min(12, condition.min_rule_of_20 - 13))
                    high = min(
                        condition.max_hcp if condition.max_hcp is not None else 37,
                        maximum if maximum is not None else 37,
                    )
                    if low <= high:
                        alternatives.append((low, high))
    bounds = (
        (min(low for low, _ in alternatives), max(high for _, high in alternatives))
        if alternatives else (0, 37)
    )
    for module in modules:
        if not _matches_module_opening(context, module):
            continue
        matching = [
            signal for signal in module.public_signals
            if (signal.min_hcp is not None or signal.max_hcp is not None)
            and _public_signal_matches(context, observed_call, signal)
        ]
        selecting = [signal for signal in matching if not signal.dealer_constraint_only]
        groups = ([selecting] if selecting else []) + [
            [signal] for signal in matching if signal.dealer_constraint_only
        ]
        for group in groups:
            low = min(signal.min_hcp if signal.min_hcp is not None else 0 for signal in group)
            high = max(signal.max_hcp if signal.max_hcp is not None else 37 for signal in group)
            bounds = max(bounds[0], low), min(bounds[1], high)
    if _pass_blast_response_applies(context, modules, orders=orders):
        own = context.own_hcp_range
        if own is not None and own != (0, 37):
            midpoint = (own[0] + own[1]) // 2
            if observed_call is PassCall.PASS or (
                isinstance(observed_call, Bid)
                and observed_call.level == 3
                and observed_call.denomination in (Denomination.HEARTS, Denomination.SPADES)
            ):
                bounds = bounds[0], min(bounds[1], midpoint)
            elif observed_call == Bid(3, Denomination.NOTRUMP) or (
                isinstance(observed_call, Bid)
                and observed_call.level == 4
                and observed_call.denomination in (Denomination.HEARTS, Denomination.SPADES)
            ):
                bounds = max(bounds[0], midpoint + 1), bounds[1]
    return bounds


def _two_hcp_call_is_limited(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Call,
    fallback: Call | OutOfBookDecision | None,
    *,
    orders: _PublicInferenceRuleOrders,
) -> bool:
    if (
        not isinstance(observed_call, Bid)
        or fallback is None
        or fallback is OutOfBookDecision.OUT_OF_BOOK
        or fallback == observed_call
        or context.auction_strength in (
            AuctionStrength.GAME_FORCING, AuctionStrength.SLAM_INTEREST,
        )
    ):
        return False
    opening = next((entry for entry in context.auction if isinstance(entry.call, Bid)), None)
    if opening is None:
        return False
    if (
        opening.call == Bid(2, Denomination.CLUBS)
        and opening.seat is context.seat
        and observed_call == Bid(2, Denomination.NOTRUMP)
    ):
        return False
    bounds = []
    for module in orders.get(modules).selectable_modules():
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        if not any(
            _rule_may_select_public_call(rule, module_context, observed_call)
            for rule in module.rules
        ):
            continue
        bounds.append(_infer_public_hcp_range(
            context, (module,), observed_call, fallback, include_private_rules=True, orders=orders,
        ))
    if not bounds:
        return False
    minimum = min(low for low, _ in bounds)
    maximum = max(high for _, high in bounds)
    return maximum == minimum + 1


def _unambiguous_public_tags(
    context: _PublicRuleContext,
    modules: Sequence[BiddingModule],
    observed_call: Call,
    fallback: Call | OutOfBookDecision | None,
    tags: set[str],
    *,
    orders: _PublicInferenceRuleOrders,
) -> set[str]:
    if not tags or fallback is None or fallback is OutOfBookDecision.OUT_OF_BOOK or fallback == observed_call:
        return set()
    result = set(tags)
    for module in orders.get(modules).selectable_modules():
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        if not any(_rule_may_select_public_call(rule, module_context, observed_call) for rule in module.rules):
            continue
        source = next(item for item in modules if item.module_id == module.module_id)
        declared = {
            tag
            for signal in source.public_signals
            if _public_signal_matches(module_context, observed_call, signal)
            for tag in signal.add_tags
        }
        result.intersection_update(declared)
        if not result:
            break
    return result


def _rule_may_select_public_call(
    rule: BiddingRule, context: _PublicRuleContext, observed_call: Call,
) -> bool:
    if not rule.condition.matches_public_context(context):
        return False
    if (
        rule._action is _RuleAction.PASS_BLAST_INVITE
        and rule.competitive_pass_blast and isinstance(observed_call, Bid)
        and observed_call.denomination is not rule.condition.suit
    ):
        return False
    return _rule_can_select_call(rule, context, observed_call)


def _rule_can_select_call(
    rule: BiddingRule, context: _PublicRuleContext, observed_call: Call, *, consider_xynt: bool = True,
) -> bool:
    action = rule._action
    if action is _RuleAction.PASS_BLAST_INVITE:
        return context.pass_blast_invitation or (
            _pass_blast_applies(context, competitive=rule.competitive_pass_blast)
            and (
                observed_call is PassCall.PASS
                or _pass_blast_public_call(
                    context, observed_call, competitive=rule.competitive_pass_blast,
                )
                or observed_call in (Bid(2, Denomination.NOTRUMP), Bid(3, Denomination.NOTRUMP))
            )
        )
    if action is _RuleAction.LIMITED_HAND:
        return _partner_limited_applies(context) and _limited_hand_may_select(
            context, observed_call, rule.preferred_calls,
        )
    if action is _RuleAction.ONE_ROUND_FORCE_RESPONSE:
        return _one_round_force_response_applies(context)
    if (
        action in (_RuleAction.GAME_FORCE, _RuleAction.EXTRA_SUIT_LENGTH, _RuleAction.STAGED_SIMULATION)
        or (consider_xynt and action is _RuleAction.XYNT_MAJOR)
    ):
        return True
    return observed_call in rule._declared_calls or (
        action in (_RuleAction.SIMULATE, _RuleAction.INVITE_IN_UNBID_SUITS) and observed_call is PassCall.PASS
    )


def _partner_limited_applies(context: _PublicRuleContext) -> bool:
    standing = next(
        (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
        None,
    )
    return (
        not context.game_reached
        and (standing is None or not _is_game_bid(standing))
        and context.auction_strength not in (
            AuctionStrength.GAME_FORCING, AuctionStrength.SLAM_INTEREST,
        )
    )


def _one_round_force_response_applies(context: _PublicRuleContext) -> bool:
    return context.one_round_forcing and _partner_limited_applies(context)


def _pass_blast_fit_cue(context: _PublicRuleContext) -> Denomination | None:
    if not context.one_round_forcing or len(context.auction) < 2:
        return None
    cue, last = context.auction[-2:]
    if cue.seat is not context.seat.next.next or not isinstance(cue.call, Bid) or last.call is not PassCall.PASS:
        return None
    tags = context.public_tags.get(cue.seat, frozenset())
    return next((
        suit for suit in (Denomination.HEARTS, Denomination.SPADES)
        if f"competitive_fit_cue_{_SUIT_NAMES[suit]}" in tags
        and cue.call.order < Bid(2, suit).order
    ), None)


def _pass_blast_applies(context: _PublicRuleContext, *, competitive: bool = False) -> bool:
    if (
        (context.one_round_forcing and _pass_blast_fit_cue(context) is None)
        or context.invitation or not _partner_limited_applies(context)
    ):
        return False
    if competitive:
        standing = next(
            (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
            None,
        )
        return (
            len(context.auction) >= 2
            and context.auction[-2].seat is context.seat.next.next
            and isinstance(context.auction[-2].call, Bid)
            and context.auction[-2].call in (
                Bid(2, Denomination.HEARTS), Bid(2, Denomination.SPADES),
            )
            and context.auction[-1].call is not PassCall.PASS
            and standing is not None
            and standing.order < Bid(3, context.auction[-2].call.denomination).order
        )
    standing_index = next(
        (index for index in range(len(context.auction) - 1, -1, -1)
         if isinstance(context.auction[index].call, Bid)),
        None,
    )
    if standing_index is None:
        return False
    entry = context.auction[standing_index]
    assert isinstance(entry.call, Bid)
    return (
        entry.seat is context.seat.next.next
        and entry.call.order <= Bid(2, Denomination.SPADES).order
        and all(item.call is PassCall.PASS for item in context.auction[standing_index + 1:])
    )


def _pass_blast_public_call(
    context: _PublicRuleContext, call: Call, *, competitive: bool = False,
) -> bool:
    if not isinstance(call, Bid) or call.denomination not in (
        Denomination.DIAMONDS, Denomination.HEARTS, Denomination.SPADES,
    ):
        return False
    if call.denomination is Denomination.DIAMONDS:
        if call.level not in (3, 5):
            return False
        if not _pass_blast_diamond_context(context):
            return False
    elif call.level not in (2, 3, 4):
        return False
    cue_fit = _pass_blast_fit_cue(context)
    if cue_fit is not None and call.denomination is not cue_fit:
        return False
    partscore = Bid(2, call.denomination)
    standing = next(
        (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
        None,
    )
    return (
        _pass_blast_applies(context, competitive=competitive)
        and standing is not None
        and (competitive or partscore.order > standing.order or standing == partscore)
        and context.fit_states[call.denomination].public is not PublicFitState.FIT_REJECTED
        and (
            context.fit_states[call.denomination].public is PublicFitState.FIT_ESTABLISHED
            or context.own_suit_lengths[call.denomination].maximum
            + context.fit_states[call.denomination].partner_length.minimum >= 8
        )
    )


def _pass_blast_fit_suit(
    context: DecisionContext, *, required_suit: Denomination | None = None,
    competitive: bool = False,
) -> Denomination | None:
    if not _pass_blast_applies(context, competitive=competitive):
        return None
    cue_fit = _pass_blast_fit_cue(context)
    if cue_fit is not None:
        return cue_fit if required_suit in (None, cue_fit) else None
    fits = [
        suit for suit in (Denomination.HEARTS, Denomination.SPADES)
        if (required_suit is None or suit is required_suit)
        and context.fit_states[suit].private is PrivateFitState.FIT
    ]
    if (
        not fits
        and (required_suit is None or required_suit is Denomination.DIAMONDS)
        and _pass_blast_diamond_context(context)
        and context.fit_states[Denomination.DIAMONDS].private is PrivateFitState.FIT
    ):
        fits.append(Denomination.DIAMONDS)
    if not fits:
        return None
    fit_suit = max(
        fits,
        key=lambda suit: (
            max(
                8,
                context.hand.shape[_SUIT_ORDER.index(suit)]
                + context.fit_states[suit].partner_length.minimum,
            )
        ),
    )
    standing = next(
        entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)
    )
    if fit_suit is Denomination.DIAMONDS:
        if not {
            Bid(3, Denomination.DIAMONDS),
            Bid(3, Denomination.NOTRUMP),
            Bid(5, Denomination.DIAMONDS),
        } <= context.legal_calls:
            return None
    elif (
        not competitive and Bid(2, fit_suit) not in context.legal_calls
        and standing != Bid(2, fit_suit)
    ):
        return None
    return fit_suit


def _pass_blast_diamond_context(context: _PublicRuleContext) -> bool:
    calls = tuple(entry.call for entry in context.auction)
    opening_index = next(
        (index for index, call in enumerate(calls) if isinstance(call, Bid)),
        None,
    )
    return opening_index is not None and any(
        _auction_call_pattern_matches(pattern, calls[opening_index:])
        for pattern in _simulation_auction_patterns("diamond_pass_blast")
    )


def _pass_blast_invitation_response(context: DecisionContext, rule_id: str) -> Call:
    fits = [
        suit for suit in (Denomination.HEARTS, Denomination.SPADES)
        if context.fit_states[suit].private is PrivateFitState.FIT
    ]
    major = max(
        fits,
        key=lambda suit: max(
            8, context.hand.shape[_SUIT_ORDER.index(suit)]
            + context.fit_states[suit].partner_length.minimum,
        ),
    ) if fits else None
    partscore: Call = Bid(3, major) if major is not None else PassCall.PASS
    game = Bid(4, major) if major is not None else Bid(3, Denomination.NOTRUMP)
    if partscore not in context.legal_calls or game not in context.legal_calls:
        raise RuntimeError(f"Rule {rule_id!r} has illegal invitation response candidates.")
    bounds = context.own_hcp_range
    if bounds is not None and bounds != (0, 37):
        return partscore if context.hand.hcp <= (bounds[0] + bounds[1]) // 2 else game
    evaluator = context.pass_blast_response_evaluator
    if evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
    call = evaluator((partscore, game))
    if call not in (partscore, game):
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    return call


def _pass_blast_response_dealer_condition(
    context: _PublicRuleContext, observed_call: Call,
) -> DealerCallCondition:
    if observed_call not in (
        PassCall.PASS, Bid(3, Denomination.NOTRUMP),
        Bid(3, Denomination.HEARTS), Bid(3, Denomination.SPADES),
        Bid(4, Denomination.HEARTS), Bid(4, Denomination.SPADES),
    ):
        return DealerCallCondition()
    expressions: list[str] = []
    seat = _SEAT_NAMES[context.seat]
    major = (
        observed_call.denomination
        if isinstance(observed_call, Bid)
        and observed_call.denomination in (Denomination.HEARTS, Denomination.SPADES)
        else None
    )
    if major is not None:
        assessment = context.fit_states[major]
        if assessment.public is PublicFitState.FIT_REJECTED:
            return DealerCallCondition()
        if assessment.public is not PublicFitState.FIT_ESTABLISHED:
            expressions.append(
                f"({_SUIT_NAMES[major]}({seat}) >= {8 - assessment.partner_length.minimum})"
            )
    else:
        for suit in (Denomination.HEARTS, Denomination.SPADES):
            assessment = context.fit_states[suit]
            if assessment.public is PublicFitState.FIT_ESTABLISHED:
                return DealerCallCondition()
            if assessment.public is not PublicFitState.FIT_REJECTED:
                expressions.append(
                    f"({_SUIT_NAMES[suit]}({seat}) < {8 - assessment.partner_length.minimum})"
                )
    bounds = context.own_hcp_range
    if bounds is not None and bounds != (0, 37):
        midpoint = (bounds[0] + bounds[1]) // 2
        is_minimum = observed_call is PassCall.PASS or (
            isinstance(observed_call, Bid)
            and observed_call.level == 3
            and observed_call.denomination is not Denomination.NOTRUMP
        )
        operator, limit = ("<=", midpoint) if is_minimum else (">", midpoint)
        expressions.append(f"(hcp({seat}) {operator} {limit})")
    return DealerCallCondition(tuple(expressions), selects_call=True)


def _one_round_force_game_dealer_condition(
    context: _PublicRuleContext, observed_call: Call,
) -> DealerCallCondition:
    if observed_call not in context.legal_calls or not isinstance(observed_call, Bid) or observed_call not in (
        Bid(3, Denomination.NOTRUMP), Bid(4, Denomination.HEARTS),
        Bid(4, Denomination.SPADES), Bid(5, Denomination.CLUBS),
        Bid(5, Denomination.DIAMONDS),
    ):
        return DealerCallCondition(impossible=True)
    expressions: list[str] = []
    seat = _SEAT_NAMES[context.seat]
    major_suits = (Denomination.HEARTS, Denomination.SPADES)
    if observed_call.denomination not in major_suits:
        for suit in major_suits:
            assessment = context.fit_states[suit]
            if assessment.public is PublicFitState.FIT_ESTABLISHED:
                return DealerCallCondition(impossible=True)
            if assessment.public is not PublicFitState.FIT_REJECTED:
                expressions.append(
                    f"({_SUIT_NAMES[suit]}({seat}) < {8 - assessment.partner_length.minimum})"
                )
    if observed_call.denomination is not Denomination.NOTRUMP:
        suit = observed_call.denomination
        assessment = context.fit_states[suit]
        if assessment.public is PublicFitState.FIT_REJECTED:
            return DealerCallCondition(impossible=True)
        if assessment.public is not PublicFitState.FIT_ESTABLISHED:
            expressions.append(
                f"({_SUIT_NAMES[suit]}({seat}) >= {8 - assessment.partner_length.minimum})"
            )
    return DealerCallCondition(tuple(expressions), selects_call=True)


def _earlier_auction_logic(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], *,
    include_metadata_only: bool = True,
) -> bool:
    for module in modules:
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        if any(
            _signal_defines_auction_logic(signal, include_metadata_only=include_metadata_only)
            and _public_signal_matches(
                module_context, signal.call or Bid(7, Denomination.NOTRUMP), signal,
            )
            for signal in module.public_signals
        ):
            return True
        for rule in module.rules:
            if not rule.condition.matches_public_context(module_context):
                continue
            if rule._action is _RuleAction.LIMITED_HAND and not _partner_limited_applies(module_context):
                continue
            if rule._action is _RuleAction.ONE_ROUND_FORCE_RESPONSE and not _one_round_force_response_applies(module_context):
                continue
            if rule._action is _RuleAction.EXTRA_SUIT_LENGTH and not _extra_length_candidates(
                module_context, require_legal=False, game_force=rule.game_force_extra_length,
            ):
                continue
            return True
    return False


def _with_description_priorities(
    context: _PublicRuleContext, modules: Sequence[BiddingModule],
) -> tuple[BiddingModule, ...]:
    result: list[BiddingModule] = []
    for module in modules:
        if (
            any(rule.game_force_extra_length for rule in module.rules)
            and module._context_for_activation(context).auction_strength is AuctionStrength.GAME_FORCING
            and _earlier_auction_logic(context, result, include_metadata_only=False)
        ):
            module = replace(module, rules=tuple(rule for rule in module.rules if not rule.game_force_extra_length))
        if (
            any(rule.describe_limited_game for rule in module.rules)
            and _matches_module_opening(context, module) and _partner_limited_applies(context)
        ):
            prior = list(result)
            rules: list[BiddingRule] = []
            for rule in module.rules:
                if rule.describe_limited_game and rule.condition.matches_public_context(context):
                    reserved = frozenset(
                        call for call in _limited_game_descriptions(context, rule, require_legal=False)
                        if _earlier_call_possible(context, prior, call, precise=True)
                    )
                    rule = replace(rule, reserved_descriptions=reserved)
                rules.append(rule)
                prior = [*result, replace(module, rules=tuple(rules))]
            module = replace(module, rules=tuple(rules))
        result.append(module)
    return tuple(result)


def _signal_defines_auction_logic(
    signal: PublicAuctionSignal, *, include_metadata_only: bool = True,
) -> bool:
    if not include_metadata_only and signal.dealer_constraint_only:
        return False
    return bool(
        (include_metadata_only and signal.establishes_fit is not None)
        or signal.rejects_fit is not None
        or signal.sets_auction_strength is not None
        or signal.establishes_invitation
        or signal.min_hcp is not None
        or signal.max_hcp is not None
        or signal.suit_lengths
        or signal.establishes_one_round_force
        or signal.uncontested_continuation
    )


def _is_generic_pass_blast_rule(rule: BiddingRule) -> bool:
    return (
        rule._action is _RuleAction.PASS_BLAST_INVITE
        and rule.condition.opening_call is None
        and rule.condition.after_opening_calls is None
        and rule.condition.after_opening_calls_any is None
    )


def _split_pass_blast_priority_module(
    module: BiddingModule,
) -> tuple[
    BiddingModule | None, BiddingModule | None,
    BiddingModule | None, BiddingModule | None,
] | None:
    invitation_rules = tuple(
        rule for rule in module.rules
        if rule._action is _RuleAction.LIMITED_HAND and rule.condition.invitation is True
        and rule.condition.opening_call is None
        and rule.condition.after_opening_calls is None
        and rule.condition.after_opening_calls_any is None
    )
    ordinary_rules = tuple(
        rule for rule in module.rules
        if not _is_generic_pass_blast_rule(rule) and rule not in invitation_rules
    )
    limited_rules = tuple(
        rule for rule in ordinary_rules
        if rule._action is _RuleAction.LIMITED_HAND and rule.condition.invitation is None
    )
    if limited_rules:
        ordinary_rules = tuple(rule for rule in ordinary_rules if rule not in limited_rules)
    pass_blast_rules = tuple(rule for rule in module.rules if _is_generic_pass_blast_rule(rule))
    if not pass_blast_rules and not invitation_rules and not limited_rules:
        return None
    return (
        replace(module, rules=ordinary_rules) if ordinary_rules or module.public_signals else None,
        replace(module, rules=invitation_rules, public_signals=()) if invitation_rules else None,
        replace(module, rules=pass_blast_rules, public_signals=()) if pass_blast_rules else None,
        replace(module, rules=limited_rules, public_signals=()) if limited_rules else None,
    )


def _pass_blast_priority_modules(
    context: _PublicRuleContext, modules: Sequence[BiddingModule],
) -> Sequence[BiddingModule]:
    ordinary: list[BiddingModule] = []
    invitations: list[BiddingModule] = []
    pass_blast: list[BiddingModule] = []
    scoped_limited: list[BiddingModule] = []
    tagged_limited: list[BiddingModule] = []
    for module in modules:
        parts = module._pass_blast_priority_parts
        if parts is None:
            ordinary.append(module)
            continue
        ordinary_part, invitation_part, pass_blast_part, limited_part = parts
        if ordinary_part is not None:
            ordinary.append(ordinary_part)
        if invitation_part is not None:
            invitations.append(invitation_part)
        if pass_blast_part is not None:
            pass_blast.append(pass_blast_part)
        if limited_part is not None:
            target = scoped_limited if _matches_enabled_auction(context, module) else tagged_limited
            target.append(limited_part)

    has_specific_logic = _earlier_auction_logic(context, ordinary, include_metadata_only=False)
    ordinary.extend(scoped_limited)
    if not has_specific_logic:
        ordinary.extend(invitations + tagged_limited)
    if (context.pass_blast_invitation or _pass_blast_applies(context)) and not has_specific_logic:
        index = next(
            (index for index, module in enumerate(ordinary)
             if any(rule._action is _RuleAction.LIMITED_HAND for rule in module.rules)),
            len(ordinary),
        )
        return tuple(ordinary[:index] + pass_blast + ordinary[index:])
    return tuple(ordinary + pass_blast)


@dataclass(frozen=True, slots=True)
class _AuctionRuleOrder:
    context: DecisionContext | _PublicInferenceContext
    modules: Sequence[BiddingModule]

    def pass_blast_is_shadowed(self, index: int) -> bool:
        return _earlier_auction_logic(self.context, self.modules[:index])

    def selectable_modules(self) -> Iterator[BiddingModule]:
        for index, module in enumerate(self.modules):
            if module._has_generic_pass_blast and self.pass_blast_is_shadowed(index):
                continue
            yield module


def _auction_rule_order(
    context: DecisionContext | _PublicInferenceContext,
    modules: Sequence[BiddingModule],
    *,
    descriptions: bool = False,
) -> _AuctionRuleOrder:
    ordered = _pass_blast_priority_modules(context, modules)
    if descriptions:
        ordered = _with_description_priorities(context, ordered)
    return _AuctionRuleOrder(context, ordered)


class _PublicInferenceRuleOrders:
    """Reuse precedence for a single pre-call context and each module variant."""

    def __init__(self, context: _PublicRuleContext) -> None:
        self._context = context
        self._orders: dict[
            tuple[tuple[int, ...], bool], tuple[tuple[BiddingModule, ...], _AuctionRuleOrder]
        ] = {}

    def get(
        self, modules: Sequence[BiddingModule], *, descriptions: bool = False,
    ) -> _AuctionRuleOrder:
        inputs = tuple(modules)
        key = tuple(map(id, inputs)), descriptions
        cached = self._orders.get(key)
        if cached is not None:
            return cached[1]
        order = _auction_rule_order(self._context, inputs, descriptions=descriptions)
        # Keep the input modules alive even if ordering replaces or omits them.
        self._orders[key] = inputs, order
        return order


def _limited_hand_game_signal(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call,
    *, orders: _PublicInferenceRuleOrders,
) -> bool:
    if (
        not isinstance(call, Bid) or call.order > Bid(3, Denomination.NOTRUMP).order
        or not _partner_limited_applies(context)
    ):
        return False
    if call != Bid(3, Denomination.NOTRUMP) and not any(
        any(rule.describe_limited_game for rule in module.rules)
        and _matches_module_opening(context, module)
        for module in modules
    ):
        return False
    modules = orders.get(modules, descriptions=True).modules
    for index, module in enumerate(modules):
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        for rule_index, rule in enumerate(module.rules):
            if (
                rule._action is _RuleAction.LIMITED_HAND
                and rule.condition.matches_public_context(module_context)
                and _partner_limited_applies(module_context)
            ):
                if call != Bid(3, Denomination.NOTRUMP):
                    if call in _limited_game_descriptions(module_context, rule, require_legal=False):
                        return True
                    continue
                prior = tuple(modules[:index]) + (
                    replace(module, rules=module.rules[:rule_index], public_signals=()),
                )
                if _pass_blast_notrump_ambiguous(context, modules, call):
                    prior = tuple(
                        replace(
                            earlier,
                            rules=tuple(rule for rule in earlier.rules if rule._action is not _RuleAction.PASS_BLAST_INVITE),
                        )
                        for earlier in prior
                    )
                return not _earlier_call_possible(context, prior, call)
    return False


def _earlier_call_possible(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call, *, precise: bool = False,
) -> bool:
    for module in modules:
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        if any(
            _signal_defines_auction_logic(signal)
            and _public_signal_matches(module_context, call, signal)
            for signal in module.public_signals
        ):
            return True
        for rule in module.rules:
            if precise:
                if _rule_may_select_public_call(rule, module_context, call):
                    return True
                continue
            if not rule.condition.matches_public_context(module_context):
                continue
            if rule._action in (
                _RuleAction.GAME_FORCE, _RuleAction.ONE_ROUND_FORCE_RESPONSE, _RuleAction.EXTRA_SUIT_LENGTH,
                _RuleAction.STAGED_SIMULATION, _RuleAction.LIMITED_HAND, _RuleAction.PASS_BLAST_INVITE,
                _RuleAction.XYNT_MAJOR,
            ):
                return True
            if call in rule._declared_calls:
                return True
    return False


def _pass_blast_public_signal(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call,
    *, orders: _PublicInferenceRuleOrders,
) -> bool:
    order = orders.get(modules)
    for index, module in enumerate(order.modules):
        if _matches_module_opening(context, module) and any(
            rule.competitive_pass_blast
            and rule.condition.matches_public_context(context)
            and isinstance(call, Bid) and call.denomination is rule.condition.suit
            and _pass_blast_public_call(context, call, competitive=True)
            for rule in module.rules
        ):
            return True
        if module._has_generic_pass_blast:
            return (
                _matches_module_opening(context, module)
                and any(
                    _is_generic_pass_blast_rule(rule) and rule.condition.matches_public_context(context)
                    for rule in module.rules
                )
                and not order.pass_blast_is_shadowed(index)
                and _pass_blast_public_call(context, call)
            )
    return False


def _pass_blast_notrump_signal(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call,
    *, orders: _PublicInferenceRuleOrders,
) -> bool:
    order = orders.get(modules)
    if call not in (Bid(2, Denomination.NOTRUMP), Bid(3, Denomination.NOTRUMP)):
        return False
    if _pass_blast_notrump_ambiguous(context, order.modules, call):
        return False
    if not _pass_blast_applies(context) or any(
        context.fit_states[suit].public is PublicFitState.FIT_ESTABLISHED
        for suit in (Denomination.HEARTS, Denomination.SPADES)
    ):
        return False
    for index, module in enumerate(order.modules):
        if module._has_generic_pass_blast:
            return (
                _matches_module_opening(context, module)
                and not order.pass_blast_is_shadowed(index)
                and any(
                    _is_generic_pass_blast_rule(rule) and rule.condition.matches_public_context(context)
                    for rule in module.rules
                )
            )
    return False


def _pass_blast_notrump_ambiguous(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call,
) -> bool:
    if call != Bid(3, Denomination.NOTRUMP) or not _pass_blast_applies(context):
        return False
    standing = next(
        (entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
        None,
    )
    heart = context.fit_states[Denomination.HEARTS]
    if (
        standing != Bid(2, Denomination.SPADES)
        or heart.public is PublicFitState.FIT_REJECTED
        or context.own_suit_lengths[Denomination.HEARTS].maximum
        + heart.partner_length.minimum < 8
    ):
        return False
    for module in modules:
        if module.module_id != "after-partner-limited-the-hand":
            continue
        module_context = module._context_for_activation(context)
        if _matches_module_opening(module_context, module) and any(
            rule._action is _RuleAction.LIMITED_HAND
            and rule.condition.matches_public_context(module_context)
            and _partner_limited_applies(module_context)
            for rule in module.rules
        ):
            return True
    return False


def _pass_blast_response_signal(
    context: _PublicRuleContext, modules: Sequence[BiddingModule], call: Call,
    *, orders: _PublicInferenceRuleOrders,
) -> bool:
    if not context.pass_blast_invitation or not isinstance(call, Bid):
        return False
    if call.level not in (3, 4) or call.denomination not in (
        Denomination.HEARTS, Denomination.SPADES,
    ):
        return False
    return _pass_blast_response_applies(context, modules, orders=orders)


def _pass_blast_response_applies(
    context: _PublicRuleContext, modules: Sequence[BiddingModule],
    *, orders: _PublicInferenceRuleOrders,
) -> bool:
    order = orders.get(modules)
    if not context.pass_blast_invitation:
        return False
    for index, module in enumerate(order.modules):
        if module._has_generic_pass_blast:
            return not order.pass_blast_is_shadowed(index)
    return False


def _limited_hand_response_calls(
    context: _PublicRuleContext,
    extra_calls: Sequence[Call] = (),
    *,
    all_possible_fits: bool = False,
) -> tuple[Call, ...]:
    major_game = _limited_raise_game(context)
    if major_game is not None:
        return tuple(call for call in (PassCall.PASS, major_game) if call in context.legal_calls)
    suits = (
        Denomination.HEARTS, Denomination.SPADES,
        Denomination.CLUBS, Denomination.DIAMONDS,
    )
    fits = tuple(
        suit for suit in suits
        if (
            context.fit_states[suit].public is not PublicFitState.FIT_REJECTED
            if all_possible_fits
            else context.fit_states[suit].private is PrivateFitState.FIT
        )
    )
    candidates: list[Call] = [PassCall.PASS, *extra_calls, Bid(3, Denomination.NOTRUMP)]
    candidates.extend(Bid(4, suit) for suit in fits if suit in suits[:2])
    standing = next(
        (entry for entry in reversed(context.auction) if isinstance(entry.call, Bid)),
        None,
    )
    for suit in fits:
        if (
            standing is not None
            and isinstance(standing.call, Bid)
            and standing.call.denomination is suit
            and _same_partnership(standing.seat, context.seat)
            and PassCall.PASS in context.legal_calls
        ):
            continue
        cheapest = next(
            (Bid(level, suit) for level in range(1, 8)
             if Bid(level, suit) in context.legal_calls),
            None,
        )
        if cheapest is not None:
            candidates.append(cheapest)
    candidates.extend(Bid(5, suit) for suit in fits if suit in suits[2:])
    three_nt = Bid(3, Denomination.NOTRUMP)
    if (
        isinstance(context, DecisionContext)
        and not all_possible_fits
        and three_nt in context.legal_calls
        and not _can_bid_notrump(context)
    ):
        candidates = [call for call in candidates if call != three_nt]
    return tuple(dict.fromkeys(call for call in candidates if call in context.legal_calls))


def _limited_hand_may_select(context: _PublicRuleContext, call: Call, extra_calls: Sequence[Call]) -> bool:
    major_game = _limited_raise_game(context)
    if major_game is not None:
        return call in (PassCall.PASS, major_game)
    if call in extra_calls or call is PassCall.PASS or call == Bid(3, Denomination.NOTRUMP):
        return True
    return (
        isinstance(call, Bid)
        and call.denomination is not Denomination.NOTRUMP
        and context.fit_states[call.denomination].public is not PublicFitState.FIT_REJECTED
    )


def _limited_raise_game(context: _PublicRuleContext) -> Bid | None:
    if len(context.auction) < 2 or context.one_round_forcing:
        return None
    raise_entry, reply = context.auction[-2:]
    call = raise_entry.call
    if (
        raise_entry.seat is context.seat.next.next and reply.call is PassCall.PASS
        and isinstance(call, Bid) and call.level == 3
        and call.denomination in (Denomination.HEARTS, Denomination.SPADES)
        and "limited_major_raise" in context.public_tags.get(raise_entry.seat, ())
    ):
        return Bid(4, call.denomination)
    return None


def _limited_game_descriptions(
    context: _PublicRuleContext, rule: BiddingRule, *, require_legal: bool = True,
) -> dict[Bid, SuitLengthRange]:
    if not rule.describe_limited_game or _limited_raise_game(context) is not None:
        return {}
    standing = next((entry for entry in reversed(context.auction) if isinstance(entry.call, Bid)), None)
    own_standing_suit = (
        standing.call.denomination
        if standing is not None and isinstance(standing.call, Bid)
        and _same_partnership(standing.seat, context.seat) and not context.one_round_forcing
        else None
    )
    descriptions: dict[Bid, SuitLengthRange] = {}
    for call, bounds in _extra_length_candidates(
        context, game_force=True, defer_to_penalty=False, require_legal=require_legal,
    ).items():
        suit = call.denomination
        fit = context.fit_states[suit]
        # Reserve the call if any publicly compatible hand could choose it as a partscore.
        could_be_partscore = suit != own_standing_suit and (
            fit.public is PublicFitState.FIT_ESTABLISHED or (
                fit.public is not PublicFitState.FIT_REJECTED
                and context.own_suit_lengths[suit].maximum + fit.partner_length.minimum >= 8
            )
        )
        if call not in rule.preferred_calls and call not in rule.reserved_descriptions and not could_be_partscore:
            descriptions[call] = bounds
    return descriptions


def _rule_suit_length_ranges(
    condition: RuleCondition,
    observed_call: Bid,
) -> dict[Denomination, SuitLengthRange] | None:
    bounds = {suit: [0, 13] for suit in _SUIT_ORDER}

    def constrain(
        suit: Denomination,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> None:
        current = bounds[suit]
        if minimum is not None:
            current[0] = max(current[0], minimum)
        if maximum is not None:
            current[1] = min(current[1], maximum)

    for suit, minimum, maximum in condition.suit_lengths:
        constrain(suit, minimum, maximum)
    if condition.suit is not None:
        constrain(
            condition.suit,
            condition.min_suit_length,
            condition.max_suit_length,
        )
        if condition.longest_qualifying_suit_min_length is not None:
            constrain(
                condition.suit,
                minimum=condition.longest_qualifying_suit_min_length,
            )
        if condition.max_outside_major_length is not None:
            for suit in (Denomination.SPADES, Denomination.HEARTS):
                if suit is not condition.suit:
                    constrain(suit, maximum=condition.max_outside_major_length)
    if isinstance(observed_call, Bid):
        opening_minimum = dict(condition.suit_opening_min_lengths).get(
            observed_call.denomination
        )
        if opening_minimum is not None:
            constrain(observed_call.denomination, minimum=opening_minimum)
        overcall_minimums = [
            minimum_length
            for level, _, minimum_length, _ in condition.suit_overcall_tiers
            if level == observed_call.level
        ]
        if overcall_minimums:
            constrain(
                observed_call.denomination,
                minimum=min(overcall_minimums),
            )
        if (
            condition.suit is observed_call.denomination
            and condition.has_stopper is False
        ):
            constrain(observed_call.denomination, maximum=4)

    if any(minimum > maximum for minimum, maximum in bounds.values()):
        return None

    if condition.shapes is not None or condition.excluded_shapes:
        candidate_shapes: set[tuple[int, int, int, int]] = set()
        if condition.shapes is not None:
            candidate_shapes.update(condition.shapes)
        else:
            for spades in range(14):
                for hearts in range(spades + 1):
                    for diamonds in range(hearts + 1):
                        clubs = 13 - spades - hearts - diamonds
                        if 0 <= clubs <= diamonds:
                            candidate_shapes.add(
                                (spades, hearts, diamonds, clubs)
                            )
        quality_tiebreak = condition.suit_quality_tiebreak
        possible_shapes = {
            suit_lengths
            for shape in candidate_shapes
            if shape not in condition.excluded_shapes
            for suit_lengths in permutations(shape)
            if all(
                bounds[suit][0] <= length <= bounds[suit][1]
                for suit, length in zip(_SUIT_ORDER, suit_lengths, strict=True)
            )
            and (
                quality_tiebreak is None
                or suit_lengths[_SUIT_ORDER.index(quality_tiebreak[0])]
                >= suit_lengths[_SUIT_ORDER.index(quality_tiebreak[1])]
            )
        }
        if not possible_shapes:
            return None
        return {
            suit: SuitLengthRange(
                min(shape[index] for shape in possible_shapes),
                max(shape[index] for shape in possible_shapes),
            )
            for index, suit in enumerate(_SUIT_ORDER)
        }

    while True:
        previous = tuple((minimum, maximum) for minimum, maximum in bounds.values())
        if condition.suit_quality_tiebreak is not None:
            preferred_suit, other_suit, _ = condition.suit_quality_tiebreak
            bounds[preferred_suit][0] = max(
                bounds[preferred_suit][0],
                bounds[other_suit][0],
            )
            bounds[other_suit][1] = min(
                bounds[other_suit][1],
                bounds[preferred_suit][1],
            )
        for suit in _SUIT_ORDER:
            other_suits = [other for other in _SUIT_ORDER if other is not suit]
            minimum = max(
                bounds[suit][0],
                13 - sum(bounds[other][1] for other in other_suits),
            )
            maximum = min(
                bounds[suit][1],
                13 - sum(bounds[other][0] for other in other_suits),
            )
            bounds[suit] = [minimum, maximum]
        if condition.suit_quality_tiebreak is not None:
            preferred_suit, other_suit, _ = condition.suit_quality_tiebreak
            outside_minimum = sum(
                bounds[suit][0]
                for suit in _SUIT_ORDER
                if suit not in (preferred_suit, other_suit)
            )
            bounds[other_suit][1] = min(
                bounds[other_suit][1],
                (13 - outside_minimum) // 2,
            )
        if (
            any(minimum > maximum for minimum, maximum in bounds.values())
            or sum(minimum for minimum, _ in bounds.values()) > 13
            or sum(maximum for _, maximum in bounds.values()) < 13
        ):
            return None
        current = tuple((minimum, maximum) for minimum, maximum in bounds.values())
        if current == previous:
            break
    return {
        suit: SuitLengthRange(*bounds[suit])
        for suit in _SUIT_ORDER
    }


def _partnership_key(seat: Seat) -> int:
    return int(seat in (Seat.EAST, Seat.WEST))


def _opening_major_rebid(context: _PublicRuleContext, rule_id: str) -> Bid:
    opening = next(
        (entry.call for entry in context.auction if isinstance(entry.call, Bid)),
        None,
    )
    if opening is None or opening.denomination not in (
        Denomination.HEARTS, Denomination.SPADES,
    ):
        raise RuntimeError(f"Rule {rule_id!r} requires a major opening.")
    rebid = next(
        (Bid(level, opening.denomination) for level in range(1, 8)
         if Bid(level, opening.denomination) in context.legal_calls),
        None,
    )
    if rebid is None:
        raise RuntimeError(f"Rule {rule_id!r} has no legal major rebid.")
    return rebid


def _preempt_continuation_context(context: _AuctionContext) -> _AuctionContext:
    opening_index = next(
        (i for i, entry in enumerate(context.auction) if isinstance(entry.call, Bid)), None,
    )
    if opening_index is None:
        return context
    for jump_index in (opening_index + 1, opening_index + 3):
        if jump_index >= len(context.auction):
            break
        entry = context.auction[jump_index]
        if not isinstance(entry.call, Bid):
            continue
        before_jump = replace(context, auction=context.auction[:jump_index], seat=entry.seat)
        if _systemic_preempt_opening_bid(before_jump) is None:
            continue
        observed = _context_for_observed_suit_call(before_jump, entry.call)
        if observed is not None and _is_jump_new_suit_overcall(observed, entry.call):
            return replace(context, auction=context.auction[jump_index:])
    return context


@dataclass(frozen=True)
class _PreemptResponsePolicy:
    after_opening: Mapping[str, int]
    inquiry: Bid
    notrump_game: Bid
    suit_games: Mapping[Denomination, Bid]
    preferred_fit_games: tuple[Bid, ...]
    new_suit_min_length: int
    unfitted_game_inquiry_suits: tuple[Denomination, ...]
    opening_partscores: Mapping[Bid, Bid]
    other_keep_contracts: tuple[Bid, ...]
    shortness_min_level: int
    shortness_max_length: int
    maximum_without_shortness: Bid
    ranking_contract: Bid


@cache
def _preempt_response_policy() -> _PreemptResponsePolicy:
    label = "two_level_preempt_response"
    value = _simulation_policy().get(label)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a table.")
    _require_keys(value, set(_PreemptResponsePolicy.__dataclass_fields__), label)

    def bid(raw: object) -> Bid:
        call = _parse_call(raw)
        if not isinstance(call, Bid):
            raise ValueError(f"{label} requires a bid, got {raw!r}.")
        return call

    def array(key: str) -> list[str]:
        raw = value[key]
        if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
            raise ValueError(f"{label}.{key} must be an array of strings.")
        return raw

    def integer(key: str, minimum: int, maximum: int) -> int:
        number = _parse_integer_condition(value, key, minimum, maximum)
        assert number is not None
        return number

    counts = value["after_opening"]
    raw_partscores = value["opening_partscores"]
    if not isinstance(counts, dict) or not isinstance(raw_partscores, dict):
        raise ValueError(f"{label} after_opening and opening_partscores must be tables.")
    _require_keys(counts, {"initial", "opener", "responder", "signoff"}, f"{label}.after_opening")
    for stage in counts:
        _parse_integer_condition(counts, stage, 1, 318)
    games = {call.denomination: call for call in map(bid, array("suit_games"))}
    if set(games) != set(_SUIT_ORDER):
        raise ValueError(f"{label}.suit_games must configure each suit.")

    return _PreemptResponsePolicy(
        counts, bid(value["inquiry"]), bid(value["notrump_game"]), games,
        tuple(map(bid, array("preferred_fit_games"))), integer("new_suit_min_length", 0, 13),
        tuple(_parse_suit(suit, 0) for suit in array("unfitted_game_inquiry_suits")),
        {bid(opening): bid(call) for opening, call in raw_partscores.items()},
        tuple(map(bid, array("other_keep_contracts"))),
        integer("shortness_min_level", 1, 7), integer("shortness_max_length", 0, 12),
        bid(value["maximum_without_shortness"]), bid(value["ranking_contract"]),
    )


def _two_level_preempt_stage(context: _PublicRuleContext) -> str | None:
    policy = _preempt_response_policy()
    calls = tuple(entry.call for entry in context.auction)
    opening_index = next((i for i, call in enumerate(calls) if call is not PassCall.PASS), len(calls))
    if opening_index == len(calls) or calls[opening_index] not in policy.opening_partscores:
        return None
    opening = calls[opening_index]
    assert isinstance(opening, Bid)
    following = calls[opening_index + 1:]
    count = len(following)
    if count == policy.after_opening["initial"]:
        return "initial"
    response = following[1] if count > 1 else None
    for stage in ("opener", "responder"):
        if count == policy.after_opening[stage] and response == policy.inquiry:
            return stage
    if (
        count == policy.after_opening["signoff"] and isinstance(response, Bid)
        and response.denomination not in (opening.denomination, Denomination.NOTRUMP)
        and not _is_game_bid(response)
        and context.auction_strength is not AuctionStrength.GAME_FORCING
    ):
        return "signoff"
    return None


def _two_level_preempt_signals(opening: Bid) -> tuple[PublicAuctionSignal, ...]:
    policy = _preempt_response_policy()
    partscore = policy.opening_partscores[opening]
    opening_game = policy.suit_games[opening.denomination]
    base = PublicAuctionSignal((), None, None, None, None, None, False, opening_call=opening)

    def signal(stage: str, call: Bid, **changes) -> PublicAuctionSignal:
        count = policy.after_opening["initial" if stage == "blocked_initial" else stage]
        return replace(
            base, call=call, after_opening_call_count=count, preempt_response_stage=stage, **changes,
        )

    signals = [signal("initial", policy.inquiry, establishes_one_round_force=True)]
    for stage, calls in (
        ("initial", (policy.notrump_game, opening_game)),
        ("opener", (partscore,)),
        ("responder", (partscore, opening_game, policy.notrump_game)),
    ):
        signals.extend(signal(stage, call) for call in calls)
    for level in range(opening.level, 8):
        for suit in _SUIT_ORDER:
            if suit is opening.denomination:
                continue
            call = Bid(level, suit)
            if call.order <= opening.order:
                continue
            if call.order <= policy.suit_games[suit].order:
                lengths = ((suit, policy.new_suit_min_length, None),)
                signals.append(signal("initial", call, suit_lengths=lengths))
                for stage in ("blocked_initial", "responder"):
                    signals.append(signal(
                        stage, call, sets_auction_strength=AuctionStrength.GAME_FORCING,
                        suit_lengths=lengths,
                    ))
            if level >= policy.shortness_min_level:
                signals.append(signal(
                    "opener", call,
                    sets_auction_strength=(
                        AuctionStrength.GAME_FORCING if call.order > partscore.order else None
                    ),
                    suit_lengths=((suit, None, policy.shortness_max_length),),
                ))
    signals.append(signal(
        "opener", policy.maximum_without_shortness, sets_auction_strength=AuctionStrength.GAME_FORCING,
        suit_lengths=tuple((suit, policy.shortness_max_length + 1, None) for suit in _SUIT_ORDER),
    ))
    return tuple(signals)


def _preempt_reply_signal(
    signal: PublicAuctionSignal, context: _PublicRuleContext, observed_call: Call,
) -> PublicAuctionSignal:
    if signal.preempt_response_stage != "opener" or not isinstance(observed_call, Bid):
        return signal
    policy = _preempt_response_policy()
    lengths = {suit: (minimum, maximum) for suit, minimum, maximum in signal.suit_lengths}
    standing = next(entry.call for entry in reversed(context.auction) if isinstance(entry.call, Bid))
    # Replay contexts may carry the final bidder's legal calls.
    for suit in _SUIT_ORDER:
        if any(
            standing.order < Bid(level, suit).order < observed_call.order
            for level in range(policy.shortness_min_level, observed_call.level + 1)
        ):
            minimum, maximum = lengths.get(suit, (None, None))
            lengths[suit] = (max(policy.shortness_max_length + 1, minimum or 0), maximum)
    return replace(signal, suit_lengths=tuple(
        (suit, minimum, maximum) for suit, (minimum, maximum) in lengths.items()
    ))


def _two_level_preempt_opener_reply(
    context: DecisionContext, opening: Bid, maximum: bool,
) -> Call:
    policy = _preempt_response_policy()
    ceiling = policy.opening_partscores[opening]
    short_calls = sorted(
        (
            call for call in context.legal_calls
            if isinstance(call, Bid) and call.denomination in _SUIT_ORDER
            and call.level >= policy.shortness_min_level
            and context.hand.shape[_SUIT_ORDER.index(call.denomination)] <= policy.shortness_max_length
            and (maximum or call.order <= ceiling.order)
        ),
        key=lambda call: call.order,
    )
    if short_calls:
        return short_calls[0]
    fallback = policy.maximum_without_shortness if maximum else ceiling
    return fallback if fallback in context.legal_calls else PassCall.PASS


def _cheapest_suit_bid(context: DecisionContext, suit: Denomination) -> Bid:
    return min(
        (call for call in context.legal_calls if isinstance(call, Bid) and call.denomination is suit),
        key=lambda call: call.order,
    )


def _two_level_preempt_response(context: DecisionContext, rule_id: str) -> Call | None:
    policy = _preempt_response_policy()
    stage = _two_level_preempt_stage(context)
    if stage is None:
        return None
    opening = next(entry.call for entry in context.auction if isinstance(entry.call, Bid))
    assert isinstance(opening, Bid)
    if stage == "signoff":
        return PassCall.PASS
    if stage == "opener":
        maximum_evaluator = context.preempt_maximum_evaluator
        if maximum_evaluator is None:
            raise RuntimeError(f"Rule {rule_id!r} requires a public-hand strength evaluator.")
        return _two_level_preempt_opener_reply(context, opening, maximum_evaluator())

    own_suits = tuple(
        suit for suit in _SUIT_ORDER
        if suit is not opening.denomination
        and context.hand.shape[_SUIT_ORDER.index(suit)] >= policy.new_suit_min_length
    )
    games: tuple[Call, ...] = tuple(
        call for call in (
            policy.notrump_game, policy.suit_games[opening.denomination],
            *(call for suit, call in policy.suit_games.items() if suit in own_suits),
        ) if call in context.legal_calls
    )
    if stage == "initial" and policy.inquiry in context.legal_calls:
        partscores: tuple[Call, ...] = (
            PassCall.PASS, *(_cheapest_suit_bid(context, suit) for suit in own_suits),
        )
        fitted_games = tuple(
            call for call in games
            if isinstance(call, Bid) and call in policy.preferred_fit_games
            and context.fit_states[call.denomination].private is PrivateFitState.FIT
        )
        evaluator = context.preempt_response_evaluator
        if evaluator is None:
            raise RuntimeError(f"Rule {rule_id!r} requires a minimum/maximum preempt evaluator.")
        minimum_game, maximum_partscore, best_game, best_partscore = evaluator(
            partscores, games, fitted_games or games, context.partner_hcp_range,
        )
        if best_game not in (fitted_games or games) or best_partscore not in partscores:
            raise RuntimeError(f"Simulation for rule {rule_id!r} returned unconfigured calls.")
        if minimum_game:
            if fitted_games:
                return best_game
            return policy.inquiry if any(
                context.hand.shape[_SUIT_ORDER.index(suit)] >= policy.new_suit_min_length
                for suit in policy.unfitted_game_inquiry_suits
            ) else policy.notrump_game
        return best_partscore if maximum_partscore else policy.inquiry

    if stage == "initial":
        candidates = (PassCall.PASS, *games)
    else:
        partscore = policy.opening_partscores[opening]
        standing = next(entry for entry in reversed(context.auction) if isinstance(entry.call, Bid))
        keep_contract = (
            _same_partnership(standing.seat, context.seat)
            and standing.call in (partscore, *policy.other_keep_contracts)
        )
        candidates = (
            *((partscore,) if partscore in context.legal_calls else ()),
            *((PassCall.PASS,) if keep_contract else ()),
            *games,
        )
        if not candidates:
            return PassCall.PASS
    direct_evaluator = context.simulation_evaluator
    if direct_evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
    winner = direct_evaluator(candidates)
    if winner not in candidates:
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    if isinstance(winner, Bid) and winner.denomination in own_suits:
        return _cheapest_suit_bid(context, winner.denomination)
    return winner


def _one_round_force_response_calls(context: DecisionContext, rule_id: str) -> tuple[Call, ...]:
    major_games = {
        Denomination.HEARTS: Bid(4, Denomination.HEARTS),
        Denomination.SPADES: Bid(4, Denomination.SPADES),
    }
    minor_games = {
        Denomination.CLUBS: Bid(5, Denomination.CLUBS),
        Denomination.DIAMONDS: Bid(5, Denomination.DIAMONDS),
    }
    major_fits = [
        major_games[suit]
        for suit in (Denomination.HEARTS, Denomination.SPADES)
        if context.fit_states[suit].private is PrivateFitState.FIT
    ]
    if major_fits:
        candidates = major_fits
    else:
        minor_fits = [
            minor_games[suit]
            for suit in (Denomination.CLUBS, Denomination.DIAMONDS)
            if context.fit_states[suit].private is PrivateFitState.FIT
        ]
        candidates = [
            *minor_fits,
            Bid(3, Denomination.NOTRUMP),
        ]
    return (_opening_major_rebid(context, rule_id), *(
        call for call in candidates if call in context.legal_calls
    ))


def _jump_to_game_in_gf(
    context: DecisionContext,
    rule_id: str,
) -> Call | None:
    three_nt = Bid(3, Denomination.NOTRUMP)
    game_calls_by_suit = {
        Denomination.HEARTS: Bid(4, Denomination.HEARTS),
        Denomination.SPADES: Bid(4, Denomination.SPADES),
        Denomination.CLUBS: Bid(5, Denomination.CLUBS),
        Denomination.DIAMONDS: Bid(5, Denomination.DIAMONDS),
    }
    game_calls_by_suit = {
        suit: call for suit, call in game_calls_by_suit.items()
        if not any(
            context.has_tag(seat, f"game_force_exclude_{_SUIT_NAMES[suit]}")
            for seat in (context.seat, context.seat.next.next)
        )
    }
    private_fits = {
        suit
        for suit, assessment in context.fit_states.items()
        if suit in game_calls_by_suit and assessment.private is PrivateFitState.FIT
    }
    major_fits = private_fits.intersection(
        {Denomination.HEARTS, Denomination.SPADES}
    )
    possible_major_fits = set()
    for suit in (Denomination.HEARTS, Denomination.SPADES):
        if suit not in game_calls_by_suit:
            continue
        assessment = context.fit_states.get(suit, SuitFitAssessment())
        own_length = context.hand.shape[_SUIT_ORDER.index(suit)]
        if (
            assessment.private is PrivateFitState.NOT_YET_KNOWN
            and assessment.public is not PublicFitState.FIT_REJECTED
            and own_length + assessment.partner_length.minimum >= 7
            and own_length + assessment.partner_length.maximum >= 8
        ):
            possible_major_fits.add(suit)
    minor_fits = private_fits.intersection(
        {Denomination.CLUBS, Denomination.DIAMONDS}
    )
    major_game_candidates = sorted(
        (game_calls_by_suit[suit] for suit in major_fits | possible_major_fits),
        key=lambda call: call.order,
    )
    if context.game_reached:
        legal_major_games = [
            call for call in major_game_candidates if call in context.legal_calls
        ]
        current_contract = next(
            (
                entry
                for entry in reversed(context.auction)
                if isinstance(entry.call, Bid)
            ),
            None,
        )
        current_contract_is_known_major_fit = (
            current_contract is not None
            and isinstance(current_contract.call, Bid)
            and _same_partnership(current_contract.seat, context.seat)
            and _is_game_bid(current_contract.call)
            and current_contract.call.denomination in major_fits
        )
        if (
            (
                current_contract_is_known_major_fit
                or any(call.denomination in possible_major_fits for call in legal_major_games)
            )
            and PassCall.PASS in context.legal_calls
        ):
            simulation_candidates = [PassCall.PASS, *legal_major_games]
            if len(simulation_candidates) == 1:
                return PassCall.PASS
            if context.simulation_evaluator is None:
                raise RuntimeError(
                    f"Rule {rule_id!r} requires a simulation evaluator."
                )
            call = context.simulation_evaluator(simulation_candidates)
            if call not in simulation_candidates:
                raise RuntimeError(
                    f"Simulation for rule {rule_id!r} returned "
                    f"unconfigured call {call!s}."
                )
            return call
        if legal_major_games:
            return legal_major_games[0]
        return PassCall.PASS if PassCall.PASS in context.legal_calls else None
    notrump = [three_nt] if three_nt in context.legal_calls and _can_bid_notrump(context) else []
    game_calls = [*notrump, *game_calls_by_suit.values()]
    if major_fits:
        candidates = major_game_candidates
    elif minor_fits:
        candidates = [
            *notrump,
            *major_game_candidates,
            *(
                game_calls_by_suit[suit]
                for suit in (Denomination.CLUBS, Denomination.DIAMONDS)
                if suit in minor_fits
            ),
        ]
    else:
        candidates = [*notrump, *major_game_candidates]
    legal_candidates = [
        call for call in candidates if call in context.legal_calls
    ]
    if (
        _is_defending_doubled_contract(context)
        and PassCall.PASS in context.legal_calls
    ):
        if not major_fits:
            legal_candidates = [
                *legal_candidates,
                *(
                    call
                    for suit in _possible_fit_suits(context)
                    if suit in game_calls_by_suit
                    and (call := game_calls_by_suit[suit]) in context.legal_calls
                    and call not in legal_candidates
                ),
            ]
        if not legal_candidates:
            legal_candidates = [
                call for call in game_calls if call in context.legal_calls
            ][:1]
        simulation_candidates = [PassCall.PASS, *legal_candidates]
        if len(simulation_candidates) == 1:
            return PassCall.PASS
        if context.simulation_evaluator is None:
            raise RuntimeError(
                f"Rule {rule_id!r} requires a simulation evaluator."
            )
        call = context.simulation_evaluator(simulation_candidates)
        if call not in simulation_candidates:
            raise RuntimeError(
                f"Simulation for rule {rule_id!r} returned "
                f"unconfigured call {call!s}."
            )
        return call
    if ((minor_fits and not major_fits) or possible_major_fits) and legal_candidates:
        if len(legal_candidates) == 1:
            return legal_candidates[0]
        if context.simulation_evaluator is None:
            raise RuntimeError(
                f"Rule {rule_id!r} requires a simulation evaluator."
            )
        call = context.simulation_evaluator(legal_candidates)
        if call not in legal_candidates and (
            call is not PassCall.PASS or call not in context.legal_calls
        ):
            raise RuntimeError(
                f"Simulation for rule {rule_id!r} returned "
                f"unconfigured call {call!s}."
            )
        return call
    if not legal_candidates:
        legal_candidates = [
            call for call in game_calls if call in context.legal_calls
        ]
    if legal_candidates:
        return legal_candidates[0]
    return PassCall.PASS if PassCall.PASS in context.legal_calls else None


def _possible_fit_suits(context: DecisionContext) -> list[Denomination]:
    # Unconfirmed suits where partner could still hold the 8th card with at
    # most 4 cards and we hold 4+: not rejected, not bid by the opponents.
    opponent_suits = {
        entry.call.denomination
        for entry in context.auction
        if isinstance(entry.call, Bid)
        and not _same_partnership(entry.seat, context.seat)
    }
    suits = []
    for suit in (
        Denomination.SPADES,
        Denomination.HEARTS,
        Denomination.DIAMONDS,
        Denomination.CLUBS,
    ):
        assessment = context.fit_states[suit]
        own_length = context.hand.shape[_SUIT_ORDER.index(suit)]
        needed = 8 - own_length
        if (
            assessment.private is PrivateFitState.NOT_YET_KNOWN
            and suit not in opponent_suits
            and own_length >= 4
            and needed <= assessment.partner_length.maximum
        ):
            suits.append(suit)
    return suits


def _is_defending_doubled_contract(context: _PublicRuleContext) -> bool:
    last = next(
        (entry for entry in reversed(context.auction) if entry.call is not PassCall.PASS),
        None,
    )
    if last is None:
        return False
    same_side = _same_partnership(last.seat, context.seat)
    return (last.call is DoubleCall.DOUBLE and same_side) or (
        last.call is RedoubleCall.REDOUBLE and not same_side
    )


def _is_game_bid(call: Bid) -> bool:
    minimum_levels = {
        Denomination.NOTRUMP: 3,
        Denomination.HEARTS: 4,
        Denomination.SPADES: 4,
        Denomination.CLUBS: 5,
        Denomination.DIAMONDS: 5,
    }
    return call.level >= minimum_levels[call.denomination]


def _matches_partner_opening(
    context: _PublicRuleContext,
    opening_calls: frozenset[Bid] | None,
    require_uncontested: bool,
    require_unpassed_responder: bool,
) -> bool:
    if opening_calls is None:
        return True
    opening_index = next(
        (
            index
            for index, entry in enumerate(context.auction)
            if entry.call is not PassCall.PASS
        ),
        None,
    )
    if opening_index is None:
        return False
    opening_entry = context.auction[opening_index]
    if (
        not isinstance(opening_entry.call, Bid)
        or opening_entry.call not in opening_calls
        or not _same_partnership(opening_entry.seat, context.seat)
    ):
        return False
    if require_uncontested and any(
        entry.call is not PassCall.PASS
        and not _same_partnership(entry.seat, opening_entry.seat)
        for entry in context.auction[opening_index + 1 :]
    ):
        return False
    if (
        require_unpassed_responder
        and not _is_unpassed_responder(context, opening_index)
    ):
        return False
    return True


def _is_unpassed_responder(
    context: _PublicRuleContext,
    opening_index: int | None = None,
) -> bool:
    if context.responder_unpassed_override is not None:
        return context.responder_unpassed_override
    if opening_index is None:
        opening_index = next(
            (
                index
                for index, entry in enumerate(context.auction)
                if entry.call is not PassCall.PASS
            ),
            None,
        )
    if opening_index is None:
        return False
    responder = context.auction[opening_index].seat.next.next
    return not any(
        entry.seat is responder and entry.call is PassCall.PASS
        for entry in context.auction[:opening_index]
    )


def _matches_opponent_opening(
    context: _PublicRuleContext,
    opening_calls: frozenset[Bid] | None,
    position: str = "direct",
) -> bool:
    if opening_calls is None:
        return True
    opening = _opponent_opening(context)
    if opening is None and position != "direct":
        opening = _balancing_opponent_opening(context)
    return opening is not None and opening in opening_calls


def _balancing_opponent_opening(context: _PublicRuleContext) -> Bid | None:
    if len(context.auction) < 3:
        return None
    opening_entry, *passes = context.auction[-3:]
    if (
        not isinstance(opening_entry.call, Bid)
        or any(entry.call is not PassCall.PASS for entry in passes)
        or _same_partnership(opening_entry.seat, context.seat)
    ):
        return None
    if sum(isinstance(entry.call, Bid) for entry in context.auction) != 1:
        return None
    return opening_entry.call


def _opponent_opening(context: _PublicRuleContext) -> Bid | None:
    if not context.auction:
        return None
    last_entry = context.auction[-1]
    last_call = last_entry.call
    if (
        not isinstance(last_call, Bid)
        or last_entry.seat.next is not context.seat
        or _same_partnership(last_entry.seat, context.seat)
    ):
        return None
    contract_bids = [
        entry for entry in context.auction if isinstance(entry.call, Bid)
    ]
    if len(contract_bids) != 1 or contract_bids[0] != last_entry:
        return None
    return last_call


@cache
def _notrump_stopper_tags() -> tuple[tuple[str, Denomination, bool], ...]:
    return tuple(
        (tag, _parse_suit(config["suit"], 0), config.get("first_only", False))
        for tag, config in _simulation_policy()["notrump_stoppers"].items()
    )


def _required_notrump_stoppers(context: _PublicRuleContext) -> tuple[Denomination, ...]:
    tags = context.public_tags.get(context.seat, frozenset()) | context.public_tags.get(
        context.seat.next.next, frozenset()
    )
    return tuple(
        suit for tag, suit, first_only in _notrump_stopper_tags()
        if tag in tags and (not first_only or not any(
            isinstance(entry.call, Bid)
            and entry.call.denomination is Denomination.NOTRUMP
            and _same_partnership(entry.seat, context.seat)
            for entry in context.auction
        ))
    )


def _can_bid_notrump(context: DecisionContext) -> bool:
    required = _required_notrump_stoppers(context)
    if not required:
        return True
    if context.hand.suit_honors is None:
        raise ValueError("The notrump bid requires suit honors to check its stoppers.")
    return all(
        _has_stopper(
            context.hand.suit_honors[_SUIT_ORDER.index(suit)],
            context.hand.shape[_SUIT_ORDER.index(suit)],
        )
        for suit in required
    )


def _notrump_stopper_dealer_condition(context: _PublicRuleContext) -> DealerCallCondition:
    return DealerCallCondition(tuple(
        _dealer_stopper_expression(_SEAT_NAMES[context.seat], suit)
        for suit in _required_notrump_stoppers(context)
    ), selects_call=True)


_STOPPER_HONORS = (("A", 0), ("K", 2), ("Q", 3), ("J", 4))
_HALF_STOPPER_HONORS = (("A", 0), ("K", 0), ("Q", 2), ("J", 3), ("T", 4))


def _has_stopper(
    honors: str,
    suit_length: int,
    *,
    half: bool = False,
    intermediates: str = "",
) -> bool:
    requirements = _HALF_STOPPER_HONORS if half else _STOPPER_HONORS
    return suit_length >= 5 or any(
        rank in (intermediates if rank == "T" else honors) and (not minimum or suit_length >= minimum)
        for rank, minimum in requirements
    )


def _dealer_stopper_expression(
    seat_name: str,
    suit: Denomination,
    *,
    half: bool = False,
) -> str:
    length = f"{_SUIT_NAMES[suit]}({seat_name})"
    suit_code = _SUIT_CARD_CODES[suit]
    requirements = _HALF_STOPPER_HONORS if half else _STOPPER_HONORS
    alternatives = []
    for rank, minimum in requirements:
        honor = f"hascard({seat_name}, {rank}{suit_code})"
        alternatives.append(f"(({length} >= {minimum}) && {honor})" if minimum else honor)
    alternatives.append(f"({length} >= 5)")
    return "(" + " || ".join(alternatives) + ")"


def _outside_majors_qualify(
    shape: tuple[int, int, int, int],
    suit: Denomination,
    maximum_length: int | None,
) -> bool:
    if maximum_length is None:
        return True
    return all(
        shape[index] <= maximum_length
        for index, major in ((0, Denomination.SPADES), (1, Denomination.HEARTS))
        if major is not suit
    )


def _parse_hcp_range(
    raw_min: object,
    raw_max: object,
) -> tuple[int | None, int | None]:
    if raw_min is None:
        min_hcp = None
    elif (
        isinstance(raw_min, int)
        and not isinstance(raw_min, bool)
        and 0 <= raw_min <= 37
    ):
        min_hcp = raw_min
    else:
        raise ValueError("min_hcp must be an integer from 0 to 37.")

    if raw_max is None:
        max_hcp = None
    elif (
        isinstance(raw_max, int)
        and not isinstance(raw_max, bool)
        and 0 <= raw_max <= 37
    ):
        max_hcp = raw_max
    else:
        raise ValueError("max_hcp must be an integer from 0 to 37.")

    if min_hcp is not None and max_hcp is not None and min_hcp > max_hcp:
        raise ValueError("min_hcp cannot be greater than max_hcp.")
    return min_hcp, max_hcp


def _dealer_call_condition(
    modules: Sequence[BiddingModule],
    fallback: Call | OutOfBookDecision,
    context: _PublicRuleContext,
    observed_call: Call,
    system_name: str,
    pass_unresolved_forcing: bool = False,
) -> DealerCallCondition:
    forced_pass = context.one_round_forcing and observed_call is PassCall.PASS
    explicit_forcing_pass = forced_pass and any(
        rule.allow_forcing_pass and rule.condition.matches_public_context(context)
        for module in modules for rule in module.rules
    )
    if forced_pass and not (pass_unresolved_forcing or explicit_forcing_pass):
        raise ValueError("A pass contradicts the one-round forcing bid.")
    if explicit_forcing_pass:
        context = replace(context, legal_calls=context.legal_calls - {PassCall.PASS})
    expressions: list[str] = []
    continuation = _uncontested_continuation_context(context, modules)
    if _is_forced_passed_continuation(context, continuation):
        for module in modules:
            module_context = module._context_for_activation(context)
            if not _matches_module_opening(module_context, module):
                continue
            constraint = _public_signal_dealer_condition(
                tuple(signal for signal in module.public_signals if signal.dealer_constraint_only),
                module_context, observed_call,
            )
            if constraint is not None:
                expressions.extend(constraint.expressions)
        for module in modules:
            if not any(signal.continuation_responder_passed for signal in module.public_signals):
                continue
            condition = module.dealer_call_condition(
                context, observed_call, explicit_forcing_pass=explicit_forcing_pass,
            )
            expressions.extend(condition.expressions)
            if condition.impossible:
                raise ValueError(f"Call {observed_call!s} is inconsistent with the {system_name!r} system.")
            if condition.selects_call:
                return DealerCallCondition(tuple(expressions), selects_call=True)
    context = continuation
    order = _auction_rule_order(context, modules, descriptions=True)
    modules = order.modules
    for module in modules:
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        constraint = _public_signal_dealer_condition(
            tuple(signal for signal in module.public_signals if signal.dealer_constraint_only),
            module_context,
            observed_call,
        )
        if constraint is not None:
            expressions.extend(constraint.expressions)
    for module in order.selectable_modules():
        if _matches_module_opening(context, module) and any(
            rule._action is _RuleAction.PASS_BLAST_INVITE and rule.condition.matches_public_context(context)
            for rule in module.rules
        ) and (
            _pass_blast_notrump_ambiguous(context, modules, observed_call)
        ):
            condition = DealerCallCondition(selects_call=True)
        else:
            condition = module.dealer_call_condition(
                context, observed_call, explicit_forcing_pass=explicit_forcing_pass,
            )
        expressions.extend(
            expression for expression in condition.expressions
            if expression not in expressions
        )
        if condition.impossible:
            raise ValueError(
                f"Call {observed_call!s} is inconsistent with the "
                f"{system_name!r} system."
            )
        if condition.selects_call:
            return DealerCallCondition(tuple(expressions), selects_call=True)

    if explicit_forcing_pass and not pass_unresolved_forcing:
        raise ValueError("A pass contradicts the one-round forcing bid.")
    if (
        fallback is OutOfBookDecision.OUT_OF_BOOK
        or fallback == observed_call
        or (pass_unresolved_forcing and context.one_round_forcing)
    ):
        return DealerCallCondition(tuple(expressions))
    raise ValueError(
        f"Call {observed_call!s} is inconsistent with the {system_name!r} system."
    )


def _parse_fallback(value: object) -> Call | OutOfBookDecision:
    if isinstance(value, str) and value.upper() == OutOfBookDecision.OUT_OF_BOOK.value:
        return OutOfBookDecision.OUT_OF_BOOK
    return _parse_call(value)


def _parse_call(value: object) -> Call:
    if not isinstance(value, str):
        raise ValueError(f"Invalid auction call: {value!r}.")
    normalized = value.strip().upper()
    if normalized in ("P", "PASS"):
        return PassCall.PASS
    if normalized in ("X", "DOUBLE"):
        return DoubleCall.DOUBLE
    if normalized in ("XX", "REDOUBLE"):
        return RedoubleCall.REDOUBLE
    if len(normalized) < 2 or normalized[0] not in "1234567":
        raise ValueError(f"Invalid auction call: {value!r}.")
    try:
        return Bid(int(normalized[0]), Denomination(normalized[1:]))
    except ValueError as error:
        raise ValueError(f"Invalid auction call: {value!r}.") from error


def _parse_auction_pattern_call(value: object) -> AuctionPatternCall:
    if isinstance(value, str) and value.strip().upper() == "ANY_BID":
        return AuctionPatternToken.ANY_BID
    return _parse_call(value)


def _auction_call_pattern_matches(
    pattern: Sequence[AuctionPatternCall],
    calls: Sequence[Call],
) -> bool:
    return len(pattern) == len(calls) and all(
        isinstance(call, Bid)
        if expected is AuctionPatternToken.ANY_BID
        else call == expected
        for expected, call in zip(pattern, calls, strict=True)
    )


def _out_of_book_mode(config: dict[str, object]) -> str:
    if config.get("schema_version") == 1:
        return "never"
    mode = config.get("out_of_book")
    if mode not in ("never", "when_no_rule_matches"):
        raise ValueError(
            "System out_of_book must be 'never' or 'when_no_rule_matches'."
        )
    return mode


def _validate_metadata(config: dict[str, object]) -> tuple[str, str, str]:
    if (
        not isinstance(config["schema_version"], int)
        or isinstance(config["schema_version"], bool)
        or config["schema_version"] not in (1, 2)
    ):
        raise ValueError("Only schema_version 1 or 2 is supported.")
    system_id = config.get("id")
    version = config.get("version")
    name = config.get("name")
    if (
        not isinstance(system_id, str)
        or not system_id.strip()
        or not isinstance(version, str)
        or not version.strip()
        or not isinstance(name, str)
        or not name.strip()
    ):
        raise ValueError("System/module id, version, and name must be non-empty strings.")
    return system_id, version, name


def _is_passout_seat(auction: Sequence[AuctionEntry]) -> bool:
    trailing_passes = 0
    for entry in reversed(auction):
        if entry.call is not PassCall.PASS:
            break
        trailing_passes += 1
    has_contract_bid = any(isinstance(entry.call, Bid) for entry in auction)
    return trailing_passes == (2 if has_contract_bid else 3)


_SEAT_NAMES = {
    Seat.NORTH: "north",
    Seat.EAST: "east",
    Seat.SOUTH: "south",
    Seat.WEST: "west",
}
_SUIT_ORDER = (
    Denomination.SPADES,
    Denomination.HEARTS,
    Denomination.DIAMONDS,
    Denomination.CLUBS,
)
_SUIT_NAMES = {
    Denomination.SPADES: "spades",
    Denomination.HEARTS: "hearts",
    Denomination.DIAMONDS: "diamonds",
    Denomination.CLUBS: "clubs",
}
_SUIT_CARD_CODES = {
    Denomination.SPADES: "S",
    Denomination.HEARTS: "H",
    Denomination.DIAMONDS: "D",
    Denomination.CLUBS: "C",
}


def _preempt_suit_qualifies(hand: HandProfile, suit: Denomination) -> bool:
    if hand.suit_hcp is None:
        raise ValueError(
            "This bidding rule requires per-suit HCP, which is unavailable "
            "in this hand profile."
        )
    if hand.suit_honors is None or hand.suit_intermediates is None:
        raise ValueError(
            "This bidding rule requires per-suit honor and intermediate ranks, "
            "which are unavailable in this hand profile."
        )
    index = _SUIT_ORDER.index(suit)
    if hand.shape[index] < 6:
        return False
    suit_hcp = hand.suit_hcp[index]
    honors = hand.suit_honors[index]
    intermediates = hand.suit_intermediates[index]
    return (
        suit_hcp >= hand.hcp - suit_hcp
        or suit_hcp >= 5
        or (
            any(rank in honors for rank in "AKQ")
            and int("J" in honors) + len(intermediates) >= 2
        )
    )


def _longest_preempt_suit(
    hand: HandProfile,
    tie_order: tuple[Denomination, ...],
) -> Denomination | None:
    qualifying_suits = [
        suit for suit in _SUIT_ORDER if _preempt_suit_qualifies(hand, suit)
    ]
    if not qualifying_suits:
        return None
    return min(
        qualifying_suits,
        key=lambda suit: (
            -hand.shape[_SUIT_ORDER.index(suit)],
            tie_order.index(suit),
        ),
    )


def _preempt_suit_qualifies_dealer_expression(
    seat_name: str,
    suit: Denomination,
) -> str:
    suit_name = _SUIT_NAMES[suit]
    suit_code = _SUIT_CARD_CODES[suit]
    suit_hcp = f"hcp({seat_name}, {suit_name})"
    top_honors = " || ".join(
        f"hascard({seat_name}, {rank}{suit_code})" for rank in "AKQ"
    )
    low_honor_pairs = " || ".join(
        "("
        + " && ".join(
            f"hascard({seat_name}, {rank}{suit_code})"
            for rank in pair
        )
        + ")"
        for pair in ("JT", "J9", "T9")
    )
    return (
        f"(({suit_name}({seat_name}) >= 6) && "
        f"(({suit_hcp} >= (hcp({seat_name}) - {suit_hcp})) || "
        f"({suit_hcp} >= 5) || "
        f"(({top_honors}) && ({low_honor_pairs}))))"
    )


def _longest_preempt_suit_dealer_expressions(
    seat_name: str,
    selected_suit: Denomination,
    tie_order: tuple[Denomination, ...],
) -> tuple[str, ...]:
    selected_length = f"{_SUIT_NAMES[selected_suit]}({seat_name})"
    expressions = [
        _preempt_suit_qualifies_dealer_expression(seat_name, selected_suit)
    ]
    for other_suit in _SUIT_ORDER:
        if other_suit is selected_suit:
            continue
        other_length = f"{_SUIT_NAMES[other_suit]}({seat_name})"
        length_comparison = (
            f"({other_length} >= {selected_length})"
            if tie_order.index(other_suit) < tie_order.index(selected_suit)
            else f"({other_length} > {selected_length})"
        )
        expressions.append(
            "!("
            + _preempt_suit_qualifies_dealer_expression(seat_name, other_suit)
            + f" && {length_comparison})"
        )
    return tuple(expressions)


def _parse_shape(value: object) -> tuple[int, int, int, int]:
    if (
        not isinstance(value, str)
        or len(value) != 4
        or not value.isascii()
        or not value.isdigit()
    ):
        raise ValueError("Each shape must be a four-digit string such as '4333'.")
    shape = tuple(int(length) for length in value)
    if tuple(sorted(shape, reverse=True)) != shape or sum(shape) != 13:
        raise ValueError(f"Shape {value!r} must be descending and total 13.")
    return shape[0], shape[1], shape[2], shape[3]


def _require_keys(config: dict[str, object], expected: set[str], context: str) -> None:
    actual = set(config)
    missing = expected - actual
    unknown = actual - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing keys: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown keys: {', '.join(sorted(unknown))}")
        raise ValueError(f"Invalid {context} ({'; '.join(details)}).")
