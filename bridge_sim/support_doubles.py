"""Support-double auction rules and simulated responder continuations."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from .model import Bid, Call, Denomination, DoubleCall, PassCall, RedoubleCall
from .systems import (
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    PublicAuctionSignal,
    RuleCondition,
    _has_stopper,
)


_SUITS = (Denomination.SPADES, Denomination.HEARTS, Denomination.DIAMONDS, Denomination.CLUBS)
_P = PassCall.PASS
_X = DoubleCall.DOUBLE
_XX = RedoubleCall.REDOUBLE


def _bid(level: int, suit: Denomination) -> Bid:
    return Bid(level, suit)


def _auctions():
    for opening_suit in (Denomination.CLUBS, Denomination.DIAMONDS, Denomination.HEARTS):
        opening = _bid(1, opening_suit)
        for major in (Denomination.HEARTS, Denomination.SPADES):
            response = _bid(1, major)
            if response.order <= opening.order:
                continue
            left_calls: list[Call] = [_P, _X]
            left_calls.extend(
                _bid(1, suit) for suit in _SUITS
                if opening.order < _bid(1, suit).order < response.order
            )
            for left in left_calls:
                for right in (_X, *(
                    _bid(level, suit)
                    for level in (1, 2)
                    for suit in (*reversed(_SUITS), Denomination.NOTRUMP)
                    if response.order < _bid(level, suit).order < _bid(2, major).order
                )):
                    yield opening, left, response, right, major
        if opening_suit in (Denomination.CLUBS, Denomination.DIAMONDS):
            for overcall, major in (
                (_bid(1, Denomination.HEARTS), Denomination.SPADES),
                (_bid(1, Denomination.SPADES), Denomination.HEARTS),
            ):
                for level in (1, 2):
                    for suit in (*reversed(_SUITS), Denomination.NOTRUMP):
                        right = _bid(level, suit)
                        if overcall.order < right.order < _bid(2, major).order:
                            yield opening, overcall, _X, right, major


@lru_cache(maxsize=1)
def support_auction_prefixes() -> frozenset[tuple[Call, ...]]:
    return frozenset((opening, left, response, right) for opening, left, response, right, _ in _auctions())


def _opponent_suits(left: Call, right: Call, major: Denomination) -> tuple[Denomination, ...]:
    suits = tuple(dict.fromkeys(
        bid.denomination for bid in (left, right)
        if isinstance(bid, Bid) and bid.denomination is not Denomination.NOTRUMP
    ))
    if not suits and left is _X and right is _X and major is Denomination.HEARTS:
        return (Denomination.SPADES,)
    return suits


def _stopper_suits(left: Call, right: Call, major: Denomination) -> tuple[Denomination, ...]:
    if isinstance(left, Bid) and left.denomination is not Denomination.NOTRUMP:
        return (left.denomination,)
    return _opponent_suits(left, right, major)


def _cue(opening: Bid, major: Denomination, left: Call, right: Call) -> Bid | None:
    standing = right if isinstance(right, Bid) else _bid(1, major)
    if not isinstance(standing, Bid):
        raise RuntimeError("A support-double auction must have a standing bid.")
    suits = _stopper_suits(left, right, major)
    candidates = [
        _bid(level, suit) for level in range(1, 5) for suit in suits
        if suit is not major
        and _bid(level, suit).order > standing.order
    ]
    if candidates:
        return min(candidates, key=lambda bid: bid.order)
    if suits:
        return None
    if right is _X and opening.denomination in (Denomination.CLUBS, Denomination.DIAMONDS):
        return _bid(2, Denomination.SPADES) if major is Denomination.HEARTS else _bid(3, Denomination.HEARTS)
    return None


def build_rules() -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    rules = []
    for index, (opening, left, response, right, _) in enumerate(_auctions()):
        support = _XX if right is _X else _X
        prefix = (left, response, right, support, _P)
        rules.append(BiddingRule(
            f"support-{index}-response",
            RuleCondition(opening_call=opening, after_opening_calls=prefix),
            (), support_double_response=True,
        ))
    return rules, []


def _auction_details(context: DecisionContext) -> tuple[Bid, Call, Call, Denomination]:
    start = next(
        index for index, entry in enumerate(context.auction)
        if entry.call is not _P
    )
    opening, left, response, right = (entry.call for entry in context.auction[start:start + 4])
    if not isinstance(opening, Bid):
        raise RuntimeError("Support-double auction has no opening bid.")
    if isinstance(response, Bid):
        major = response.denomination
    elif response is _X and isinstance(left, Bid):
        major = Denomination.SPADES if left.denomination is Denomination.HEARTS else Denomination.HEARTS
    else:
        raise RuntimeError("Support-double auction has no shown major.")
    return opening, left, right, major


def _stoppers(context: DecisionContext, suits: Sequence[Denomination]) -> bool:
    if not suits:
        return True
    if context.hand.suit_honors is None:
        raise ValueError("Support-double notrump decisions require suit honors.")
    return all(
        _has_stopper(
            context.hand.suit_honors[_SUITS.index(suit)],
            context.hand.shape[_SUITS.index(suit)],
        )
        for suit in suits
    )


def choose_response(context: DecisionContext, rule_id: str) -> Call:
    opening, left, right, major = _auction_details(context)
    opponents = _opponent_suits(left, right, major)
    cue = _cue(opening, major, left, right)
    hand = context.hand
    lengths = dict(zip(_SUITS, hand.shape, strict=True))
    balanced = hand.canonical_shape in ((4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2))
    stopped = _stoppers(context, _stopper_suits(left, right, major))
    notrump_suitable = (balanced and stopped) or (
        not opponents
        and (
            isinstance(right, Bid) and right.denomination is Denomination.NOTRUMP
            or opening.denomination is Denomination.HEARTS
        )
    )

    major_partscore = _bid(2, major)
    partscores: list[Call] = [major_partscore]
    if _P in context.legal_calls:
        partscores.append(_P)
    minor_length = (
        5 if opening.denomination is Denomination.CLUBS
        else 3 if opening.denomination is Denomination.DIAMONDS
        else None
    )
    minor_partscore = None
    if (
        minor_length is not None and opening.denomination not in opponents
        and lengths[opening.denomination] >= minor_length
    ):
        minor_partscore = next((
            _bid(level, opening.denomination) for level in (2, 3)
            if _bid(level, opening.denomination) in context.legal_calls
        ), None)
        if minor_partscore is not None:
            partscores.append(minor_partscore)
    for suit in _SUITS:
        if suit in (opening.denomination, major, *opponents):
            continue
        action = next((
            _bid(level, suit) for level in (1, 2, 3)
            if _bid(level, suit) in context.legal_calls and _bid(level, suit) != cue
        ), None)
        if action is not None and lengths[suit] >= (4 if action.level == 1 else 5):
            partscores.append(action)

    games: list[Call] = [_bid(3, Denomination.NOTRUMP)]
    if lengths[major] >= 5:
        games.insert(0, _bid(4, major))
    if minor_partscore is not None:
        games.append(_bid(5, opening.denomination))
    evaluator = context.preempt_response_evaluator
    if evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a pass-blast-invite simulation evaluator.")
    game_wins, partscore_wins, best_game, best_partscore = evaluator(
        tuple(partscores), tuple(games), tuple(games), context.partner_hcp_range,
    )
    if best_game not in games or best_partscore not in partscores:
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    if game_wins:
        if best_game != _bid(3, Denomination.NOTRUMP) or notrump_suitable:
            return best_game
        alternatives = tuple(game for game in games if game != best_game)
        if len(alternatives) == 1:
            return alternatives[0]
        if alternatives:
            if context.simulation_evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
            choice = context.simulation_evaluator(alternatives)
            if choice not in alternatives:
                raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
            return choice
        if cue is not None:
            return cue
        return _bid(3, Denomination.NOTRUMP)
    if partscore_wins:
        return best_partscore
    if best_game == _bid(4, major):
        return _bid(3, major)
    if opening.denomination is Denomination.DIAMONDS and minor_partscore is not None:
        return _bid(3, Denomination.DIAMONDS)
    if opening.denomination is Denomination.CLUBS and minor_partscore is not None:
        if balanced and stopped:
            if context.simulation_evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
            choices = (_bid(3, Denomination.CLUBS), _bid(2, Denomination.NOTRUMP))
            choice = context.simulation_evaluator(choices)
            if choice not in choices:
                raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
            return choice
        return _bid(3, Denomination.CLUBS)
    if balanced and stopped:
        return _bid(2, Denomination.NOTRUMP)
    if lengths[major] >= 5:
        return _bid(3, major)
    return best_partscore


def response_dealer_condition(context: DecisionContext, observed_call: Call) -> DealerCallCondition:
    return DealerCallCondition(selects_call=observed_call is _P)
