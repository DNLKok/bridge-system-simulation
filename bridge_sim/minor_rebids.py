"""Simulated responses to opener's diamond-club rebid."""

from __future__ import annotations

from functools import lru_cache

from .model import Bid, Call, Denomination, DoubleCall, PassCall, RedoubleCall
from .systems import (
    AuctionStrength,
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    PrivateFitState,
    PublicAuctionSignal,
    RuleCondition,
    _SEAT_NAMES,
)

_C = Denomination.CLUBS
_D = Denomination.DIAMONDS
_NT = Denomination.NOTRUMP
_P = PassCall.PASS


@lru_cache(maxsize=1)
def build_rules() -> tuple[tuple[BiddingRule, ...], tuple[PublicAuctionSignal, ...]]:
    from .support_doubles import _auctions

    one_diamond, two_clubs = Bid(1, _D), Bid(2, _C)
    prefixes: set[tuple[Call, ...]] = {
        (left, response, _P, two_clubs, _P)
        for left, response in (
            (_P, Bid(1, Denomination.HEARTS)),
            (_P, Bid(1, Denomination.SPADES)),
            (_P, Bid(1, _NT)),
            (DoubleCall.DOUBLE, Bid(1, Denomination.HEARTS)),
            (DoubleCall.DOUBLE, Bid(1, Denomination.SPADES)),
            (DoubleCall.DOUBLE, Bid(1, _NT)),
            (Bid(1, Denomination.HEARTS), Bid(1, Denomination.SPADES)),
            (Bid(1, Denomination.HEARTS), Bid(1, _NT)),
            (Bid(1, Denomination.SPADES), Bid(1, _NT)),
            (Bid(1, Denomination.HEARTS), DoubleCall.DOUBLE),
            (Bid(1, Denomination.SPADES), DoubleCall.DOUBLE),
        )
    }
    for left in (_P, DoubleCall.DOUBLE, Bid(1, Denomination.HEARTS), Bid(1, Denomination.SPADES)):
        prefixes.add((left, Bid(1, _NT), DoubleCall.DOUBLE, two_clubs, _P))
    for overcall in (Bid(1, Denomination.HEARTS), Bid(1, Denomination.SPADES)):
        prefixes.add((overcall, DoubleCall.DOUBLE, RedoubleCall.REDOUBLE, two_clubs, _P))
    for opening, left, response, right, _ in _auctions():
        if opening != one_diamond:
            continue
        standing = right if isinstance(right, Bid) else response
        if isinstance(standing, Bid) and standing.order < two_clubs.order:
            prefixes.add((left, response, right, two_clubs, _P))
        elif right is DoubleCall.DOUBLE and isinstance(response, Bid) and response.order < two_clubs.order:
            prefixes.add((left, response, right, two_clubs, _P))

    rules, signals = [], []
    for index, prefix in enumerate(sorted(prefixes, key=lambda value: tuple(map(str, value)))):
        rule, added_signals = rule_and_signals(prefix, f"diamond-clubs-{index}")
        rules.append(rule)
        signals.extend(added_signals)
    return tuple(rules), tuple(signals)


def rule_and_signals(
    prefix: tuple[Call, ...], rule_id: str,
) -> tuple[BiddingRule, list[PublicAuctionSignal]]:
    opening = Bid(1, _D)
    rule = BiddingRule(
        rule_id, RuleCondition(opening_call=opening, after_opening_calls=prefix),
        (), minor_rebid_response=True,
    )
    signals = []
    for call, fit, invitation, strength, bounds in (
        (Bid(2, _D), _D, False, None, (6, 9)),
        (Bid(2, _NT), None, True, None, (10, 11)),
        (Bid(3, _C), _C, True, None, (10, 11)),
        (Bid(3, _D), _D, True, None, (10, 11)),
        (Bid(3, _NT), None, False, AuctionStrength.GAME_FORCING, (None, None)),
        (Bid(5, _C), _C, False, AuctionStrength.GAME_FORCING, (None, None)),
        (Bid(5, _D), _D, False, AuctionStrength.GAME_FORCING, (None, None)),
    ):
        signals.append(PublicAuctionSignal(
            after_opening_calls=prefix, opening_call=opening, call=call,
            call_above=None, establishes_fit=fit, rejects_fit=None,
            sets_auction_strength=strength, establishes_invitation=invitation,
            min_hcp=bounds[0], max_hcp=bounds[1],
            add_tags=frozenset({"limited_hand"}) if invitation or call == Bid(2, _D) else frozenset(),
        ))
    return rule, signals


def choose_response(context: DecisionContext, rule_id: str) -> Call | None:
    if context.one_round_forcing or context.auction_strength in (
        AuctionStrength.GAME_FORCING, AuctionStrength.SLAM_INTEREST,
    ):
        return None
    fits = tuple(
        suit for suit in (_C, _D)
        if context.fit_states[suit].private is PrivateFitState.FIT
    )
    partscores: tuple[Call, ...] = (_P,) + (
        (Bid(2, _D),) if _D in fits else ()
    )
    games: tuple[Call, ...] = (Bid(3, _NT),) + tuple(Bid(5, suit) for suit in fits)
    evaluator = context.preempt_response_evaluator
    if evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a pass-blast-invite simulation evaluator.")
    game_wins, partscore_wins, game, partscore = evaluator(
        partscores, games, games, context.partner_hcp_range,
    )
    if game not in games or partscore not in partscores:
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    if game_wins:
        return game
    if partscore_wins:
        return partscore
    invitations = tuple(Bid(3, suit) for suit in fits)
    if not invitations:
        return Bid(2, _NT)
    if len(invitations) == 1:
        return invitations[0]
    if context.simulation_evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
    choice = context.simulation_evaluator(invitations)
    if choice not in invitations:
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    return choice


def response_dealer_condition(context: DecisionContext, observed_call: Call) -> DealerCallCondition:
    if observed_call is _P or observed_call in (Bid(3, _NT),):
        return DealerCallCondition(selects_call=True)
    if not isinstance(observed_call, Bid):
        return DealerCallCondition()
    if observed_call == Bid(2, _NT):
        expressions = tuple(
            f"({name}({_SEAT_NAMES[context.seat]}) < {8 - context.fit_states[suit].partner_length.minimum})"
            for suit, name in ((_C, "clubs"), (_D, "diamonds"))
        )
        return DealerCallCondition(expressions, selects_call=True)
    if observed_call not in (
        Bid(2, _D), Bid(3, _C), Bid(3, _D), Bid(5, _C), Bid(5, _D),
    ):
        return DealerCallCondition()
    suit = observed_call.denomination
    name = "clubs" if suit is _C else "diamonds"
    minimum = max(0, 8 - context.fit_states[suit].partner_length.minimum)
    return DealerCallCondition(
        (f"({name}({_SEAT_NAMES[context.seat]}) >= {minimum})",),
        selects_call=True,
    )
