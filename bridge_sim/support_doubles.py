"""Support-double auction routes and declarative responder simulations."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from .model import Bid, Call, Denomination, DoubleCall, PassCall
from .systems import (
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    PublicAuctionSignal,
    RuleCondition,
    SimulationCandidate,
    SimulationInvitation,
    StrengthSimulation,
    _parse_condition,
    _parse_strength_simulation,
)


_SUITS = (Denomination.SPADES, Denomination.HEARTS, Denomination.DIAMONDS, Denomination.CLUBS)
_P = PassCall.PASS
_X = DoubleCall.DOUBLE
_BALANCED = frozenset(((4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)))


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


def _legacy_remapped_response(context: DecisionContext, rule_id: str) -> Call:
    """Build a simulation for remapped auctions without a configured response."""
    start = next(index for index, entry in enumerate(context.auction) if entry.call is not _P)
    opening, left, response, right = (entry.call for entry in context.auction[start:start + 4])
    if not isinstance(opening, Bid):
        raise RuntimeError("Support-double auction has no opening bid.")
    if isinstance(response, Bid):
        major = response.denomination
    elif response is _X and isinstance(left, Bid):
        major = Denomination.SPADES if left.denomination is Denomination.HEARTS else Denomination.HEARTS
    else:
        raise RuntimeError("Support-double auction has no shown major.")
    opponents = tuple(dict.fromkeys(
        bid.denomination for bid in (left, right)
        if isinstance(bid, Bid) and bid.denomination is not Denomination.NOTRUMP
    ))
    if not opponents and left is _X and right is _X and major is Denomination.HEARTS:
        opponents = (Denomination.SPADES,)
    stopper_suits = (
        (left.denomination,) if isinstance(left, Bid) and left.denomination is not Denomination.NOTRUMP
        else opponents
    )
    standing = right if isinstance(right, Bid) else _bid(1, major)
    cues = [
        _bid(level, suit) for level in range(1, 5) for suit in stopper_suits
        if suit is not major and _bid(level, suit).order > standing.order
    ]
    cue = min(cues, key=lambda bid: bid.order) if cues else None
    if not stopper_suits and right is _X and opening.denomination in (Denomination.CLUBS, Denomination.DIAMONDS):
        cue = _bid(2, Denomination.SPADES) if major is Denomination.HEARTS else _bid(3, Denomination.HEARTS)
    lengths: dict[Denomination, int] = dict(zip(_SUITS, context.hand.shape, strict=True))
    partscores: list[Call] = [_bid(2, major)]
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

    balanced = RuleCondition(shapes=_BALANCED)
    invitations = [SimulationInvitation((_bid(3, major),), RuleCondition(), best_game=_bid(4, major))]
    if minor_partscore is not None and opening.denomination is Denomination.DIAMONDS:
        invitations.append(SimulationInvitation((_bid(3, Denomination.DIAMONDS),), RuleCondition()))
    if minor_partscore is not None and opening.denomination is Denomination.CLUBS:
        invitations.extend((
            SimulationInvitation(
                (_bid(3, Denomination.CLUBS), _bid(2, Denomination.NOTRUMP)),
                balanced, require_stoppers=True,
            ),
            SimulationInvitation((_bid(3, Denomination.CLUBS),), RuleCondition()),
        ))
    invitations.append(SimulationInvitation(
        (_bid(2, Denomination.NOTRUMP),), balanced, require_stoppers=True,
    ))
    if lengths[major] >= 5:
        invitations.append(SimulationInvitation((_bid(3, major),), RuleCondition()))

    def candidates(calls: list[Call]) -> tuple[SimulationCandidate, ...]:
        return tuple(SimulationCandidate(((call, RuleCondition()),)) for call in calls)

    notrump = _bid(3, Denomination.NOTRUMP)
    simulation = StrengthSimulation(
        (), (), (), cue or notrump, (),
        partscore_candidates=candidates(partscores),
        game_candidates=candidates(games),
        stopper_suits=stopper_suits,
        restricted_game=notrump,
        restricted_game_when=balanced,
        restricted_game_unconditional=not opponents and (
            isinstance(right, Bid) and right.denomination is Denomination.NOTRUMP
            or opening.denomination is Denomination.HEARTS
        ),
        restricted_game_fallback=cue or notrump,
        invitation_rules=tuple(invitations),
    )
    return simulation.choose(context, rule_id)


@dataclass(frozen=True)
class _ResponseRoute:
    prefix: tuple[Call, ...]
    simulation: StrengthSimulation
    routes: Mapping[tuple[Call, ...], StrengthSimulation] = field(compare=False, hash=False, repr=False)

    def choose(self, context: DecisionContext, rule_id: str) -> Call:
        start = next(index for index, entry in enumerate(context.auction) if entry.call is not _P)
        prefix = tuple(entry.call for entry in context.auction[start:start + 4])
        if prefix == self.prefix:
            return self.simulation.choose(context, rule_id)
        simulation = self.routes.get(prefix)
        if simulation is None:
            return _legacy_remapped_response(context, rule_id)
        return simulation.choose(context, rule_id)

    def dealer_condition(self, context: DecisionContext, observed_call: Call) -> DealerCallCondition:
        start = next(index for index, entry in enumerate(context.auction) if entry.call is not _P)
        prefix = tuple(entry.call for entry in context.auction[start:start + 4])
        return self.routes.get(prefix, self.simulation).dealer_condition(context, observed_call)


def build_rules(config: object = None) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    if config is None:
        path = Path(__file__).resolve().parent.parent / "systems/modules/support-doubles.toml"
        with path.open("rb") as file:
            config = tomllib.load(file)["support_double_responses"]
    if not isinstance(config, list) or not config:
        raise ValueError("support_double_responses must be a non-empty array.")
    rules = []
    routes: dict[tuple[Call, ...], StrengthSimulation] = {}
    configured: list[tuple[BiddingRule, tuple[Call, ...], StrengthSimulation]] = []
    for raw in config:
        if not isinstance(raw, dict) or set(raw) != {"id", "when", "strength_simulation"}:
            raise ValueError("Invalid support-double response plan.")
        rule_id = raw["id"]
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError("Support-double response id must be a non-empty string.")
        condition = _parse_condition(raw["when"], 0, {})
        simulation_config = raw["strength_simulation"]
        if not isinstance(simulation_config, dict) or "restricted_game" not in simulation_config:
            raise ValueError("Support-double response requires a conditional strength_simulation.")
        simulation = _parse_strength_simulation(simulation_config, 0)
        rule = BiddingRule(rule_id, condition, (), support_double_response=simulation)
        rules.append(rule)
        if condition.opening_call is None or condition.after_opening_calls is None or len(condition.after_opening_calls) != 5:
            raise ValueError("Support-double response plans require an opening and five subsequent calls.")
        prefix = (condition.opening_call, *condition.after_opening_calls[:3])
        if prefix in routes:
            raise ValueError("support_double_responses cannot repeat auction prefixes.")
        routes[prefix] = simulation
        configured.append((rule, prefix, simulation))
    if len({rule.rule_id for rule in rules}) != len(rules):
        raise ValueError("support_double_responses cannot repeat rule IDs.")
    return [
        replace(rule, support_double_response=_ResponseRoute(prefix, simulation, routes))
        for rule, prefix, simulation in configured
    ], []
