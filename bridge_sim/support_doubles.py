"""Support-double auction routes and declarative responder simulations."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .model import AuctionEntry, Bid, Call, Denomination, DoubleCall, PassCall
from .systems import (
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    PublicAuctionSignal,
    SimulationCandidate,
    StrengthSimulation,
    _PublicInferenceContext,
    _parse_call,
    _parse_condition,
    _parse_strength_simulation,
)


_P = PassCall.PASS
_X = DoubleCall.DOUBLE


def _default_response_plans() -> list[dict]:
    path = Path(__file__).resolve().parent.parent / "systems/modules/support-doubles.toml"
    with path.open("rb") as file:
        return tomllib.load(file)["support_double_responses"]


def _split_response_plans(config: list) -> tuple[dict | None, list]:
    first = config[0]
    if isinstance(first, dict) and set(first) == {"remapped"} and isinstance(first["remapped"], dict):
        return first["remapped"], config[1:]
    return None, config


@lru_cache(maxsize=1)
def _default_remapped_policy() -> dict:
    return _default_response_plans()[0]["remapped"]


@lru_cache(maxsize=1)
def support_auction_prefixes() -> frozenset[tuple[Call, ...]]:
    _, plans = _split_response_plans(_default_response_plans())
    return frozenset(
        (_parse_call(when["opening_call"]), *map(_parse_call, when["after_opening_calls"][:3]))
        for plan in plans for when in (plan["when"],)
    )


def _support_prefix(auction: Sequence[AuctionEntry]) -> tuple[Call, ...]:
    start = next(index for index, entry in enumerate(auction) if entry.call is not _P)
    return tuple(entry.call for entry in auction[start:start + 4])


def _remapped_simulation(
    context: DecisionContext, prefix: tuple[Call, ...], policy: dict,
) -> StrengthSimulation:
    opening, left, response, right = prefix
    if not isinstance(opening, Bid):
        raise RuntimeError("Support-double auction has no opening bid.")
    if isinstance(response, Bid):
        shown_suit = response.denomination
    elif response is _X and isinstance(left, Bid):
        doubles = policy["shown_by_double"]
        shown_suit = Denomination(doubles.get(left.denomination, doubles["default"]))
    else:
        raise RuntimeError("Support-double auction has no shown major.")
    shown = policy["shown_suits"][shown_suit]
    opponents = tuple(dict.fromkeys(
        bid.denomination for bid in (left, right)
        if isinstance(bid, Bid) and bid.denomination is not Denomination.NOTRUMP
    ))
    if left is _X and right is _X and "double_stopper" in shown:
        opponents = (Denomination(shown["double_stopper"]),)
    # A suit bid by the second seat takes priority over the fourth-seat bid.
    stoppers = opponents[:1]
    standing = right if isinstance(right, Bid) else _parse_call(shown["cue_floor"])
    assert isinstance(standing, Bid)
    cue = next((
        str(bid) for suit in stoppers if suit != shown_suit
        for bid in map(_parse_call, policy["cue_calls"][suit])
        if isinstance(bid, Bid) and bid.order > standing.order
    ), None)

    minor = policy["opening_minors"].get(opening.denomination, {})
    if not stoppers and right is _X and minor:
        cue = shown["cue_after_double"]
    partscores = [shown["partscore"], policy["pass"]]
    games = [shown["game"], policy["notrump_game"]]
    invitations = [shown["game_invitation"]]
    if minor and opening.denomination not in opponents:
        group = minor["partscore"]
        # Check this specific candidate: a remap can show the opening suit, so
        # the same call may already be available as the shown-suit partscore.
        candidate = SimulationCandidate(tuple(
            (_parse_call(option["call"]), _parse_condition(option.get("when", {}), 0, {}))
            for option in group["options"]
        ), legal_only=group.get("legal_only", False))
        if candidate.select(context, ()) is not None:
            partscores.append(group)
            games.append(minor["game"])
            invitations.extend(minor["invitations"])
    for group in policy["unbid_suits"]:
        if group["suit"] not in (opening.denomination, shown_suit, *opponents):
            partscores.append({
                "legal_only": group.get("legal_only", False),
                "options": [option for option in group["options"] if option["call"] != cue],
            })
    invitations.extend((policy["notrump_invitation"], shown["length_invitation"]))
    return _parse_strength_simulation({
        **policy["strength_simulation"],
        "partscores": partscores,
        "games": games,
        "invitations": invitations,
        "stopper_suits": [suit.name.lower() for suit in stoppers],
        "restricted_game_unconditional": not opponents and (
            isinstance(right, Bid) and right.denomination in policy["unrestricted_fourth_seat"]
            or opening.denomination in policy["unrestricted_openings"]
        ),
        "restricted_game_fallback": cue or policy["strength_simulation"]["restricted_game"],
    }, 0)


@dataclass(frozen=True)
class _ResponseRoute:
    simulation: StrengthSimulation
    routes: Mapping[tuple[Call, ...], StrengthSimulation] = field(compare=False, hash=False, repr=False)
    remapped: dict | None = field(compare=False, hash=False, repr=False)

    def choose(self, context: DecisionContext, rule_id: str) -> Call:
        prefix = _support_prefix(context.auction)
        simulation = self.routes.get(prefix)
        if simulation is None:
            policy = self.remapped if self.remapped is not None else _default_remapped_policy()
            simulation = _remapped_simulation(context, prefix, policy)
        return simulation.choose(context, rule_id)

    def dealer_condition(
        self, context: DecisionContext | _PublicInferenceContext, observed_call: Call,
    ) -> DealerCallCondition:
        simulation = self.routes.get(_support_prefix(context.auction), self.simulation)
        return simulation.dealer_condition(context, observed_call)


def build_rules(config: object = None) -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    if config is None:
        config = _default_response_plans()
    if not isinstance(config, list) or not config:
        raise ValueError("support_double_responses must be a non-empty array.")
    remapped, config = _split_response_plans(config)
    if not config:
        raise ValueError("support_double_responses must be a non-empty array.")
    rules = []
    routes: dict[tuple[Call, ...], StrengthSimulation] = {}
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
        if condition.opening_call is None or condition.after_opening_calls is None or len(condition.after_opening_calls) != 5:
            raise ValueError("Support-double response plans require an opening and five subsequent calls.")
        prefix = (condition.opening_call, *condition.after_opening_calls[:3])
        if prefix in routes:
            raise ValueError("support_double_responses cannot repeat auction prefixes.")
        routes[prefix] = simulation
        rules.append(BiddingRule(
            rule_id, condition, (), support_double_response=_ResponseRoute(simulation, routes, remapped),
        ))
    if len({rule.rule_id for rule in rules}) != len(rules):
        raise ValueError("support_double_responses cannot repeat rule IDs.")
    return rules, []
