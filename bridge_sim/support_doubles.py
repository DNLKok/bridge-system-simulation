"""Support-double auction routes and declarative responder simulations."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .model import AuctionEntry, Bid, Call, Denomination, DoubleCall, PassCall
from .systems import (
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    SimulationCandidate,
    SimulationInvitation,
    StrengthSimulation,
    _PublicInferenceContext,
    _parse_call,
    _parse_condition,
    _parse_simulation_calls,
    _parse_simulation_candidate,
    _parse_simulation_invitation,
    _parse_strength_simulation,
)


_P = PassCall.PASS
_X = DoubleCall.DOUBLE


def _read_response_plans() -> list[dict]:
    path = Path(__file__).resolve().parent.parent / "systems/modules/support-doubles.toml"
    with path.open("rb") as file:
        return tomllib.load(file)["support_double_responses"]


def _split_response_plans(config: list) -> tuple[dict | None, list]:
    first = config[0]
    if isinstance(first, dict) and set(first) == {"remapped"} and isinstance(first["remapped"], dict):
        return first["remapped"], config[1:]
    return None, config


def support_auction_prefixes() -> frozenset[tuple[Call, ...]]:
    return _DEFAULT_PREFIXES


def _support_prefix(auction: Sequence[AuctionEntry]) -> tuple[Call, ...]:
    start = next(index for index, entry in enumerate(auction) if entry.call is not _P)
    return tuple(entry.call for entry in auction[start:start + 4])


@dataclass(frozen=True)
class _ShownSuit:
    cue_floor: Bid
    cue_after_double: tuple[Call, str]
    double_stopper: Denomination | None
    partscore: SimulationCandidate
    game: SimulationCandidate
    game_invitation: SimulationInvitation
    length_invitation: SimulationInvitation


@dataclass(frozen=True)
class _OpeningMinor:
    partscore: SimulationCandidate
    game: SimulationCandidate
    invitations: tuple[SimulationInvitation, ...]


@dataclass(frozen=True)
class _UnbidSuit:
    suit: Denomination
    partscore: SimulationCandidate
    options_by_label: Mapping[str, Call]

    def without_cue(self, label: str | None) -> SimulationCandidate:
        if label is None or label not in self.options_by_label:
            return self.partscore
        cue = self.options_by_label[label]
        options = tuple(option for option in self.partscore.options if option[0] != cue)
        if not options:
            raise ValueError("partscores candidate options must be a non-empty array.")
        return replace(self.partscore, options=options)


@dataclass(frozen=True)
class _RemappedResponse:
    simulation: StrengthSimulation
    shown_suits: Mapping[Denomination, _ShownSuit]
    shown_by_double: Mapping[Denomination, Denomination]
    default_shown_by_double: Denomination
    opening_minors: Mapping[Denomination, _OpeningMinor]
    unbid_suits: tuple[_UnbidSuit, ...]
    unrestricted_openings: frozenset[Denomination]
    unrestricted_fourth_seat: frozenset[Denomination]
    cue_calls: Mapping[Denomination, tuple[Bid, ...]]

    def resolve(self, context: DecisionContext, prefix: tuple[Call, ...]) -> StrengthSimulation:
        opening, left, response, right = prefix
        if not isinstance(opening, Bid):
            raise RuntimeError("Support-double auction has no opening bid.")
        if isinstance(response, Bid):
            shown_suit = response.denomination
        elif response is _X and isinstance(left, Bid):
            shown_suit = self.shown_by_double.get(left.denomination, self.default_shown_by_double)
        else:
            raise RuntimeError("Support-double auction has no shown major.")
        shown = self.shown_suits[shown_suit]
        opponents = tuple(
            bid.denomination for bid in (left, right)
            if isinstance(bid, Bid) and bid.denomination is not Denomination.NOTRUMP
        )
        if left is _X and right is _X and shown.double_stopper is not None:
            opponents = (shown.double_stopper,)
        # A suit bid by the second seat takes priority over the fourth-seat bid.
        stoppers = opponents[:1]
        standing = right if isinstance(right, Bid) else shown.cue_floor
        opponent_cue = next((
            bid for suit in stoppers if suit != shown_suit
            for bid in self.cue_calls[suit] if bid.order > standing.order
        ), None)
        cue: Call | None = opponent_cue
        cue_label = str(opponent_cue) if opponent_cue is not None else None

        minor = self.opening_minors.get(opening.denomination)
        if not stoppers and right is _X and minor is not None:
            cue, cue_label = shown.cue_after_double
        partscores = [shown.partscore, *self.simulation.partscore_candidates]
        games = [shown.game, *self.simulation.game_candidates]
        invitations = [shown.game_invitation]
        # A remap can show the opening suit, so test the minor candidate itself.
        if (
            minor is not None and opening.denomination not in opponents
            and minor.partscore.select(context, ()) is not None
        ):
            partscores.append(minor.partscore)
            games.append(minor.game)
            invitations.extend(minor.invitations)
        partscores.extend(
            group.without_cue(cue_label) for group in self.unbid_suits
            if group.suit not in (opening.denomination, shown_suit, *opponents)
        )
        invitations.extend((*self.simulation.invitation_rules, shown.length_invitation))
        fallback = cue if cue is not None else self.simulation.fallback_invitation
        return replace(
            self.simulation,
            fallback_invitation=fallback,
            partscore_candidates=tuple(partscores),
            game_candidates=tuple(games),
            invitation_rules=tuple(invitations),
            stopper_suits=stoppers,
            restricted_game_unconditional=not opponents and (
                isinstance(right, Bid) and right.denomination in self.unrestricted_fourth_seat
                or opening.denomination in self.unrestricted_openings
            ),
            restricted_game_fallback=fallback,
        )


def _compile_remapped(policy: dict) -> _RemappedResponse:
    def partscore(raw: object) -> SimulationCandidate:
        return _parse_simulation_candidate(raw, 0, "partscores")

    def game(raw: object) -> SimulationCandidate:
        return _parse_simulation_candidate(raw, 0, "games")

    def invitation(raw: object) -> SimulationInvitation:
        return _parse_simulation_invitation(raw, 0)

    shown_suits = {}
    for suit, raw in policy["shown_suits"].items():
        floor = _parse_call(raw["cue_floor"])
        assert isinstance(floor, Bid)
        double_cue = raw["cue_after_double"]
        shown_suits[Denomination(suit)] = _ShownSuit(
            floor, (_parse_call(double_cue), double_cue),
            Denomination(raw["double_stopper"]) if "double_stopper" in raw else None,
            partscore(raw["partscore"]), game(raw["game"]),
            invitation(raw["game_invitation"]), invitation(raw["length_invitation"]),
        )
    unbid_suits = []
    for raw in policy["unbid_suits"]:
        candidate = partscore({"options": raw["options"], "legal_only": raw.get("legal_only", False)})
        # Cue exclusions historically match the literal spelling of a bid.
        options_by_label = {
            option["call"]: call for (call, _), option in zip(candidate.options, raw["options"])
        }
        unbid_suits.append(_UnbidSuit(Denomination(raw["suit"]), candidate, options_by_label))
    strength = policy["strength_simulation"]
    restricted_game = _parse_call(strength["restricted_game"])
    return _RemappedResponse(
        simulation=StrengthSimulation(
            (), (), (), restricted_game, (),
            partscore_candidates=(partscore(policy["pass"]),),
            game_candidates=(game(policy["notrump_game"]),),
            restricted_game=restricted_game,
            restricted_game_when=_parse_condition(strength["restricted_game_when"], 0, {}),
            invitation_rules=(invitation(policy["notrump_invitation"]),),
            dealer_select_calls=_parse_simulation_calls(strength["dealer_select_calls"], "dealer_select_calls"),
        ),
        shown_suits=shown_suits,
        shown_by_double={
            Denomination(suit): Denomination(shown)
            for suit, shown in policy["shown_by_double"].items() if suit != "default"
        },
        default_shown_by_double=Denomination(policy["shown_by_double"]["default"]),
        opening_minors={
            Denomination(suit): _OpeningMinor(
                partscore(raw["partscore"]), game(raw["game"]), tuple(map(invitation, raw["invitations"])),
            )
            for suit, raw in policy["opening_minors"].items()
        },
        unbid_suits=tuple(unbid_suits),
        unrestricted_openings=frozenset(map(Denomination, policy["unrestricted_openings"])),
        unrestricted_fourth_seat=frozenset(map(Denomination, policy["unrestricted_fourth_seat"])),
        cue_calls={
            Denomination(suit): tuple(bid for bid in map(_parse_call, calls) if isinstance(bid, Bid))
            for suit, calls in policy["cue_calls"].items()
        },
    )


@dataclass(frozen=True)
class _ResponseRoute:
    simulation: StrengthSimulation
    routes: Mapping[tuple[Call, ...], StrengthSimulation] = field(compare=False, hash=False, repr=False)
    remapped: _RemappedResponse = field(compare=False, hash=False, repr=False)

    def choose(self, context: DecisionContext, rule_id: str) -> Call:
        prefix = _support_prefix(context.auction)
        simulation = self.routes.get(prefix)
        if simulation is None:
            simulation = self.remapped.resolve(context, prefix)
        return simulation.choose(context, rule_id)

    def dealer_condition(
        self, context: DecisionContext | _PublicInferenceContext, observed_call: Call,
    ) -> DealerCallCondition:
        simulation = self.routes.get(_support_prefix(context.auction), self.simulation)
        return simulation.dealer_condition(context, observed_call)


def build_response_rules(config: object = None) -> list[BiddingRule]:
    if config is None:
        config = _read_response_plans()
    if not isinstance(config, list) or not config:
        raise ValueError("support_double_responses must be a non-empty array.")
    remapped, config = _split_response_plans(config)
    if not config:
        raise ValueError("support_double_responses must be a non-empty array.")
    template = (
        _DEFAULT_TEMPLATE if remapped is None or remapped == _DEFAULT_POLICY
        else _compile_remapped(remapped)
    )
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
            rule_id, condition, (), support_double_response=_ResponseRoute(simulation, routes, template),
        ))
    if len({rule.rule_id for rule in rules}) != len(rules):
        raise ValueError("support_double_responses cannot repeat rule IDs.")
    return rules


_DEFAULT_POLICY, _DEFAULT_PLANS = _split_response_plans(_read_response_plans())
assert _DEFAULT_POLICY is not None
_DEFAULT_TEMPLATE = _compile_remapped(_DEFAULT_POLICY)
_DEFAULT_PREFIXES = frozenset(
    (_parse_call(when["opening_call"]), *map(_parse_call, when["after_opening_calls"][:3]))
    for plan in _DEFAULT_PLANS for when in (plan["when"],)
)
del _DEFAULT_PLANS
