"""Opener's natural rebids after a negative double.

Load ``systems/modules/family-two-rebids.toml`` before generic competitive
opener rebids, but after any dedicated treatments.  The dedicated treatments
for 1C-(1D), 1D-(2C), 1H-(1S), support doubles and three-level jumps remain
separate. Fourth-seat new-suit bids are treated as natural; a system with an
artificial meaning for such a call must put its dedicated treatment first.

Jump ranges use the minimum publicly promised responder HCP as the
projection: responder's actual strength may be higher, so the projected
21–23 range is not a guaranteed maximum on the combined HCP.
"""

from dataclasses import dataclass
from pathlib import Path
import tomllib

from .model import Bid, Call, Denomination, DoubleCall, PassCall, Seat
from .systems import (
    BiddingModule, BiddingRule, DealerCallCondition, DecisionContext, RuleCondition,
    _PublicInferenceContext, _parse_call, _parse_public_signals, _parse_suit, _parse_suit_lengths,
)


_SUITS = (Denomination.CLUBS, Denomination.DIAMONDS, Denomination.HEARTS, Denomination.SPADES)
_SHAPE_INDEX: dict[Denomination, int] = {suit: index for index, suit in enumerate(reversed(_SUITS))}
_NAMES: dict[Denomination, str] = dict(zip(_SUITS, ("clubs", "diamonds", "hearts", "spades")))

@dataclass(frozen=True)
class _RebidPolicy:
    invitation_min_combined_hcp: int
    invitation_max_combined_hcp: int
    game_force_min_combined_hcp: int
    opening_major_min_length: int
    opening_minor_min_length: int
    new_suit_min_length: int

    def projected_hcp(self, strength: str, partner_minimum: int) -> tuple[int, int | None]:
        if strength == "invitation":
            return (self.invitation_min_combined_hcp - partner_minimum,
                    self.invitation_max_combined_hcp - partner_minimum)
        if strength == "game_force":
            return self.game_force_min_combined_hcp - partner_minimum, None
        raise ValueError(f"Unknown family_two_rebids projected strength: {strength!r}.")


@dataclass(frozen=True)
class _Route:
    opening: Bid
    overcall: Bid
    responder_minimum_hcp: int
    promised: frozenset[Denomination]
    double_suit_lengths: tuple[tuple[Denomination, int | None, int | None], ...]
    rejects_fit: Denomination | None


def _parse_config(config: object) -> tuple[_RebidPolicy, tuple[_Route, ...], dict]:
    fields = {
        "invitation_min_combined_hcp", "invitation_max_combined_hcp",
        "game_force_min_combined_hcp", "opening_major_min_length",
        "opening_minor_min_length", "new_suit_min_length",
    }
    required_fields = fields | {"routes"}
    if (
        not isinstance(config, dict) or not required_fields <= set(config)
        or set(config) - required_fields - {"continuation"}
    ):
        raise ValueError("family_two_rebids must define its bidding thresholds and routes.")
    for key in fields:
        value = config[key]
        limit = 13 if key.endswith("_length") else 74
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= limit:
            raise ValueError(f"family_two_rebids {key} must be an integer from 1 to {limit}.")
    policy = _RebidPolicy(**{key: config[key] for key in fields})
    if policy.invitation_min_combined_hcp > policy.invitation_max_combined_hcp:
        raise ValueError("family_two_rebids invitation minimum cannot exceed its maximum.")
    raw_routes = config["routes"]
    if not isinstance(raw_routes, list) or not raw_routes:
        raise ValueError("family_two_rebids routes must be a non-empty array.")
    routes = []
    seen = set()
    required = {"opening", "overcall", "responder_minimum_hcp", "promised_suits"}
    for raw in raw_routes:
        if not isinstance(raw, dict) or not required <= set(raw) or set(raw) - (
            required | {"double_suit_lengths", "rejects_fit"}
        ):
            raise ValueError("Invalid family_two_rebids route.")
        opening, overcall = _parse_call(raw["opening"]), _parse_call(raw["overcall"])
        if (
            not isinstance(opening, Bid) or opening.level != 1
            or opening.denomination not in _SUITS
            or not isinstance(overcall, Bid) or overcall.denomination not in _SUITS
            or overcall.denomination is opening.denomination or overcall.order <= opening.order
        ):
            raise ValueError("family_two_rebids routes require a one-level suit opening and a higher suit overcall.")
        if (opening, overcall) in seen:
            raise ValueError("family_two_rebids routes must not repeat an opening and overcall.")
        seen.add((opening, overcall))
        minimum = raw["responder_minimum_hcp"]
        if not isinstance(minimum, int) or isinstance(minimum, bool) or not 0 <= minimum <= 37:
            raise ValueError("family_two_rebids responder_minimum_hcp must be an integer from 0 to 37.")
        if any(not 0 <= threshold - minimum <= 37 for threshold in (
            policy.invitation_min_combined_hcp, policy.invitation_max_combined_hcp,
            policy.game_force_min_combined_hcp,
        )):
            raise ValueError("family_two_rebids thresholds must yield valid opener HCP ranges for every route.")
        raw_promised = raw["promised_suits"]
        if not isinstance(raw_promised, list) or any(not isinstance(suit, str) for suit in raw_promised):
            raise ValueError("family_two_rebids promised_suits must be an array of suit names.")
        promised = tuple(_parse_suit(suit, 0) for suit in raw_promised)
        if len(set(promised)) != len(promised) or set(promised) & {opening.denomination, overcall.denomination}:
            raise ValueError("family_two_rebids promised_suits must be distinct unbid suits.")
        lengths = _parse_suit_lengths(raw.get("double_suit_lengths"), 0)
        if any(not any(suit is shown and low is not None and low >= 4 for shown, low, _ in lengths)
               for suit in promised):
            raise ValueError("family_two_rebids promised_suits must each have a double minimum of at least four.")
        rejects = raw.get("rejects_fit")
        if rejects is not None and not isinstance(rejects, str):
            raise ValueError("family_two_rebids rejects_fit must be a suit name.")
        routes.append(_Route(
            opening, overcall, minimum, frozenset(promised), lengths,
            _parse_suit(rejects, 0) if rejects is not None else None,
        ))
    continuation = config["continuation"] if "continuation" in config else _builtin_config()["continuation"]
    if not isinstance(continuation, dict):
        raise ValueError("family_two_rebids continuation must be a table.")
    return policy, tuple(routes), continuation


def _cheapest(last_bid: Bid, suit: Denomination) -> Bid | None:
    level = last_bid.level + (Bid(last_bid.level, suit).order <= last_bid.order)
    return Bid(level, suit) if level <= 7 else None


@dataclass(frozen=True)
class _SuitCandidate:
    call: Bid
    minimum_length: int
    min_hcp: int | None = None
    max_hcp: int | None = None

    def matches(self, context: DecisionContext) -> bool:
        return (
            context.hand.shape[_SHAPE_INDEX[self.call.denomination]] >= self.minimum_length
            and (self.min_hcp is None or context.hand.hcp >= self.min_hcp)
            and (self.max_hcp is None or context.hand.hcp <= self.max_hcp)
        )

    def length_expression(self, seat: Seat, operator: str = ">=") -> str:
        return f"{_NAMES[self.call.denomination]}({seat.name.lower()}) {operator} {self.minimum_length}"

    def dealer_expression(self, seat: Seat) -> str:
        bounds = [self.length_expression(seat)]
        if self.min_hcp is not None:
            bounds.append(f"hcp({seat.name.lower()}) >= {self.min_hcp}")
        if self.max_hcp is not None:
            bounds.append(f"hcp({seat.name.lower()}) <= {self.max_hcp}")
        return "(" + " && ".join(bounds) + ")"


@dataclass(frozen=True, kw_only=True)
class _ContinuationRule(BiddingRule):
    candidates: tuple[_SuitCandidate | PassCall, ...]
    fallback: _SuitCandidate | None
    fallback_blockers: tuple[_SuitCandidate, ...]

    def _simulation_candidates(self, context: DecisionContext) -> tuple[Call, ...]:
        enabled = {
            candidate for candidate in self.candidates
            if isinstance(candidate, _SuitCandidate) and candidate.matches(context)
        }
        if self.fallback is not None and not enabled.intersection(self.fallback_blockers):
            enabled.add(self.fallback)
        return tuple(
            call for candidate in self.candidates if candidate is PassCall.PASS or candidate in enabled
            if self._allows_call(context, call := candidate if candidate is PassCall.PASS else candidate.call)
        )

    def dealer_call_condition(
        self, context: DecisionContext | _PublicInferenceContext, observed_call: Call,
    ) -> DealerCallCondition:
        if not self.condition.matches_public_context(context):
            return DealerCallCondition()
        if observed_call is PassCall.PASS:
            return DealerCallCondition(selects_call=observed_call in self.candidates)
        candidate = next((
            option for option in self.candidates
            if isinstance(option, _SuitCandidate) and option.call == observed_call
        ), None)
        if candidate is None:
            return DealerCallCondition()
        expression = candidate.dealer_expression(context.seat)
        if candidate == self.fallback:
            no_other = " && ".join(
                option.length_expression(context.seat, "<") for option in self.fallback_blockers
            )
            expression = f"({expression} || ({no_other}))" if no_other else "(1)"
        return DealerCallCondition((expression,), selects_call=True)


def _candidate_signal(candidate: _SuitCandidate, public: dict) -> dict:
    public = dict(public)
    suit = _NAMES[candidate.call.denomination]
    if public.pop("show_length", False):
        public["suit_lengths"] = {suit: {"min": candidate.minimum_length}}
    if public.pop("show_hcp", False):
        if candidate.min_hcp is not None:
            public["min_hcp"] = candidate.min_hcp
        if candidate.max_hcp is not None:
            public["max_hcp"] = candidate.max_hcp
    if public.get("establishes_fit") == "bid_suit":
        public["establishes_fit"] = suit
    return {**public, "call": str(candidate.call)}


def _rebids(
    route: _Route, fourth: Bid | PassCall, policy: _RebidPolicy, continuation: dict,
    suit_order: tuple[Denomination, ...],
):
    last_bid = fourth if isinstance(fourth, Bid) else route.overcall
    opponents = {route.overcall.denomination, last_bid.denomination}
    order = continuation["candidate_order"]
    for suit in suit_order:
        if suit in opponents or (cheap := _cheapest(last_bid, suit)) is None:
            continue
        opening_suit = suit is route.opening.denomination
        promised_suit = suit in route.promised
        role = "opening" if opening_suit else "promised" if promised_suit else "other"
        spec = continuation["cheapest"].get(role)
        if spec is None:
            continue
        minimum = policy.new_suit_min_length
        if opening_suit:
            minimum = (policy.opening_major_min_length if suit in (Denomination.HEARTS, Denomination.SPADES)
                       else policy.opening_minor_min_length)
        if "cheapest" in order:
            yield "cheapest", _SuitCandidate(cheap, minimum), spec
        if "jump" in order and cheap.level < continuation["jump_level"]:
            jump_spec = continuation["jump"].get("promised" if promised_suit else "other")
            if jump_spec is not None:
                low, high = policy.projected_hcp(jump_spec["strength"], route.responder_minimum_hcp)
                yield "jump", _SuitCandidate(Bid(continuation["jump_level"], suit), minimum, low, high), jump_spec


def _builtin_config() -> dict:
    path = Path(__file__).resolve().parent.parent / "systems/modules/family-two-rebids.toml"
    with path.open("rb") as file:
        return tomllib.load(file)["family_two_rebids"]


def family_two_module(config: object = None) -> BiddingModule:
    """Build the module used by the TOML loader and in-memory compositions."""
    policy, routes, continuation = _parse_config(_builtin_config() if config is None else config)
    order = continuation["candidate_order"]
    suit_order = tuple(_parse_suit(name, 0) for name in continuation["suit_order"])
    fourth_seat = continuation["fourth_seat"]
    rules = []
    signals = []
    preserve = []
    for route in routes:
        opening, overcall = route.opening, route.overcall
        opening_text, overcall_text = str(opening), str(overcall)
        minimum = route.responder_minimum_hcp
        lengths = {
            _NAMES[suit]: {key: value for key, value in (("min", low), ("max", high)) if value is not None}
            for suit, low, high in route.double_suit_lengths
        }
        double_signal = {
            "opening_call": opening_text, "after_opening_calls": [overcall_text],
            "call": "DOUBLE", "min_hcp": minimum, **continuation["double_public"],
        }
        if lengths:
            double_signal["suit_lengths"] = lengths
        if route.rejects_fit is not None:
            double_signal["rejects_fit"] = _NAMES[route.rejects_fit]
        signals.append(double_signal)
        fourth_calls = (
            *((PassCall.PASS,) if "pass" in fourth_seat else ()),
            *(Bid(level, suit) for level in range(1, 8) for suit in _SUITS
              if "new_suit" in fourth_seat and suit not in (opening.denomination, overcall.denomination)
              and Bid(level, suit).order > overcall.order),
        )
        for fourth in fourth_calls:
            prefix = (overcall, DoubleCall.DOUBLE, fourth)
            preserve.append((opening, *prefix))
            suffix = "" if fourth is PassCall.PASS else f"-{fourth}"
            after = [overcall_text, "DOUBLE", str(fourth)]
            groups: dict[str, list[_SuitCandidate]] = {"cheapest": [], "jump": []}
            for group, candidate, spec in _rebids(route, fourth, policy, continuation, suit_order):
                groups[group].append(candidate)
                if "public" in spec:
                    signals.append({
                        "opening_call": opening_text, "after_opening_calls": after,
                        **_candidate_signal(candidate, spec["public"]),
                    })
            fallback = next((
                candidate for candidate in groups["cheapest"]
                if candidate.call.denomination is opening.denomination
            ), None) if continuation["fallback_to_opening_suit"] else None
            rules.append(_ContinuationRule(
                rule_id=f"negative-double-{opening_text}-{overcall_text}{suffix}",
                condition=RuleCondition(opening_call=opening, after_opening_calls=prefix),
                # Suit bids are described by the configured signals, not generic inference.
                preferred_calls=(PassCall.PASS,) if "pass" in order else (),
                candidates=tuple(
                    option for group in order
                    for option in ((PassCall.PASS,) if group == "pass" else groups[group])
                ),
                evaluate_calls=True, allow_forcing_pass=continuation["allow_forcing_pass"],
                fallback=fallback,
                fallback_blockers=tuple(option for option in groups["cheapest"] if option != fallback),
            ))
    return BiddingModule(
        module_id="family-two-rebids", version="1.0.0",
        name="Opener rebids after negative doubles", rules=tuple(rules),
        partner_opening_calls=frozenset(Bid(1, suit) for suit in _SUITS),
        public_signals=_parse_public_signals(signals, {}),
        simulation_preserve_opponents=tuple(preserve),
    )
