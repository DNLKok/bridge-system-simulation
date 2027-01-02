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

from .model import Bid, Call, Denomination, DoubleCall, PassCall
from .systems import (
    BiddingModule, BiddingRule, DealerCallCondition, DecisionContext, RuleCondition,
    _parse_call, _parse_public_signals, _parse_suit, _parse_suit_lengths,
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


@dataclass(frozen=True)
class _Route:
    opening: Bid
    overcall: Bid
    responder_minimum_hcp: int
    promised: frozenset[Denomination]
    double_suit_lengths: tuple[tuple[Denomination, int | None, int | None], ...]
    rejects_fit: Denomination | None


def _parse_config(config: object) -> tuple[_RebidPolicy, tuple[_Route, ...]]:
    fields = {
        "invitation_min_combined_hcp", "invitation_max_combined_hcp",
        "game_force_min_combined_hcp", "opening_major_min_length",
        "opening_minor_min_length", "new_suit_min_length",
    }
    if not isinstance(config, dict) or set(config) != fields | {"routes"}:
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
    return policy, tuple(routes)


def _bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1]))


def _cheapest(last_bid: Bid, suit: Denomination) -> Bid | None:
    level = last_bid.level + (suit.value <= last_bid.denomination.value)
    return Bid(level, suit) if level <= 7 else None


def _extra_length(opening: Bid, policy: _RebidPolicy) -> int:
    return (policy.opening_major_min_length
            if opening.denomination in (Denomination.HEARTS, Denomination.SPADES)
            else policy.opening_minor_min_length)


@dataclass(frozen=True, kw_only=True)
class _NegativeDoubleRule(BiddingRule):
    opening: Bid
    overcall: Bid
    fourth: Bid | PassCall
    responder_minimum: int
    promised: frozenset[Denomination]
    policy: _RebidPolicy

    def _minimum_length(self, suit: Denomination) -> int:
        return (_extra_length(self.opening, self.policy) if suit is self.opening.denomination
                else self.policy.new_suit_min_length)

    def _jump_allowed(self, suit: Denomination, hcp: int) -> bool:
        combined_minimum = hcp + self.responder_minimum
        if suit in self.promised:
            return self.policy.invitation_min_combined_hcp <= combined_minimum <= self.policy.invitation_max_combined_hcp
        return combined_minimum >= self.policy.game_force_min_combined_hcp

    def _simulation_candidates(self, context: DecisionContext) -> tuple[Call, ...]:
        last_bid = self.fourth if isinstance(self.fourth, Bid) else self.overcall
        opponents = {self.overcall.denomination, last_bid.denomination}
        suits = tuple(suit for suit in _SUITS if suit not in opponents)
        natural = tuple(
            bid for suit in suits if (bid := _cheapest(last_bid, suit)) is not None
            if context.hand.shape[_SHAPE_INDEX[suit]] >= self._minimum_length(suit)
        )
        if not natural:
            fallback = _cheapest(last_bid, self.opening.denomination)
            natural = (fallback,) if fallback is not None else ()
        jumps = tuple(
            Bid(3, suit) for suit in suits
            if (cheap := _cheapest(last_bid, suit)) is not None and cheap.level < 3
            and context.hand.shape[_SHAPE_INDEX[suit]] >= self._minimum_length(suit)
            and self._jump_allowed(suit, context.hand.hcp)
        )
        return tuple(call for call in (PassCall.PASS, *natural, *jumps) if self._allows_call(context, call))

    def dealer_call_condition(self, context: DecisionContext, observed_call: Call) -> DealerCallCondition:
        if not self.condition.matches_public_context(context):
            return DealerCallCondition()
        if observed_call is PassCall.PASS:
            return DealerCallCondition(selects_call=True)
        last_bid = self.fourth if isinstance(self.fourth, Bid) else self.overcall
        opponents = {self.overcall.denomination, last_bid.denomination}
        if not isinstance(observed_call, Bid) or observed_call.denomination in opponents:
            return DealerCallCondition()
        suit = observed_call.denomination
        if suit not in _SUITS:
            return DealerCallCondition()
        cheap = _cheapest(last_bid, suit)
        if cheap is None:
            return DealerCallCondition()
        seat = context.seat.name.lower()
        length = f"{_NAMES[suit]}({seat})"
        minimum = self._minimum_length(suit)
        if observed_call == cheap:
            expression = f"({length} >= {minimum})"
            if suit is self.opening.denomination:
                others = [s for s in _SUITS if s != suit and s not in opponents
                          and _cheapest(last_bid, s) is not None]
                no_other = " && ".join(
                    f"{_NAMES[s]}({seat}) < {self.policy.new_suit_min_length}" for s in others
                )
                if no_other:
                    expression = f"({expression} || ({no_other}))"
                else:
                    expression = "(1)"
            return DealerCallCondition((expression,), selects_call=True)
        if observed_call != Bid(3, suit) or cheap.level >= 3:
            return DealerCallCondition()
        low = (self.policy.invitation_min_combined_hcp if suit in self.promised
               else self.policy.game_force_min_combined_hcp) - self.responder_minimum
        bounds = f"hcp({seat}) >= {low}"
        if suit in self.promised:
            bounds += f" && hcp({seat}) <= {self.policy.invitation_max_combined_hcp - self.responder_minimum}"
        return DealerCallCondition((f"({length} >= {minimum} && {bounds})",), selects_call=True)


def family_two_module(config: object = None) -> BiddingModule:
    """Build the module used by the TOML loader and in-memory compositions."""
    if config is None:
        path = Path(__file__).resolve().parent.parent / "systems/modules/family-two-rebids.toml"
        with path.open("rb") as file:
            config = tomllib.load(file)["family_two_rebids"]
    policy, routes = _parse_config(config)
    rules = []
    signals = []
    preserve = []
    for route in routes:
        opening, overcall = route.opening, route.overcall
        opening_text, overcall_text = str(opening), str(overcall)
        minimum, promised = route.responder_minimum_hcp, route.promised
        lengths = {
            _NAMES[suit]: {key: value for key, value in (("min", low), ("max", high)) if value is not None}
            for suit, low, high in route.double_suit_lengths
        }
        double_signal = {
            "opening_call": opening_text, "after_opening_calls": [overcall_text],
            "call": "DOUBLE", "min_hcp": minimum, "length_on_non_bid": True,
        }
        if lengths:
            double_signal["suit_lengths"] = lengths
        if route.rejects_fit is not None:
            double_signal["rejects_fit"] = _NAMES[route.rejects_fit]
        signals.append(double_signal)
        fourth_calls = (
            PassCall.PASS,
            *(Bid(level, suit) for level in range(1, 8) for suit in _SUITS
              if suit not in (opening.denomination, overcall.denomination)
              and Bid(level, suit).order > overcall.order),
        )
        for fourth in fourth_calls:
            prefix = (overcall, DoubleCall.DOUBLE, fourth)
            preserve.append((opening, *prefix))
            suffix = "" if fourth is PassCall.PASS else f"-{fourth}"
            rules.append(_NegativeDoubleRule(
                rule_id=f"negative-double-{opening_text}-{overcall_text}{suffix}",
                condition=RuleCondition(opening_call=opening, after_opening_calls=prefix),
                preferred_calls=(PassCall.PASS,), evaluate_calls=True, allow_forcing_pass=True,
                opening=opening, overcall=overcall, fourth=fourth,
                responder_minimum=minimum, promised=promised, policy=policy,
            ))
            last_bid = fourth if isinstance(fourth, Bid) else overcall
            opponents = {overcall.denomination, last_bid.denomination}
            after = [overcall_text, "DOUBLE", str(fourth)]
            for suit in _SUITS:
                if suit in opponents or (cheap := _cheapest(last_bid, suit)) is None:
                    continue
                suit_name = _NAMES[suit]
                if suit is not opening.denomination:
                    signal = {
                        "opening_call": opening_text, "after_opening_calls": after,
                        "call": str(cheap), "suit_lengths": {suit_name: {"min": policy.new_suit_min_length}},
                    }
                    if suit in promised:
                        signal["establishes_fit"] = suit_name
                    signals.append(signal)
                if cheap.level >= 3:
                    continue
                jump = Bid(3, suit)
                invitation = suit in promised
                signal = {
                    "opening_call": opening_text, "after_opening_calls": after,
                    "call": str(jump), "min_hcp": (
                        policy.invitation_min_combined_hcp if invitation else policy.game_force_min_combined_hcp
                    ) - minimum,
                    "suit_lengths": {suit_name: {"min": _extra_length(opening, policy)
                                                 if suit is opening.denomination else policy.new_suit_min_length}},
                }
                if invitation:
                    signal.update(establishes_invitation=True, establishes_fit=suit_name,
                                  max_hcp=policy.invitation_max_combined_hcp - minimum, add_tags=["limited_hand"])
                else:
                    signal["establishes_game_force"] = True
                signals.append(signal)
    return BiddingModule(
        module_id="family-two-rebids", version="1.0.0",
        name="Opener rebids after negative doubles", rules=tuple(rules),
        partner_opening_calls=frozenset(_bid(text) for text in ("1C", "1D", "1H", "1S")),
        public_signals=_parse_public_signals(signals, {}),
        simulation_preserve_opponents=tuple(preserve),
    )
