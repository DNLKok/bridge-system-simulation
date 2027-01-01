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

from .model import Bid, Call, Denomination, DoubleCall, PassCall
from .systems import BiddingModule, BiddingRule, DealerCallCondition, DecisionContext, RuleCondition, _parse_public_signals


_SUITS = (Denomination.CLUBS, Denomination.DIAMONDS, Denomination.HEARTS, Denomination.SPADES)
_SHAPE_INDEX = {suit: index for index, suit in enumerate(reversed(_SUITS))}
_NAMES = dict(zip(_SUITS, ("clubs", "diamonds", "hearts", "spades")))

# Minimum strength and suits guaranteed by every double in the relevant
# responder treatment.  Jump-overcall doubles do not promise a particular suit.
_ROUTES = (
    ("1C", "1H", 6, "S"), ("1C", "1S", 6, "H"),
    ("1D", "1H", 6, "S"), ("1D", "1S", 6, "H"),
    ("1H", "2C", 8, "S"), ("1H", "2D", 8, "S"),
    ("1S", "2C", 8, "H"), ("1S", "2D", 8, "H"),
    ("1S", "2H", 10, "CD"),
    ("1C", "2D", 10, ""), ("1C", "2H", 10, ""),
    ("1C", "2S", 10, ""), ("1D", "2H", 10, ""),
    ("1D", "2S", 10, ""), ("1H", "2S", 9, ""),
)


def _bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1]))


def _cheapest(last_bid: Bid, suit: Denomination) -> Bid | None:
    level = last_bid.level + (suit.value <= last_bid.denomination.value)
    return Bid(level, suit) if level <= 7 else None


def _extra_length(opening: Bid) -> int:
    return 6 if opening.denomination in (Denomination.HEARTS, Denomination.SPADES) else 5


@dataclass(frozen=True)
class _NegativeDoubleRule(BiddingRule):
    opening: Bid = Bid(1, Denomination.CLUBS)
    overcall: Bid = Bid(1, Denomination.HEARTS)
    fourth: Bid | PassCall = PassCall.PASS
    responder_minimum: int = 6
    promised: frozenset[Denomination] = frozenset()

    def _minimum_length(self, suit: Denomination) -> int:
        return _extra_length(self.opening) if suit is self.opening.denomination else 4

    def _jump_allowed(self, suit: Denomination, hcp: int) -> bool:
        combined_minimum = hcp + self.responder_minimum
        if suit in self.promised:
            return 21 <= combined_minimum <= 23
        return combined_minimum >= 24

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
                no_other = " && ".join(f"{_NAMES[s]}({seat}) < 4" for s in others)
                if no_other:
                    expression = f"({expression} || ({no_other}))"
                else:
                    expression = "(1)"
            return DealerCallCondition((expression,), selects_call=True)
        if observed_call != Bid(3, suit) or cheap.level >= 3:
            return DealerCallCondition()
        low = (21 if suit in self.promised else 24) - self.responder_minimum
        bounds = f"hcp({seat}) >= {low}"
        if suit in self.promised:
            bounds += f" && hcp({seat}) <= {23 - self.responder_minimum}"
        return DealerCallCondition((f"({length} >= {minimum} && {bounds})",), selects_call=True)


def family_two_module() -> BiddingModule:
    """Build the module used by the TOML loader and in-memory compositions."""
    rules = []
    signals = []
    preserve = []
    for opening_text, overcall_text, minimum, promised_text in _ROUTES:
        opening, overcall = _bid(opening_text), _bid(overcall_text)
        promised = frozenset(Denomination(suit) for suit in promised_text)
        lengths = {_NAMES[suit]: {"min": 4} for suit in promised}
        if opening.denomination in (Denomination.HEARTS, Denomination.SPADES):
            lengths[_NAMES[opening.denomination]] = {"max": 2}
            if overcall.denomination in (Denomination.CLUBS, Denomination.DIAMONDS):
                for suit in promised:
                    lengths[_NAMES[suit]]["max"] = 4
        elif overcall.level == 1:
            for suit in promised:
                lengths[_NAMES[suit]]["max"] = 4 if overcall.denomination is Denomination.HEARTS else 6
        double_signal = {
            "opening_call": opening_text, "after_opening_calls": [overcall_text],
            "call": "DOUBLE", "min_hcp": minimum, "length_on_non_bid": True,
        }
        if lengths:
            double_signal["suit_lengths"] = lengths
        if opening.denomination in (Denomination.HEARTS, Denomination.SPADES):
            double_signal["rejects_fit"] = _NAMES[opening.denomination]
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
                responder_minimum=minimum, promised=promised,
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
                        "call": str(cheap), "suit_lengths": {suit_name: {"min": 4}},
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
                    "call": str(jump), "min_hcp": (21 if invitation else 24) - minimum,
                    "suit_lengths": {suit_name: {"min": _extra_length(opening) if suit is opening.denomination else 4}},
                }
                if invitation:
                    signal.update(establishes_invitation=True, establishes_fit=suit_name,
                                  max_hcp=23 - minimum, add_tags=["limited_hand"])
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
