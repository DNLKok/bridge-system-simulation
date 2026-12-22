from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Sequence

from . import auction as _auction
from .deals import CardHand, Vulnerability
from .model import (
    AuctionEntry,
    Bid,
    Call,
    Denomination,
    DoubleCall,
    PassCall,
    RedoubleCall,
    Seat,
)
from .systems import (
    BiddingSystem,
    CompositeBiddingSystem,
    DecisionContext,
    load_system,
)

_SupportedSystem = CompositeBiddingSystem

_SEAT_NAMES = {
    Seat.NORTH: "north",
    Seat.EAST: "east",
    Seat.SOUTH: "south",
    Seat.WEST: "west",
}
_VULNERABILITY_NAMES = {
    Vulnerability.NONE: "none",
    Vulnerability.NORTH_SOUTH: "ns",
    Vulnerability.EAST_WEST: "ew",
    Vulnerability.ALL: "all",
}
_PASSOUT_HAND = CardHand(("AKQJ", "AKQ", "AKQ", "AKQ"))
DEFAULT_GENERATE_LIMIT = 100_000_000


def generate_dealer_script(
    *,
    perspective: Seat,
    hand: CardHand | None,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | BiddingSystem,
    opponent_system: str | Path | BiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    produce: int = 1,
    generate: int = DEFAULT_GENERATE_LIMIT,
    unconstrained_entries: Sequence[int] = (),
    opposite_hcp_range: tuple[int, int] | None = None,
) -> str:
    """Generate a Dealer script; hand=None samples all hands from public constraints."""
    if not isinstance(perspective, Seat):
        raise TypeError("perspective must be a Seat.")
    if hand is not None and not isinstance(hand, CardHand):
        raise TypeError("hand must be a CardHand or None.")
    if not isinstance(dealer, Seat):
        raise TypeError("dealer must be a Seat.")
    if not isinstance(vulnerability, Vulnerability):
        raise TypeError("vulnerability must be a Vulnerability.")
    _validate_count(produce, "produce")
    _validate_count(generate, "generate")
    if any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or not 0 <= index < len(auction)
        for index in unconstrained_entries
    ):
        raise ValueError(
            "unconstrained_entries must contain valid auction entry indices."
        )
    constraints = build_dealer_constraints(
        perspective=perspective,
        auction=auction,
        partner_system=partner_system,
        opponent_system=opponent_system,
        dealer=dealer,
        vulnerability=vulnerability,
        unconstrained_entries=unconstrained_entries,
        opposite_hcp_range=opposite_hcp_range,
        include_own_calls=hand is None,
    )

    lines = [
        f"generate {generate}",
        f"produce {produce}",
        f"vulnerable {_VULNERABILITY_NAMES[vulnerability]}",
        f"dealer {_SEAT_NAMES[dealer]}",
    ]
    if hand is not None:
        predeal_cards = ", ".join(
            f"{suit}{cards}"
            for suit, cards in zip(("S", "H", "D", "C"), hand.suits, strict=True)
            if cards
        )
        lines.append(f"predeal {_SEAT_NAMES[perspective]} {predeal_cards}")
    if constraints:
        lines.extend(
            (
                "",
                "// Dealer constraints translated from the TOML rules for these calls.",
            )
        )
        lines.extend(
            f"// {call_label}: {condition}"
            for call_label, condition in constraints
        )
        shape_definitions, expressions = _deduplicate_dealer_shapes(
            tuple(condition for _, condition in constraints)
        )
        lines.extend(shape_definitions)
        lines.append(
            "condition "
            + " && ".join(
                f"({condition})" for condition in expressions
            )
        )
    lines.extend(("", "action printpbn", ""))
    return "\n".join(lines)


def build_dealer_constraints(
    *,
    perspective: Seat,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | BiddingSystem,
    opponent_system: str | Path | BiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    unconstrained_entries: Sequence[int] = (),
    opposite_hcp_range: tuple[int, int] | None = None,
    include_own_calls: bool = False,
) -> list[tuple[str, str]]:
    """Return a (label, Dealer condition) pair for every constrained call."""
    _validate_opposite_hcp_range(opposite_hcp_range)
    constraints = _auction_conditions(
        perspective,
        auction,
        dealer,
        _load_policy(partner_system),
        _load_policy(opponent_system),
        vulnerability,
        frozenset(unconstrained_entries),
        include_own_calls,
    )
    if opposite_hcp_range is not None:
        minimum_hcp, maximum_hcp = opposite_hcp_range
        opposite_seat = perspective.next.next
        constraints.append(
            (
                f"opposite hand has {minimum_hcp}-{maximum_hcp} HCP",
                " && ".join(
                    (
                        f"(hcp({_SEAT_NAMES[opposite_seat]}) >= {minimum_hcp})",
                        f"(hcp({_SEAT_NAMES[opposite_seat]}) <= {maximum_hcp})",
                    )
                ),
            )
        )
    return constraints


def _deduplicate_dealer_shapes(
    conditions: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    pattern = re.compile(r"shape\([^()]*\)")
    matches = [match.group() for condition in conditions for match in pattern.finditer(condition)]
    # Dealer rejects the 32nd shape expression despite reporting a limit of 32.
    if len(matches) < 32:
        return (), tuple(conditions)
    names = {
        expression: f"conditionalshape{index}"
        for index, expression in enumerate(dict.fromkeys(matches), start=1)
    }
    definitions = tuple(f"{name} = {expression}" for expression, name in names.items())
    return definitions, tuple(
        pattern.sub(lambda match: names[match.group()], condition)
        for condition in conditions
    )


def _auction_conditions(
    perspective: Seat,
    auction: Sequence[AuctionEntry],
    dealer: Seat,
    partner_system: _SupportedSystem,
    opponent_system: _SupportedSystem,
    vulnerability: Vulnerability,
    unconstrained_entries: frozenset[int],
    include_own_calls: bool = False,
) -> list[tuple[str, str]]:
    conditions: list[tuple[str, str]] = []
    current_seat = dealer
    current_bid: Bid | None = None
    current_bidder: Seat | None = None
    multiplier = 1
    consecutive_passes = 0
    previous_entries: list[AuctionEntry] = []

    for entry_index, entry in enumerate(auction):
        if not isinstance(entry, AuctionEntry):
            raise TypeError("auction must contain AuctionEntry values.")
        if not isinstance(entry.seat, Seat):
            raise TypeError("Auction entry seats must be Seat values.")
        if entry.seat is not current_seat:
            raise ValueError(
                f"Auction turn expected {current_seat.value}, got {entry.seat.value}."
            )
        legal_calls = _auction._legal_calls(
            current_bid,
            current_bidder,
            multiplier,
            current_seat,
        )
        if entry.call not in legal_calls:
            raise ValueError(
                f"Auction call {entry.call!s} is illegal for seat {entry.seat.value}."
            )
        if consecutive_passes == 3 and current_bid is not None:
            raise ValueError("The auction already ended before its final call.")
        if consecutive_passes == 4 and current_bid is None:
            raise ValueError("The auction already ended before its final call.")

        if (
            (include_own_calls or entry.seat is not perspective)
            and entry_index not in unconstrained_entries
        ):
            policy = (
                partner_system
                if _same_partnership(entry.seat, perspective)
                else opponent_system
            )
            condition = _call_condition(
                entry,
                previous_entries,
                legal_calls,
                policy,
                dealer,
                vulnerability,
            )
            if condition is not None:
                conditions.append(
                    (f"{_SEAT_NAMES[entry.seat]} {entry.call!s}", condition)
                )

        previous_entries.append(entry)
        if isinstance(entry.call, Bid):
            current_bid = entry.call
            current_bidder = entry.seat
            multiplier = 1
            consecutive_passes = 0
        elif entry.call is DoubleCall.DOUBLE:
            multiplier = 2
            consecutive_passes = 0
        elif entry.call is RedoubleCall.REDOUBLE:
            multiplier = 4
            consecutive_passes = 0
        else:
            consecutive_passes += 1
        current_seat = current_seat.next

    if consecutive_passes == 3 and current_bid is not None:
        raise ValueError("The auction is complete; provide an unfinished auction.")
    if consecutive_passes == 4 and current_bid is None:
        raise ValueError("The auction is complete; provide an unfinished auction.")
    if current_seat is not perspective:
        raise ValueError(
            f"The auction is currently awaiting {current_seat.value}, not "
            f"{perspective.value}."
        )
    return conditions


def _call_condition(
    entry: AuctionEntry,
    previous_entries: Sequence[AuctionEntry],
    legal_calls: frozenset[Call],
    policy: _SupportedSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
) -> str | None:
    condition = policy.dealer_call_condition(
        DecisionContext(
            hand=_PASSOUT_HAND.profile,
            auction=tuple(previous_entries),
            legal_calls=legal_calls,
            seat=entry.seat,
            dealer=dealer,
            vulnerability=vulnerability,
        ),
        entry.call,
    )
    if condition.impossible:
        raise ValueError(
            f"Call {entry.call!s} by {entry.seat.value} is inconsistent "
            f"with the {policy.name!r} system."
        )
    return " && ".join(condition.expressions) or None


def _load_policy(
    policy: str | Path | BiddingSystem,
) -> _SupportedSystem:
    if isinstance(policy, (str, Path)):
        return load_system(policy)
    if isinstance(policy, CompositeBiddingSystem):
        return policy
    raise TypeError("System must be a supported policy or a TOML file path.")


def _same_partnership(left: Seat, right: Seat) -> bool:
    return (left in (Seat.NORTH, Seat.SOUTH)) == (
        right in (Seat.NORTH, Seat.SOUTH)
    )


def _validate_count(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_opposite_hcp_range(value: object) -> None:
    if value is None:
        return
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(
            not isinstance(points, int)
            or isinstance(points, bool)
            or not 0 <= points <= 37
            for points in value
        )
        or value[0] > value[1]
    ):
        raise ValueError(
            "opposite_hcp_range must be an inclusive (minimum, maximum) pair "
            "between 0 and 37."
        )


def _parse_call(token: str) -> Call:
    normalized = token.strip().upper()
    if normalized in ("P", "PASS"):
        return PassCall.PASS
    if normalized in ("X", "DOUBLE"):
        return DoubleCall.DOUBLE
    if normalized in ("XX", "REDOUBLE"):
        return RedoubleCall.REDOUBLE
    if len(normalized) < 2 or not normalized[0].isdigit():
        raise ValueError(f"Invalid auction call: {token!r}.")
    try:
        return Bid(int(normalized[0]), Denomination(normalized[1:]))
    except ValueError as error:
        raise ValueError(f"Invalid auction call: {token!r}.") from error


def _parse_hand(value: str) -> CardHand:
    suits = tuple(suit.strip().upper() for suit in value.split("."))
    if len(suits) != 4:
        raise ValueError("Hand must use PBN suit order: spades.hearts.diamonds.clubs.")
    return CardHand((suits[0], suits[1], suits[2], suits[3]))


def _parse_auction(value: str, dealer: Seat) -> tuple[AuctionEntry, ...]:
    tokens = value.replace(",", " ").split()
    entries: list[AuctionEntry] = []
    seat = dealer
    for token in tokens:
        entries.append(AuctionEntry(seat, _parse_call(token)))
        seat = seat.next
    return tuple(entries)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Dealer script constrained by a partial auction."
    )
    parser.add_argument("--seat", required=True, choices=("N", "E", "S", "W"))
    parser.add_argument(
        "--hand",
        required=True,
        help="Known hand in PBN suit order, e.g. AKQ.JT9.87.65432.",
    )
    parser.add_argument("--dealer", required=True, choices=("N", "E", "S", "W"))
    parser.add_argument(
        "--vulnerability",
        required=True,
        choices=("None", "NS", "EW", "All"),
    )
    parser.add_argument(
        "--auction",
        default="",
        help="Calls so far in order, e.g. '1NT PASS PASS'; pass is P or PASS.",
    )
    parser.add_argument("--partner-system", required=True, type=Path)
    parser.add_argument("--opponent-system", required=True, type=Path)
    parser.add_argument("--produce", type=int, default=1)
    parser.add_argument(
        "--generate",
        type=int,
        default=DEFAULT_GENERATE_LIMIT,
        help=(
            "Maximum Dealer attempts before giving up "
            f"(default: {DEFAULT_GENERATE_LIMIT})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the script to this path instead of standard output.",
    )
    args = parser.parse_args(argv)

    try:
        dealer = Seat(args.dealer)
        script = generate_dealer_script(
            perspective=Seat(args.seat),
            hand=_parse_hand(args.hand),
            auction=_parse_auction(args.auction, dealer),
            partner_system=args.partner_system,
            opponent_system=args.opponent_system,
            dealer=dealer,
            vulnerability=Vulnerability(args.vulnerability),
            produce=args.produce,
            generate=args.generate,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    if args.output is None:
        print(script, end="")
    else:
        args.output.write_text(script, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
