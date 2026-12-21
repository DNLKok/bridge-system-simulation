"""Detect Dealer constraint sets that no deal can satisfy, before a long search."""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .auction_assistant import _deduplicate_dealer_shapes
from .deals import CardHand, NoDealsGeneratedError

QUICK_GENERATE_LIMIT = 2_000_000
PROBE_GENERATE_LIMIT = 5_000_000
PROBE_PRODUCE = 300
PROBE_TIMEOUT_SECONDS = 120.0

_SEATS = ("north", "east", "south", "west")
_SEAT_PATTERN = re.compile(r"\b(north|east|south|west)\b")
_SUITS = ("spades", "hearts", "diamonds", "clubs")
_QUANTITIES = (("hcp", 40), *((suit, 13) for suit in _SUITS))
_FREQUENCY_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s*$")
_cache: dict[tuple, str | None] = {}


class InfeasibleConstraintsError(NoDealsGeneratedError):
    """The constraints cannot hold on any deal, so searching would never finish."""


def verify_constraints_feasible(
    conditions: Sequence[str],
    *,
    predeal: tuple[str, CardHand] | None = None,
    executable: str = "dealer",
) -> None:
    """Raise if the per-seat constraints cannot add up to a real deal.

    Each condition that mentions a single seat is probed with Dealer to find the
    HCP and suit lengths that seat can hold. The seats' possible ranges must then
    be able to sum to 40 HCP and 13 cards in each suit. Conditions that mention
    several seats are not probed; they can only make the real search harder.
    """
    key = (tuple(conditions), _predeal_text(predeal) if predeal else None)
    if key not in _cache:
        _cache[key] = _infeasibility_reason(conditions, predeal, executable)
    reason = _cache[key]
    if reason is not None:
        raise InfeasibleConstraintsError(reason)


def _infeasibility_reason(
    conditions: Sequence[str],
    predeal: tuple[str, CardHand] | None,
    executable: str,
) -> str | None:
    by_seat: dict[str, list[str]] = {}
    for condition in conditions:
        seats = set(_SEAT_PATTERN.findall(condition))
        if len(seats) == 1:
            by_seat.setdefault(next(iter(seats)), []).append(condition)

    ranges: dict[str, dict[str, tuple[int, int]]] = {}
    for seat in _SEATS:
        if predeal is not None and predeal[0] == seat:
            hand = predeal[1]
            ranges[seat] = {
                "hcp": (hand.hcp, hand.hcp),
                **{
                    suit: (len(cards), len(cards))
                    for suit, cards in zip(_SUITS, hand.suits, strict=True)
                },
            }
        elif seat in by_seat:
            probed = _probe_seat(seat, by_seat[seat], predeal, executable)
            if probed is None:
                continue
            if not probed:
                return (
                    f"No {seat} hand satisfies {_describe(by_seat[seat])} "
                    f"in {PROBE_GENERATE_LIMIT:,} random deals, so these calls "
                    "cannot all be made by that hand."
                )
            ranges[seat] = probed
        else:
            ranges[seat] = {name: (0, total) for name, total in _QUANTITIES}

    for name, total in _QUANTITIES:
        known = [ranges[seat][name] for seat in _SEATS if seat in ranges]
        if len(known) < len(_SEATS):
            continue
        lowest = sum(low for low, _ in known)
        highest = sum(high for _, high in known)
        if not lowest <= total <= highest:
            detail = ", ".join(
                f"{seat} {_span(ranges[seat][name])}" for seat in _SEATS
            )
            side = "at most" if highest < total else "at least"
            limit = highest if highest < total else lowest
            return (
                f"The calls need {side} {limit} {name.upper() if name == 'hcp' else name}"
                f" in total, but a deal has exactly {total} ({detail})."
            )
    return None


def _probe_seat(
    seat: str,
    conditions: Sequence[str],
    predeal: tuple[str, CardHand] | None,
    executable: str,
) -> dict[str, tuple[int, int]] | None:
    """Return the HCP and suit-length ranges seen for the seat, or None if unknown."""
    definitions, expressions = _deduplicate_dealer_shapes(conditions)
    lines = [f"generate {PROBE_GENERATE_LIMIT}", f"produce {PROBE_PRODUCE}"]
    if predeal is not None:
        lines.append(_predeal_text(predeal))
    lines.extend(definitions)
    lines.append("condition " + " && ".join(f"({text})" for text in expressions))
    lines.append(
        "action "
        + ", ".join(
            f'frequency "{name}" ({name}({seat}), 0, {total})'
            for name, total in _QUANTITIES
        )
    )
    with tempfile.TemporaryDirectory(prefix="bridge-feasibility-") as directory:
        script = Path(directory) / "probe.dealer"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            result = subprocess.run(
                [executable, "-s", "1", str(script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=PROBE_TIMEOUT_SECONDS,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
    if result.returncode != 0:
        return None

    seen: dict[str, list[int]] = {}
    current: list[int] | None = None
    for line in result.stdout.splitlines():
        if line.startswith("Frequency "):
            current = seen.setdefault(line.split()[1].rstrip(":"), [])
        elif current is not None and (row := _FREQUENCY_ROW.match(line)):
            if int(row.group(2)) > 0:
                current.append(int(row.group(1)))
    if not all(seen.get(name) is not None for name, _ in _QUANTITIES):
        return None
    if not seen["hcp"]:
        return {}
    return {name: (min(values), max(values)) for name, values in seen.items()}


def _predeal_text(predeal: tuple[str, CardHand]) -> str:
    seat, hand = predeal
    cards = ", ".join(
        f"{letter}{ranks}"
        for letter, ranks in zip("SHDC", hand.suits, strict=True)
        if ranks
    )
    return f"predeal {seat} {cards}"


def _span(bounds: tuple[int, int]) -> str:
    low, high = bounds
    return str(low) if low == high else f"{low}-{high}"


def _describe(conditions: Sequence[str]) -> str:
    text = " && ".join(conditions)
    return text if len(text) <= 160 else text[:157] + "..."
