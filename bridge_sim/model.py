from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Protocol, TypeAlias

from .imps import calculate_imps


class Seat(str, Enum):
    NORTH = "N"
    EAST = "E"
    SOUTH = "S"
    WEST = "W"

    @property
    def next(self) -> Seat:
        order = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)
        return order[(order.index(self) + 1) % len(order)]


def _same_partnership(left: Seat, right: Seat) -> bool:
    return (left in (Seat.NORTH, Seat.SOUTH)) == (right in (Seat.NORTH, Seat.SOUTH))


class Denomination(str, Enum):
    CLUBS = "C"
    DIAMONDS = "D"
    HEARTS = "H"
    SPADES = "S"
    NOTRUMP = "NT"


_DENOMINATION_ORDER = {
    denomination: index
    for index, denomination in enumerate(Denomination)
}


@dataclass(frozen=True)
class Bid:
    level: int
    denomination: Denomination

    def __post_init__(self) -> None:
        if not 1 <= self.level <= 7:
            raise ValueError("A bridge bid level must be between 1 and 7.")

    def __str__(self) -> str:
        return f"{self.level}{self.denomination.value}"

    @property
    def order(self) -> tuple[int, int]:
        return self.level, _DENOMINATION_ORDER[self.denomination]


class PassCall(str, Enum):
    PASS = "PASS"

    def __str__(self) -> str:
        return self.value


class DoubleCall(str, Enum):
    DOUBLE = "X"

    def __str__(self) -> str:
        return self.value


class RedoubleCall(str, Enum):
    REDOUBLE = "XX"

    def __str__(self) -> str:
        return self.value


Call: TypeAlias = Bid | PassCall | DoubleCall | RedoubleCall


@dataclass(frozen=True)
class HandProfile:
    """Auction-relevant facts, optionally including rank detail by suit."""

    hcp: int
    shape: tuple[int, int, int, int]
    suit_hcp: tuple[int, int, int, int] | None = None
    suit_honors: tuple[str, str, str, str] | None = None
    suit_intermediates: tuple[str, str, str, str] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.hcp, int)
            or isinstance(self.hcp, bool)
            or not 0 <= self.hcp <= 37
        ):
            raise ValueError("HCP must be between 0 and 37.")
        if not isinstance(self.shape, tuple) or len(self.shape) != 4:
            raise ValueError("A hand shape must contain four suit lengths.")
        if any(
            not isinstance(length, int)
            or isinstance(length, bool)
            or not 0 <= length <= 13
            for length in self.shape
        ):
            raise ValueError("Each suit length must be an integer between 0 and 13.")
        if sum(self.shape) != 13:
            raise ValueError("The four suit lengths in a hand must total 13.")
        if self.suit_hcp is not None:
            if not isinstance(self.suit_hcp, tuple) or len(self.suit_hcp) != 4:
                raise ValueError("Suit HCP must contain four suit values.")
            if any(
                not isinstance(points, int)
                or isinstance(points, bool)
                or not 0 <= points <= 10
                for points in self.suit_hcp
            ):
                raise ValueError("Each suit HCP value must be an integer from 0 to 10.")
            if sum(self.suit_hcp) != self.hcp:
                raise ValueError("Suit HCP values must total the hand's HCP.")
        if self.suit_honors is not None:
            if (
                not isinstance(self.suit_honors, tuple)
                or len(self.suit_honors) != 4
            ):
                raise ValueError("Suit honors must contain four suit values.")
            if any(
                not isinstance(honors, str)
                or any(rank not in "AKQJ" for rank in honors)
                or len(set(honors)) != len(honors)
                for honors in self.suit_honors
            ):
                raise ValueError(
                    "Each suit honor string must contain distinct A, K, Q, or J ranks."
                )
            honor_points = {"A": 4, "K": 3, "Q": 2, "J": 1}
            calculated_suit_hcp = tuple(
                sum(honor_points[rank] for rank in honors)
                for honors in self.suit_honors
            )
            if sum(calculated_suit_hcp) > self.hcp:
                raise ValueError("Suit honors cannot exceed the hand's HCP.")
            if self.suit_hcp is not None:
                if calculated_suit_hcp != self.suit_hcp:
                    raise ValueError(
                        "Suit honors must agree with the per-suit HCP values."
                    )
        if self.suit_intermediates is not None:
            if (
                not isinstance(self.suit_intermediates, tuple)
                or len(self.suit_intermediates) != 4
            ):
                raise ValueError("Suit intermediates must contain four suit values.")
            if any(
                not isinstance(ranks, str)
                or any(rank not in "T9" for rank in ranks)
                or len(set(ranks)) != len(ranks)
                or len(ranks) > self.shape[index]
                for index, ranks in enumerate(self.suit_intermediates)
            ):
                raise ValueError(
                    "Each suit-intermediate string must contain distinct T or 9 "
                    "ranks and not exceed the suit length."
                )

    @property
    def canonical_shape(self) -> tuple[int, int, int, int]:
        first, second, third, fourth = sorted(self.shape, reverse=True)
        return first, second, third, fourth


@dataclass(frozen=True)
class Deal:
    """Profiles for an already supplied deal, keyed by compass seat.

    This auction-only representation deliberately does not create, store, or
    validate cards. An adapter for an existing card-based deal can provide each
    hand's HCP and suit lengths here.
    """

    hands: Mapping[Seat, HandProfile]

    def __post_init__(self) -> None:
        copied_hands = dict(self.hands)
        if set(copied_hands) != set(Seat):
            raise ValueError("A deal must provide one hand profile for each seat.")
        if any(not isinstance(hand, HandProfile) for hand in copied_hands.values()):
            raise TypeError("Each seat must map to a HandProfile.")
        object.__setattr__(self, "hands", MappingProxyType(copied_hands))

    def hand_for(self, seat: Seat) -> HandProfile:
        return self.hands[seat]


class AuctionDeal(Protocol):
    def hand_for(self, seat: Seat) -> HandProfile:
        """Return the auction-relevant profile for a seat."""
        ...


@dataclass(frozen=True)
class AuctionEntry:
    seat: Seat
    call: Call

    def __str__(self) -> str:
        return f"{self.seat.value}: {self.call}"


@dataclass(frozen=True)
class Contract:
    level: int
    denomination: Denomination
    declarer: Seat
    multiplier: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.multiplier, int)
            or isinstance(self.multiplier, bool)
            or self.multiplier not in (1, 2, 4)
        ):
            raise ValueError("A contract multiplier must be 1, 2, or 4.")

    def __str__(self) -> str:
        suffix = {1: "", 2: "X", 4: "XX"}[self.multiplier]
        return (
            f"{self.level}{self.denomination.value}{suffix} "
            f"by {self.declarer.value}"
        )


@dataclass(frozen=True)
class ParResult:
    contract: Contract | None
    trick_delta: int | None
    score_ns: int
    alternative_contracts: tuple[Contract, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.score_ns, int) or isinstance(self.score_ns, bool):
            raise ValueError("A par score must be an integer.")
        if self.contract is not None and not isinstance(self.contract, Contract):
            raise TypeError("A par contract must be a Contract.")
        if not isinstance(self.alternative_contracts, tuple) or any(
            not isinstance(contract, Contract)
            for contract in self.alternative_contracts
        ):
            raise TypeError("Alternative par contracts must be a tuple of Contracts.")
        if (
            (self.contract is None and self.alternative_contracts)
            or self.contract in self.alternative_contracts
            or len(set(self.alternative_contracts)) != len(self.alternative_contracts)
        ):
            raise ValueError("Alternative par contracts must be unique par contracts.")
        if (self.contract is None) != (self.trick_delta is None):
            raise ValueError("Par contract and trick delta must be provided together.")
        if self.trick_delta is not None and (
            not isinstance(self.trick_delta, int)
            or isinstance(self.trick_delta, bool)
            or not -13 <= self.trick_delta <= 13
        ):
            raise ValueError("A par trick delta must be an integer between -13 and 13.")
        if self.contract is None and self.score_ns != 0:
            raise ValueError("A passed-out par must have a score of zero.")

    @property
    def contracts(self) -> tuple[Contract, ...]:
        if self.contract is None:
            return ()
        return (self.contract, *self.alternative_contracts)


@dataclass(frozen=True)
class AuctionResult:
    entries: tuple[AuctionEntry, ...]
    contract: Contract | None
    trick_delta: int | None = None
    score_ns: int | None = None
    par_result: ParResult | None = None

    def __post_init__(self) -> None:
        if self.trick_delta is not None and (
            not isinstance(self.trick_delta, int)
            or isinstance(self.trick_delta, bool)
            or not -13 <= self.trick_delta <= 13
        ):
            raise ValueError("A trick delta must be an integer between -13 and 13.")
        if self.contract is None and self.trick_delta is not None:
            raise ValueError("A passed-out auction cannot have a trick delta.")
        if self.score_ns is not None and (
            not isinstance(self.score_ns, int)
            or isinstance(self.score_ns, bool)
        ):
            raise ValueError("The attained score must be an integer.")
        if (self.score_ns is None) != (self.par_result is None):
            raise ValueError("Attained score and par result must be provided together.")
        if self.score_ns is not None and (
            self.contract is None or self.trick_delta is None
        ):
            raise ValueError("Scores require a contract and a trick delta.")

    @property
    def passed_out(self) -> bool:
        return self.contract is None

    @property
    def par_contract(self) -> Contract | None:
        return None if self.par_result is None else self.par_result.contract

    @property
    def par_score_ns(self) -> int | None:
        return None if self.par_result is None else self.par_result.score_ns

    @property
    def score_vs_par(self) -> int | None:
        if self.score_ns is None or self.par_result is None:
            return None
        return self.score_ns - self.par_result.score_ns

    @property
    def imps_vs_par(self) -> int | None:
        score_difference = self.score_vs_par
        if score_difference is None:
            return None
        return calculate_imps(score_difference)

    @property
    def transcript(self) -> str:
        return " ".join(str(entry) for entry in self.entries)
