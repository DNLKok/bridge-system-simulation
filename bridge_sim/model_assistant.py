from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace
from statistics import mean, median
from pathlib import Path
from typing import Callable, Protocol, Sequence

from . import auction as _auction
from .auction_assistant import (
    DEFAULT_GENERATE_LIMIT,
    _parse_auction,
    _parse_hand,
    _validate_opposite_hcp_range,
    build_dealer_constraints,
    generate_dealer_script,
)
from .dds import TablesPBN4Solver
from .deals import (
    CardHand,
    DealerProvider,
    NoDealsGeneratedError,
    PBNBoard,
    Vulnerability,
)
from .feasibility import QUICK_GENERATE_LIMIT, verify_constraints_feasible
from .imps import calculate_imps
from .model import (
    AuctionEntry,
    Bid,
    Call,
    Contract,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    RedoubleCall,
    Seat,
)
from .par import TrickTable, calculate_par_result
from .scoring import calculate_score_ns
from .systems import (
    CompositeBiddingSystem,
    DecisionContext,
    OutOfBookDecision,
    _context_with_public_signals,
    _matches_module_opening,
    _public_signal_matches,
    _two_level_preempt_opener_reply,
    load_system,
)

DEFAULT_N = _auction.DEFAULT_SIMULATION_N


class InsufficientDealsGeneratedError(RuntimeError):
    """Dealer found some compatible deals, but fewer than requested."""


class _BoardProvider(Protocol):
    def generate(
        self,
        script_path: str | Path,
        *,
        seed: int,
    ) -> Iterable[PBNBoard]:
        """Generate boards from a Dealer script."""
        ...


class _TrickTableSolver(Protocol):
    def solve_trick_tables(
        self,
        boards: Sequence[PBNBoard],
    ) -> tuple[dict[Denomination, dict[Seat, int]], ...]:
        """Solve every board in one batch."""
        ...


@dataclass(frozen=True)
class ModelAssistantResult:
    boards: tuple[PBNBoard, ...]
    trick_tables: tuple[TrickTable, ...]
    out_of_book: bool
    system_call: Call | None
    ratings: tuple[CallRating, ...]
    recommended_call: Call

    def __post_init__(self) -> None:
        if len(self.boards) != len(self.trick_tables):
            raise ValueError("There must be one DDS trick table for each board.")
        if not self.ratings:
            raise ValueError("At least one legal call must be rated.")


@dataclass(frozen=True)
class CallRating:
    call: Call
    expected_imps: float
    note: str | None = None


def _warn_no_compatible_deals() -> None:
    warnings.warn(
        "Dealer produced no deals within the configured attempt limit; "
        "the auction constraints appear incompatible. Passing instead.",
        RuntimeWarning,
        stacklevel=2,
    )


def rate_candidate_calls(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    candidates: Sequence[Call],
    n: int = DEFAULT_N,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
    opposite_hcp_range: tuple[int, int] | None = None,
    bid_declarer: Seat | None = None,
    allow_hypothetical_contracts: bool = False,
    pass_actual_multiplier: bool = False,
) -> tuple[CallRating, ...]:
    """Rate supplied calls against par; opt in to scoring unavailable contracts."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("candidates must be a non-empty sequence without duplicates.")
    if bid_declarer is not None and bid_declarer not in (
        perspective, perspective.next.next
    ):
        raise ValueError("bid_declarer must be on the perspective's partnership.")
    _validate_opposite_hcp_range(opposite_hcp_range)
    legal_calls, standing_contract = _auction_state(
        auction,
        dealer,
        perspective,
    )
    illegal_candidates = {
        call for call in candidates
        if call not in legal_calls
        and not (allow_hypothetical_contracts and isinstance(call, Bid))
    }
    if illegal_candidates:
        raise ValueError(
            "Cannot simulate illegal call(s): "
            + ", ".join(str(call) for call in illegal_candidates)
            + "."
        )
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()
    boards, trick_tables = _sample_auction_boards(
        perspective=perspective,
        hand=hand,
        auction=auction,
        partner_system=partner_system,
        opponent_system=opponent_system,
        dealer=dealer,
        vulnerability=vulnerability,
        n=n,
        seed=seed,
        generate=generate,
        provider=provider,
        solver=solver,
        unconstrained_entries=unconstrained_entries,
        opposite_hcp_range=opposite_hcp_range,
    )
    return _rate_calls(
        boards,
        trick_tables,
        frozenset(candidates),
        standing_contract,
        perspective,
        auction,
        bid_declarer,
        pass_actual_multiplier=(
            pass_actual_multiplier
            or (PassCall.PASS in candidates and DoubleCall.DOUBLE in candidates)
        ),
    )


def rate_expected_fit(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    candidates: Sequence[Call],
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> Call:
    """Choose the suit with the largest sampled average partnership length."""
    legal_calls, _ = _auction_state(auction, dealer, perspective)
    if not candidates or len(set(candidates)) != len(candidates) or any(
        call not in legal_calls for call in candidates
    ):
        raise ValueError("Expected-fit candidates must be distinct legal calls.")
    boards, _ = _sample_auction_boards(
        perspective=perspective, hand=hand, auction=auction,
        partner_system=partner_system, opponent_system=opponent_system,
        dealer=dealer, vulnerability=vulnerability, n=n, seed=seed, generate=generate,
        provider=dealer_provider if dealer_provider is not None else DealerProvider(),
        solver=TablesPBN4Solver(), unconstrained_entries=unconstrained_entries,
        solve_tables=False,
    )
    return _best_sampled_fit(boards, perspective, auction, candidates)


def _best_sampled_fit(
    boards: Sequence[PBNBoard], perspective: Seat,
    auction: Sequence[AuctionEntry], candidates: Sequence[Call],
) -> Call:
    standing = next((entry for entry in reversed(auction) if isinstance(entry.call, Bid)), None)
    if standing is None or standing.seat not in (perspective, perspective.next.next):
        raise ValueError("Expected-fit selection requires a partnership contract.")
    suits = (Denomination.SPADES, Denomination.HEARTS, Denomination.DIAMONDS, Denomination.CLUBS)
    if not boards or not candidates:
        raise ValueError("Expected-fit selection requires boards and candidate calls.")

    def total_length(call: Call) -> int:
        contract = standing.call if call is PassCall.PASS else call
        if not isinstance(contract, Bid) or contract.denomination not in suits:
            raise ValueError("Expected-fit candidates must be suit bids or pass.")
        index = suits.index(contract.denomination)
        return sum(
            board.hands[perspective].shape[index] + board.hands[perspective.next.next].shape[index]
            for board in boards
        )

    return max(candidates, key=total_length)


def _competitive_two_level_major_response(auction: Sequence[AuctionEntry]) -> bool:
    calls = tuple(entry.call for entry in auction)
    if len(calls) < 4 or any(call is not PassCall.PASS for call in calls[:-4]):
        return False
    opening, first_interference, raise_call, interference = calls[-4:]
    return (
        isinstance(opening, Bid)
        and opening.level == 1
        and isinstance(raise_call, Bid)
        and raise_call.level == 2
        and raise_call.denomination in (Denomination.HEARTS, Denomination.SPADES)
        and (
            raise_call.denomination is opening.denomination
            or (
                (opening, first_interference, raise_call) in (
                    (Bid(1, Denomination.CLUBS), Bid(1, Denomination.DIAMONDS), Bid(2, Denomination.HEARTS)),
                    (Bid(1, Denomination.CLUBS), Bid(1, Denomination.DIAMONDS), Bid(2, Denomination.SPADES)),
                    (Bid(1, Denomination.CLUBS), Bid(1, Denomination.HEARTS), Bid(2, Denomination.SPADES)),
                    (Bid(1, Denomination.DIAMONDS), Bid(1, Denomination.HEARTS), Bid(2, Denomination.SPADES)),
                )
            )
        )
        and (
            first_interference is PassCall.PASS
            or first_interference is DoubleCall.DOUBLE
            or (
                isinstance(first_interference, Bid)
                and first_interference.denomination is not Denomination.NOTRUMP
                and first_interference.denomination is not opening.denomination
            )
        )
        and (
            interference is DoubleCall.DOUBLE
            or (
                isinstance(interference, Bid)
                and interference.order < Bid(3, raise_call.denomination).order
                and (
                    first_interference is PassCall.PASS
                    or (
                        interference.denomination is not Denomination.NOTRUMP
                        and interference.denomination is not opening.denomination
                        and (
                            not isinstance(first_interference, Bid)
                            or interference.denomination is not first_interference.denomination
                        )
                    )
                )
            )
        )
    )


def _competitive_raise_unconstrained_entries(
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    unconstrained_entries: Sequence[int],
) -> tuple[int, ...]:
    opening_index = next(
        (index for index, entry in enumerate(auction) if entry.call is not PassCall.PASS),
        len(auction),
    )
    interference_index = opening_index + 3
    if not (
        interference_index < len(auction)
        and _competitive_two_level_major_response(auction[:interference_index + 1])
        and auction[interference_index].call == Bid(2, Denomination.NOTRUMP)
    ):
        return tuple(unconstrained_entries)
    system = (
        partner_system if isinstance(partner_system, CompositeBiddingSystem)
        else load_system(partner_system)
    )
    if any(rule.competitive_pass_blast for module in system.modules for rule in module.rules):
        return tuple(dict.fromkeys((*unconstrained_entries, interference_index)))
    return tuple(unconstrained_entries)


def rate_pass_blast_invite(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    candidates: Sequence[Call],
    fit_suit: Denomination | None,
    partner_hcp_range: tuple[int, int] | None,
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> tuple[Call, Call]:
    unconstrained_entries = _competitive_raise_unconstrained_entries(
        auction, partner_system, unconstrained_entries,
    )
    legal_calls, standing_contract = _auction_state(auction, dealer, perspective)
    if fit_suit is None:
        if not candidates or any(
            not isinstance(call, Bid) or call.denomination is Denomination.NOTRUMP
            for call in candidates
        ):
            raise ValueError("Multi-suit pass-blast-invite requires suit contracts.")
        expected_candidates = set(candidates)
    elif fit_suit in (Denomination.HEARTS, Denomination.SPADES):
        partscore: Call = Bid(2, fit_suit)
        if Bid(2, fit_suit) not in legal_calls or (
            standing_contract is not None
            and standing_contract.level == 2
            and standing_contract.denomination is fit_suit
            and _auction._partnership(standing_contract.declarer)
            == _auction._partnership(perspective)
        ):
            partscore = PassCall.PASS
        expected_candidates = {partscore, Bid(4, fit_suit)}
    elif fit_suit is Denomination.DIAMONDS:
        expected_candidates = {
            PassCall.PASS,
            Bid(3, Denomination.NOTRUMP),
            Bid(5, Denomination.DIAMONDS),
        }
    else:
        raise ValueError("Pass-blast-invite requires a major or diamond fit.")
    if set(candidates) != expected_candidates or not set(candidates) <= legal_calls:
        raise ValueError("Pass-blast-invite candidate calls must be legal for the fit.")
    _validate_opposite_hcp_range(partner_hcp_range)
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()
    pass_actual_multiplier = (
        fit_suit in (Denomination.HEARTS, Denomination.SPADES)
        and PassCall.PASS in candidates
        and _competitive_two_level_major_response(auction)
    )
    results: list[Call | None] = [None, None]
    if partner_hcp_range is not None and partner_hcp_range[1] - partner_hcp_range[0] < 4:
        for index, endpoint in enumerate(partner_hcp_range):
            if index == 1 and endpoint == partner_hcp_range[0]:
                results[index] = results[0]
                continue
            try:
                ratings = rate_candidate_calls(
                    perspective=perspective, hand=hand, auction=auction,
                    partner_system=partner_system, opponent_system=opponent_system,
                    dealer=dealer, vulnerability=vulnerability,
                    n=n, seed=seed, generate=generate,
                    unconstrained_entries=unconstrained_entries, candidates=candidates,
                    dealer_provider=provider, dds_solver=solver,
                    opposite_hcp_range=(endpoint, endpoint),
                    pass_actual_multiplier=pass_actual_multiplier,
                )
            except (
                NoDealsGeneratedError,
                InsufficientDealsGeneratedError,
                TimeoutError,
            ) as error:
                warnings.warn(
                    f"Insufficient compatible deals at partner's {endpoint} HCP endpoint "
                    f"({error}); "
                    "using the corresponding sampled trick-strength half.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                results[index] = _highest_rated_call(candidates, ratings)
    if any(result is None for result in results):
        boards, tables = _sample_auction_boards(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability,
            n=n, seed=seed, generate=generate,
            unconstrained_entries=unconstrained_entries,
            provider=provider, solver=solver,
        )
        declaring_side = perspective in (Seat.NORTH, Seat.SOUTH)
        suits = (
            {call.denomination for call in candidates if isinstance(call, Bid)}
            if fit_suit is None else {fit_suit}
        )
        declarers = {
            suit: next(
                (
                    entry.seat for entry in auction
                    if (entry.seat in (Seat.NORTH, Seat.SOUTH)) is declaring_side
                    and isinstance(entry.call, Bid)
                    and entry.call.denomination is suit
                ),
                perspective,
            )
            for suit in suits
        }
        ordered = sorted(
            zip(boards, tables, strict=True),
            key=lambda item: max(item[1][suit][declarer] for suit, declarer in declarers.items()),
        )
        half = (len(ordered) + 1) // 2
        groups = (ordered[:half], ordered[-half:])
        for index, group in enumerate(groups):
            if results[index] is None:
                ratings = _rate_calls(
                    tuple(board for board, _ in group),
                    tuple(table for _, table in group),
                    frozenset(candidates), standing_contract, perspective, auction,
                    pass_actual_multiplier=pass_actual_multiplier,
                )
                results[index] = _highest_rated_call(candidates, ratings)
    minimum, maximum = results
    assert minimum is not None and maximum is not None
    return minimum, maximum


def rate_pass_blast_notrump(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    majors: Sequence[Denomination],
    partner_hcp_range: tuple[int, int] | None,
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> tuple[bool, bool]:
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    legal_calls, standing = _auction_state(auction, dealer, perspective)
    if len(set(majors)) != len(majors) or any(
        suit not in (Denomination.HEARTS, Denomination.SPADES) for suit in majors
    ):
        raise ValueError("Possible majors must be distinct hearts or spades.")
    _validate_opposite_hcp_range(partner_hcp_range)
    partscore: tuple[Call, ...] = (
        PassCall.PASS, Bid(2, Denomination.NOTRUMP), *(Bid(3, suit) for suit in majors),
    )
    games: tuple[Call, ...] = (
        Bid(3, Denomination.NOTRUMP), *(Bid(4, suit) for suit in majors),
    )
    if not set((*partscore, *games)) <= legal_calls:
        raise ValueError("Pass-blast-invite notrump candidates must all be legal.")
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()

    def sample(bounds: tuple[int, int] | None):
        return _sample_auction_boards(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
            generate=generate, provider=provider, solver=solver,
            unconstrained_entries=unconstrained_entries, opposite_hcp_range=bounds,
        )

    def score(call: Call, board: PBNBoard, table: TrickTable) -> int:
        value = _score_call_ns(call, table, board.vulnerability, perspective, standing, auction)
        return value if perspective in (Seat.NORTH, Seat.SOUTH) else -value

    def evaluate(boards: Sequence[PBNBoard], tables: Sequence[TrickTable], minimum: bool) -> bool:
        if not majors:
            ratings = _rate_calls(
                boards, tables, frozenset((*partscore, *games)), standing, perspective, auction,
            )
            chosen = _highest_rated_call((*partscore, *games), ratings)
            return chosen == (games[0] if minimum else PassCall.PASS)
        partscore_imps: list[int] = []
        game_imps: list[int] = []
        for board, table in zip(boards, tables, strict=True):
            par = calculate_par_result(table, board.dealer, board.vulnerability).score_ns
            par = par if perspective in (Seat.NORTH, Seat.SOUTH) else -par
            partscore_imps.append(max(
                calculate_imps(score(call, board, table) - par) for call in partscore
            ))
            game_imps.append(max(
                calculate_imps(score(call, board, table) - par) for call in games
            ))
        game_wins = mean(game_imps) > mean(partscore_imps)
        return game_wins if minimum else not game_wins

    return _rate_grouped_endpoints(
        sample, evaluate,
        lambda board, table: max(
            score(call, board, table)
            for call in (Bid(1, Denomination.NOTRUMP), *(Bid(2, suit) for suit in majors))
        ),
        partner_hcp_range,
    )


def _rate_grouped_endpoints(
    sample: Callable[
        [tuple[int, int] | None],
        tuple[tuple[PBNBoard, ...], tuple[TrickTable, ...]],
    ],
    evaluate: Callable[[Sequence[PBNBoard], Sequence[TrickTable], bool], bool],
    strength: Callable[[PBNBoard, TrickTable], int],
    partner_hcp_range: tuple[int, int] | None,
) -> tuple[bool, bool]:
    results: list[bool | None] = [None, None]
    if partner_hcp_range is not None and partner_hcp_range[1] - partner_hcp_range[0] < 4:
        endpoint_boards: tuple[tuple[PBNBoard, ...], tuple[TrickTable, ...]] | None = None
        for index, endpoint in enumerate(partner_hcp_range):
            if index == 1 and endpoint == partner_hcp_range[0]:
                if endpoint_boards is not None:
                    results[index] = evaluate(*endpoint_boards, False)
                continue
            try:
                endpoint_boards = sample((endpoint, endpoint))
            except (
                NoDealsGeneratedError,
                InsufficientDealsGeneratedError,
                TimeoutError,
            ) as error:
                warnings.warn(
                    f"Insufficient compatible deals at partner's {endpoint} HCP endpoint "
                    f"({error}); "
                    "using the corresponding sampled strength half.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                results[index] = evaluate(*endpoint_boards, index == 0)
    if any(result is None for result in results):
        boards, tables = sample(None)
        ordered = sorted(
            zip(boards, tables, strict=True),
            key=lambda item: strength(item[0], item[1]),
        )
        half = (len(ordered) + 1) // 2
        for index, group in enumerate((ordered[:half], ordered[-half:])):
            if results[index] is None:
                results[index] = evaluate(
                    tuple(board for board, _ in group),
                    tuple(table for _, table in group),
                    index == 0,
                )
    minimum, maximum = results
    assert minimum is not None and maximum is not None
    return minimum, maximum


def rate_xynt_majors(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    partscores: Sequence[Call],
    games: Sequence[Call],
    partner_hcp_range: tuple[int, int] | None,
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> tuple[bool, bool]:
    legal_calls, standing = _auction_state(auction, dealer, perspective)
    if not partscores or not games or not set((*partscores, *games)) <= legal_calls:
        raise ValueError("XYNT simulation requires legal partscore and game candidates.")
    _validate_opposite_hcp_range(partner_hcp_range)
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()

    def sample(bounds: tuple[int, int] | None):
        return _sample_auction_boards(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
            generate=generate, provider=provider, solver=solver,
            unconstrained_entries=unconstrained_entries, opposite_hcp_range=bounds,
        )

    def score(call: Call, board: PBNBoard, table: TrickTable) -> int:
        value = _score_call_ns(call, table, board.vulnerability, perspective, standing, auction)
        return value if perspective in (Seat.NORTH, Seat.SOUTH) else -value

    def evaluate(boards: Sequence[PBNBoard], tables: Sequence[TrickTable], minimum: bool) -> bool:
        part_imps, game_imps = [], []
        for board, table in zip(boards, tables, strict=True):
            par = calculate_par_result(table, board.dealer, board.vulnerability).score_ns
            par = par if perspective in (Seat.NORTH, Seat.SOUTH) else -par
            part_imps.append(max(calculate_imps(score(call, board, table) - par) for call in partscores))
            game_imps.append(max(calculate_imps(score(call, board, table) - par) for call in games))
        game_wins = mean(game_imps) > mean(part_imps)
        return game_wins if minimum else not game_wins

    return _rate_grouped_endpoints(
        sample, evaluate,
        lambda board, table: max(score(call, board, table) for call in partscores),
        partner_hcp_range,
    )


def rate_preempt_response(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    partscores: Sequence[Call],
    games: Sequence[Call],
    preferred_games: Sequence[Call],
    partner_hcp_range: tuple[int, int] | None,
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> tuple[bool, bool, Call, Call]:
    legal_calls, standing = _auction_state(auction, dealer, perspective)
    if (
        not partscores or not games or not preferred_games
        or not set((*partscores, *games)) <= legal_calls
        or not set(preferred_games) <= set(games)
    ):
        raise ValueError("Preempt simulation requires legal partscore and game candidates.")
    _validate_opposite_hcp_range(partner_hcp_range)
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()
    best: list[Call | None] = [None, None]

    def sample(bounds: tuple[int, int] | None):
        return _sample_auction_boards(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
            generate=generate, provider=provider, solver=solver,
            unconstrained_entries=unconstrained_entries, opposite_hcp_range=bounds,
        )

    def score(call: Call, board: PBNBoard, table: TrickTable) -> int:
        value = _score_call_ns(call, table, board.vulnerability, perspective, standing, auction)
        return value if perspective in (Seat.NORTH, Seat.SOUTH) else -value

    def evaluate(boards: Sequence[PBNBoard], tables: Sequence[TrickTable], minimum: bool) -> bool:
        scores: dict[Call, list[int]] = {call: [] for call in (*partscores, *games)}
        part_imps, game_imps = [], []
        for board, table in zip(boards, tables, strict=True):
            par = calculate_par_result(table, board.dealer, board.vulnerability).score_ns
            par = par if perspective in (Seat.NORTH, Seat.SOUTH) else -par
            for call, values in scores.items():
                values.append(calculate_imps(score(call, board, table) - par))
            part_imps.append(max(scores[call][-1] for call in partscores))
            game_imps.append(max(scores[call][-1] for call in games))
        choices = preferred_games if minimum else partscores
        best[0 if minimum else 1] = max(choices, key=lambda call: mean(scores[call]))
        game_wins = mean(game_imps) > mean(part_imps)
        return game_wins if minimum else not game_wins

    minimum_game, maximum_partscore = _rate_grouped_endpoints(
        sample, evaluate,
        lambda board, table: max(score(call, board, table) for call in partscores),
        partner_hcp_range,
    )
    best_game, best_partscore = best
    assert best_game is not None and best_partscore is not None
    return minimum_game, maximum_partscore, best_game, best_partscore


def _preempt_notrump_scores(
    perspective: Seat, auction: Sequence[AuctionEntry], dealer: Seat,
    boards: Sequence[PBNBoard], tables: Sequence[TrickTable],
) -> list[int]:
    _, standing = _auction_state(auction, dealer, perspective)
    values = [
        _score_call_ns(
            Bid(3, Denomination.NOTRUMP), table, board.vulnerability,
            perspective, standing, auction,
        )
        for board, table in zip(boards, tables, strict=True)
    ]
    return values if perspective in (Seat.NORTH, Seat.SOUTH) else [-value for value in values]


def rate_preempt_maximum(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    n: int,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> bool:
    """Rank the actual hand amongst public-only hands; tied ranks are minimum."""
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()

    def sample(known_hand: CardHand | None):
        return _sample_auction_boards(
            perspective=perspective, hand=known_hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
            generate=generate, provider=provider, solver=solver,
            unconstrained_entries=unconstrained_entries,
        )

    public_scores = _preempt_notrump_scores(perspective, auction, dealer, *sample(None))
    actual_score = mean(_preempt_notrump_scores(perspective, auction, dealer, *sample(hand)))
    return actual_score > median([*public_scores, actual_score])


def run_model_assistant(
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    n: int = DEFAULT_N,
    seed: int,
    generate: int = DEFAULT_GENERATE_LIMIT,
    advanced: bool = False,
    dealer_provider: _BoardProvider | None = None,
    dds_solver: _TrickTableSolver | None = None,
    unconstrained_entries: Sequence[int] = (),
) -> ModelAssistantResult:
    """Rate legal calls, optionally using one partner-simulation level out of book."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not isinstance(advanced, bool):
        raise TypeError("advanced must be a bool.")
    provider = dealer_provider if dealer_provider is not None else DealerProvider()
    solver = dds_solver if dds_solver is not None else TablesPBN4Solver()
    system = (
        partner_system
        if isinstance(partner_system, CompositeBiddingSystem)
        else load_system(partner_system)
    )
    unconstrained_entries = _competitive_raise_unconstrained_entries(
        auction, system, unconstrained_entries,
    )
    try:
        boards, trick_tables = _sample_auction_boards(
            perspective=perspective,
            hand=hand,
            auction=auction,
            partner_system=partner_system,
            opponent_system=opponent_system,
            dealer=dealer,
            vulnerability=vulnerability,
            n=n,
            seed=seed,
            generate=generate,
            provider=provider,
            solver=solver,
            unconstrained_entries=unconstrained_entries,
        )
    except NoDealsGeneratedError:
        _warn_no_compatible_deals()
        return ModelAssistantResult(
            (),
            (),
            False,
            PassCall.PASS,
            (CallRating(PassCall.PASS, 0.0, "No compatible deals; passing."),),
            PassCall.PASS,
        )

    legal_calls, standing_contract = _auction_state(
        auction,
        dealer,
        perspective,
    )
    decision_compares_pass_and_double = False

    def evaluate_candidates(candidates: Sequence[Call]) -> Call:
        return evaluate_candidates_with_opposite_hcp(candidates, None)

    def evaluate_candidates_with_opposite_hcp(
        candidates: Sequence[Call],
        opposite_hcp_range: tuple[int, int] | None,
        bid_declarer: Seat | None = None,
        *,
        allow_hypothetical_contracts: bool = False,
    ) -> Call:
        nonlocal decision_compares_pass_and_double
        decision_compares_pass_and_double |= (
            PassCall.PASS in candidates and DoubleCall.DOUBLE in candidates
        )
        try:
            ratings = rate_candidate_calls(
                perspective=perspective,
                hand=hand,
                auction=auction,
                partner_system=partner_system,
                opponent_system=opponent_system,
                dealer=dealer,
                vulnerability=vulnerability,
                candidates=candidates,
                n=n,
                seed=seed,
                generate=generate,
                dealer_provider=provider,
                dds_solver=solver,
                unconstrained_entries=unconstrained_entries,
                opposite_hcp_range=opposite_hcp_range,
                bid_declarer=bid_declarer,
                allow_hypothetical_contracts=allow_hypothetical_contracts,
            )
        except NoDealsGeneratedError:
            _warn_no_compatible_deals()
            return PassCall.PASS
        return _highest_rated_call(candidates, ratings)

    def evaluate_candidates_for_partner(candidates: Sequence[Call]) -> Call:
        return evaluate_candidates_with_opposite_hcp(
            candidates, None, perspective.next.next
        )

    def evaluate_hypothetical_contracts(candidates: Sequence[Call]) -> Call:
        return evaluate_candidates_with_opposite_hcp(
            candidates, None, allow_hypothetical_contracts=True,
        )

    def evaluate_pass_blast_invite(
        candidates: Sequence[Call], fit_suit: Denomination | None,
        hcp_range: tuple[int, int] | None,
    ) -> tuple[Call, Call]:
        return rate_pass_blast_invite(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, candidates=candidates,
            fit_suit=fit_suit, partner_hcp_range=hcp_range, n=n, seed=seed,
            generate=generate, dealer_provider=provider, dds_solver=solver,
            unconstrained_entries=unconstrained_entries,
        )

    def evaluate_pass_blast_notrump(
        majors: Sequence[Denomination], hcp_range: tuple[int, int] | None,
    ) -> tuple[bool, bool]:
        return rate_pass_blast_notrump(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, majors=majors,
            partner_hcp_range=hcp_range, n=n, seed=seed, generate=generate,
            dealer_provider=provider, dds_solver=solver,
            unconstrained_entries=unconstrained_entries,
        )

    def evaluate_pass_blast_response(candidates: Sequence[Call]) -> Call:
        ratings = rate_candidate_calls(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, candidates=candidates,
            n=n, seed=seed, generate=generate, dealer_provider=provider,
            dds_solver=solver, unconstrained_entries=unconstrained_entries,
        )
        return _highest_rated_call(candidates, ratings)

    def evaluate_xynt_majors(
        partscores: Sequence[Call], games: Sequence[Call],
        hcp_range: tuple[int, int] | None,
    ) -> tuple[bool, bool]:
        return rate_xynt_majors(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, partscores=partscores,
            games=games, partner_hcp_range=hcp_range, n=n, seed=seed,
            generate=generate, dealer_provider=provider, dds_solver=solver,
            unconstrained_entries=unconstrained_entries,
        )

    def evaluate_preempt_response(
        partscores: Sequence[Call], games: Sequence[Call], preferred_games: Sequence[Call],
        hcp_range: tuple[int, int] | None,
    ) -> tuple[bool, bool, Call, Call]:
        return rate_preempt_response(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, partscores=partscores,
            games=games, preferred_games=preferred_games, partner_hcp_range=hcp_range,
            n=n, seed=seed, generate=generate, dealer_provider=provider,
            dds_solver=solver, unconstrained_entries=unconstrained_entries,
        )

    def evaluate_preempt_maximum() -> bool:
        return rate_preempt_maximum(
            perspective=perspective, hand=hand, auction=auction,
            partner_system=partner_system, opponent_system=opponent_system,
            dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
            generate=generate, dealer_provider=provider, dds_solver=solver,
            unconstrained_entries=unconstrained_entries,
        )

    system_decision = system.choose_call(
        DecisionContext(
            hand=hand.profile,
            auction=tuple(auction),
            legal_calls=legal_calls,
            seat=perspective,
            dealer=dealer,
            vulnerability=vulnerability,
            simulation_evaluator=evaluate_candidates,
            opposite_hcp_simulation_evaluator=(
                evaluate_candidates_with_opposite_hcp
            ),
            partner_declarer_simulation_evaluator=evaluate_candidates_for_partner,
            hypothetical_contract_evaluator=evaluate_hypothetical_contracts,
            pass_blast_invite_evaluator=evaluate_pass_blast_invite,
            pass_blast_notrump_evaluator=evaluate_pass_blast_notrump,
            pass_blast_response_evaluator=evaluate_pass_blast_response,
            xynt_major_evaluator=evaluate_xynt_majors,
            preempt_response_evaluator=evaluate_preempt_response,
            preempt_maximum_evaluator=evaluate_preempt_maximum,
            expected_fit_evaluator=lambda candidates: _best_sampled_fit(
                boards, perspective, auction, candidates,
            ),
        )
    )
    out_of_book = system_decision is OutOfBookDecision.OUT_OF_BOOK
    if out_of_book:
        system_call = None
    else:
        if system_decision not in legal_calls:
            raise RuntimeError(
                f"The in-book system returned illegal call {system_decision!s}."
            )
        system_call = system_decision

    ratings = _rate_calls(
        boards,
        trick_tables,
        legal_calls,
        standing_contract,
        perspective,
        auction,
        pass_actual_multiplier=(
            decision_compares_pass_and_double
            or (
                _competitive_two_level_major_response(auction)
                and any(rule.competitive_pass_blast for module in system.modules for rule in module.rules)
            )
        ),
    )
    if advanced and out_of_book:
        advanced_calls = _advanced_candidate_calls(legal_calls)
        if advanced_calls:
            try:
                advanced_board = _generate_advanced_outer_board(
                    provider,
                    perspective=perspective,
                    hand=hand,
                    auction=auction,
                    partner_system=partner_system,
                    opponent_system=opponent_system,
                    dealer=dealer,
                    vulnerability=vulnerability,
                    generate=generate,
                    seed=seed + n + len(advanced_calls) + 1,
                )
            except NoDealsGeneratedError:
                _warn_no_compatible_deals()
                return ModelAssistantResult(
                    boards,
                    trick_tables,
                    out_of_book,
                    system_call,
                    ratings,
                    PassCall.PASS,
                )
            ratings = _rate_calls_with_partner_simulations(
                ratings,
                advanced_board,
                advanced_calls,
                perspective,
                auction,
                partner_system,
                opponent_system,
                dealer,
                vulnerability,
                n,
                seed,
                generate,
                provider,
                solver,
            )
    recommended_call = (
        max(ratings, key=lambda rating: rating.expected_imps).call
        if out_of_book
        else system_call
    )
    if recommended_call is None:
        raise RuntimeError("The model assistant could not select a call.")
    return ModelAssistantResult(
        boards,
        trick_tables,
        out_of_book,
        system_call,
        ratings,
        recommended_call,
    )


def _preempt_reply_filter(
    *,
    perspective: Seat,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    n: int,
    seed: int,
    generate: int,
    provider: _BoardProvider,
    solver: _TrickTableSolver,
    unconstrained_entries: Sequence[int],
) -> Callable[[Sequence[PBNBoard], Sequence[TrickTable]], tuple[bool, ...]] | None:
    opening_index = next(
        (index for index, entry in enumerate(auction) if entry.call is not PassCall.PASS),
        None,
    )
    if opening_index is None:
        return None
    opening = auction[opening_index].call
    reply_index = opening_index + 4
    if (
        not isinstance(opening, Bid) or opening.level != 2
        or opening.denomination not in (
            Denomination.DIAMONDS, Denomination.HEARTS, Denomination.SPADES,
        )
        or reply_index >= len(auction) or reply_index in unconstrained_entries
        or auction[opening_index + 2].call != Bid(2, Denomination.NOTRUMP)
    ):
        return None
    reply = auction[reply_index]
    same_side = perspective in (reply.seat, reply.seat.next.next)
    policy = partner_system if same_side else opponent_system
    other_policy = opponent_system if same_side else partner_system
    system = load_system(policy) if isinstance(policy, (str, Path)) else policy
    prefix = tuple(auction[:reply_index])
    legal_calls, _ = _auction_state(prefix, dealer, reply.seat)
    context = _context_with_public_signals(
        DecisionContext(
            HandProfile(0, (4, 3, 3, 3)), prefix, legal_calls,
            reply.seat, dealer, vulnerability,
        ), system.modules, system.fallback,
    )
    if not any(
        signal.preempt_response_stage == "opener"
        and _public_signal_matches(context, reply.call, signal)
        for module in system.modules if _matches_module_opening(context, module)
        for signal in module.public_signals
    ):
        return None
    threshold: float | None = None

    def accepts(
        boards: Sequence[PBNBoard], tables: Sequence[TrickTable],
    ) -> tuple[bool, ...]:
        nonlocal threshold
        matches = []
        for board in boards:
            candidate = replace(context, hand=board.hands[reply.seat].profile)
            matches.append(tuple(
                reply.call == _two_level_preempt_opener_reply(candidate, opening, maximum)
                for maximum in (False, True)
            ))
        if not any(minimum != maximum for minimum, maximum in matches):
            return tuple(minimum for minimum, _ in matches)
        if threshold is None:
            # Calibrate from the opener's public auction before the reply, with no fixed hand.
            threshold = median(_preempt_notrump_scores(
                reply.seat, prefix, dealer, *_sample_auction_boards(
                    perspective=reply.seat, hand=None, auction=prefix,
                    partner_system=system, opponent_system=other_policy,
                    dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
                    generate=generate, provider=provider, solver=solver,
                    unconstrained_entries=(),
                ),
            ))
        scores = _preempt_notrump_scores(reply.seat, prefix, dealer, boards, tables)
        return tuple(
            maximum if score > threshold else minimum
            for (minimum, maximum), score in zip(matches, scores, strict=True)
        )

    return accepts


def _sample_auction_boards(
    *,
    perspective: Seat,
    hand: CardHand | None,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    n: int,
    seed: int,
    generate: int,
    provider: _BoardProvider,
    solver: _TrickTableSolver,
    unconstrained_entries: Sequence[int],
    opposite_hcp_range: tuple[int, int] | None = None,
    solve_tables: bool = True,
) -> tuple[
    tuple[PBNBoard, ...],
    tuple[TrickTable, ...],
]:
    accepts = _preempt_reply_filter(
        perspective=perspective, auction=auction,
        partner_system=partner_system, opponent_system=opponent_system,
        dealer=dealer, vulnerability=vulnerability, n=n, seed=seed,
        generate=generate, provider=provider, solver=solver,
        unconstrained_entries=unconstrained_entries,
    )
    candidate_seed = seed + int(accepts is not None)

    def run_dealer(attempts: int, sampling_seed: int = candidate_seed) -> tuple[PBNBoard, ...]:
        script = generate_dealer_script(
            perspective=perspective,
            hand=hand,
            auction=auction,
            partner_system=partner_system,
            opponent_system=opponent_system,
            dealer=dealer,
            vulnerability=vulnerability,
            produce=n,
            generate=attempts,
            unconstrained_entries=unconstrained_entries,
            opposite_hcp_range=opposite_hcp_range,
        )
        with tempfile.TemporaryDirectory(prefix="bridge-model-assistant-") as directory:
            script_path = Path(directory) / "model-assistant.dealer"
            script_path.write_text(script, encoding="utf-8")
            return tuple(provider.generate(script_path, seed=sampling_seed))

    try:
        boards = run_dealer(min(generate, QUICK_GENERATE_LIMIT))
    except NoDealsGeneratedError:
        if generate <= QUICK_GENERATE_LIMIT:
            raise
        boards = ()
    if len(boards) < n and generate > QUICK_GENERATE_LIMIT:
        # The quick search came up short: refuse to grind through the full attempt
        # limit when the auction's calls cannot all hold on one deal.
        verify_constraints_feasible(
            [
                condition
                for _, condition in build_dealer_constraints(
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
            ],
            predeal=(perspective.name.lower(), hand) if hand is not None else None,
            executable=getattr(provider, "executable", "dealer"),
        )
        boards = run_dealer(generate)

    if not boards:
        raise NoDealsGeneratedError(
            "Dealer produced no deals within the configured attempt limit."
        )
    if len(boards) != n:
        raise InsufficientDealsGeneratedError(
            f"Dealer produced {len(boards)} boards; requested exactly {n}. "
            "Increase the generate limit or relax the auction constraints."
        )
    _validate_generated_boards(
        boards,
        perspective=perspective,
        hand=hand,
        dealer=dealer,
        vulnerability=vulnerability,
    )
    if not solve_tables:
        if accepts is not None:
            raise ValueError("Sampling this auction requires double-dummy filtering.")
        return boards, ()

    def solve(batch: Sequence[PBNBoard]) -> tuple[TrickTable, ...]:
        tables = solver.solve_trick_tables(batch)
        if len(tables) != len(batch):
            raise RuntimeError(
                f"Double dummy solver returned {len(tables)} trick tables "
                f"for {len(batch)} boards."
            )
        return tables

    if accepts is not None:
        accepted: list[PBNBoard] = []
        accepted_tables: list[TrickTable] = []
        batch_limit = max(2, (generate + QUICK_GENERATE_LIMIT - 1) // QUICK_GENERATE_LIMIT)
        for batch in range(batch_limit):
            if batch:
                boards = run_dealer(generate, candidate_seed + batch)
                _validate_generated_boards(
                    boards, perspective=perspective, hand=hand,
                    dealer=dealer, vulnerability=vulnerability,
                )
            if not boards:
                continue
            tables = solve(boards)
            for board, table, matches in zip(boards, tables, accepts(boards, tables), strict=True):
                if matches:
                    accepted.append(board)
                    accepted_tables.append(table)
                    if len(accepted) == n:
                        break
            if len(accepted) == n:
                break
        if len(accepted) != n:
            raise InsufficientDealsGeneratedError(
                f"Only {len(accepted)} of {n} requested deals matched the weak-two "
                f"inquiry reply after {batch_limit} batches. Increase the generate limit."
            )
        return tuple(accepted), tuple(accepted_tables)
    return boards, solve(boards)


def _highest_rated_call(
    candidates: Sequence[Call],
    ratings: Sequence[CallRating],
) -> Call:
    by_call = {rating.call: rating.expected_imps for rating in ratings}
    if any(call not in by_call for call in candidates):
        raise RuntimeError("The simulation did not rate every candidate call.")
    return max(candidates, key=lambda call: by_call[call])


def _validate_generated_boards(
    boards: Sequence[PBNBoard],
    *,
    perspective: Seat,
    hand: CardHand | None,
    dealer: Seat,
    vulnerability: Vulnerability,
) -> None:
    for board in boards:
        if board.dealer is not dealer:
            raise RuntimeError(
                f"Dealer returned board {board.board_number} with unexpected "
                f"dealer {board.dealer.value}."
            )
        if board.vulnerability is not vulnerability:
            raise RuntimeError(
                f"Dealer returned board {board.board_number} with unexpected "
                f"vulnerability {board.vulnerability.value}."
            )
        if hand is not None and board.hands[perspective] != hand:
            raise RuntimeError(
                f"Dealer did not preserve the predealt hand for "
                f"{perspective.value} on board {board.board_number}."
            )


def _generate_advanced_outer_board(
    provider: _BoardProvider,
    *,
    perspective: Seat,
    hand: CardHand,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    generate: int,
    seed: int,
) -> PBNBoard:
    script = generate_dealer_script(
        perspective=perspective,
        hand=hand,
        auction=auction,
        partner_system=partner_system,
        opponent_system=opponent_system,
        dealer=dealer,
        vulnerability=vulnerability,
        produce=1,
        generate=generate,
    )
    with tempfile.TemporaryDirectory(
        prefix="bridge-model-assistant-advanced-"
    ) as directory:
        script_path = Path(directory) / "model-assistant.dealer"
        script_path.write_text(script, encoding="utf-8")
        boards = tuple(provider.generate(script_path, seed=seed))

    if not boards:
        raise NoDealsGeneratedError(
            "Dealer produced no advanced outer deal within the configured "
            "attempt limit."
        )
    if len(boards) != 1:
        raise RuntimeError(
            f"Dealer produced {len(boards)} advanced outer boards; requested one."
        )
    _validate_generated_boards(
        boards,
        perspective=perspective,
        hand=hand,
        dealer=dealer,
        vulnerability=vulnerability,
    )
    return boards[0]


def _auction_state(
    auction: Sequence[AuctionEntry],
    dealer: Seat,
    perspective: Seat,
) -> tuple[frozenset[Call], Contract | None]:
    current_seat = dealer
    current_bid: Bid | None = None
    current_bidder: Seat | None = None
    multiplier = 1
    consecutive_passes = 0

    for entry in auction:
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
        if isinstance(entry.call, Bid):
            current_bid = entry.call
            current_bidder = current_seat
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

    if current_seat is not perspective:
        raise ValueError(
            f"The auction is currently awaiting {current_seat.value}, not "
            f"{perspective.value}."
        )
    if (current_bid is None and consecutive_passes == 4) or (
        current_bid is not None and consecutive_passes == 3
    ):
        raise ValueError("The auction is complete; provide an unfinished auction.")

    legal_calls = _auction._legal_calls(
        current_bid,
        current_bidder,
        multiplier,
        current_seat,
    )
    standing_contract = (
        None
        if current_bid is None
        else _auction._make_contract(current_bid, list(auction), multiplier)
    )
    return legal_calls, standing_contract


def _rate_calls(
    boards: Sequence[PBNBoard],
    trick_tables: Sequence[TrickTable],
    legal_calls: frozenset[Call],
    standing_contract: Contract | None,
    perspective: Seat,
    auction: Sequence[AuctionEntry],
    bid_declarer: Seat | None = None,
    *,
    pass_actual_multiplier: bool = False,
) -> tuple[CallRating, ...]:
    call_scores: dict[Call, list[int]] = {
        call: [] for call in sorted(legal_calls, key=_call_order)
    }

    for board, trick_table in zip(boards, trick_tables, strict=True):
        par_score_ns = calculate_par_result(
            trick_table,
            board.dealer,
            board.vulnerability,
        ).score_ns
        for call, scores in call_scores.items():
            score_ns = _score_call_ns(
                call,
                trick_table,
                board.vulnerability,
                perspective,
                standing_contract,
                auction,
                bid_declarer,
                pass_actual_multiplier,
            )
            imps_ns = calculate_imps(score_ns - par_score_ns)
            scores.append(
                imps_ns
                if perspective in (Seat.NORTH, Seat.SOUTH)
                else -imps_ns
            )

    return tuple(
        CallRating(
            call=call,
            expected_imps=mean(scores),
            note=(
                "TODO: refine pass evaluation; it currently keeps the standing "
                "contract or scores zero when no contract exists."
                if call is PassCall.PASS
                else None
            ),
        )
        for call, scores in call_scores.items()
    )


def _rate_calls_with_partner_simulations(
    basic_ratings: tuple[CallRating, ...],
    board: PBNBoard,
    calls: Sequence[Call],
    perspective: Seat,
    auction: Sequence[AuctionEntry],
    partner_system: str | Path | CompositeBiddingSystem,
    opponent_system: str | Path | CompositeBiddingSystem,
    dealer: Seat,
    vulnerability: Vulnerability,
    n: int,
    seed: int,
    generate: int,
    provider: _BoardProvider,
    solver: _TrickTableSolver,
) -> tuple[CallRating, ...]:
    scores: dict[Call, float] = {}
    partner = perspective.next.next
    hypothetical_auction = len(auction)
    for call_index, call in enumerate(calls):
        partner_auction = (
            *auction,
            AuctionEntry(perspective, call),
            AuctionEntry(perspective.next, PassCall.PASS),
        )
        partner_result = run_model_assistant(
            perspective=partner,
            hand=board.hands[partner],
            auction=partner_auction,
            partner_system=partner_system,
            opponent_system=opponent_system,
            dealer=dealer,
            vulnerability=vulnerability,
            n=n,
            seed=seed + 1 + call_index,
            generate=generate,
            advanced=False,
            dealer_provider=provider,
            dds_solver=solver,
            unconstrained_entries=(
                hypothetical_auction,
                hypothetical_auction + 1,
            ),
        )
        partner_rating = next(
            (
                rating
                for rating in partner_result.ratings
                if rating.call == partner_result.recommended_call
            ),
            None,
        )
        if partner_rating is None:
            raise RuntimeError(
                "The partner model assistant did not rate its recommended call."
            )
        scores[call] = partner_rating.expected_imps

    basic_by_call = {rating.call: rating for rating in basic_ratings}
    return tuple(
        CallRating(call, scores[call], basic_by_call[call].note)
        if call in scores
        else basic_by_call[call]
        for call in sorted(basic_by_call, key=_call_order)
    )


def _advanced_candidate_calls(legal_calls: frozenset[Call]) -> tuple[Call, ...]:
    candidates: set[Call] = {
        call
        for call in (DoubleCall.DOUBLE, RedoubleCall.REDOUBLE)
        if call in legal_calls
    }

    for denomination in Denomination:
        cheapest_bid = min(
            (
                call
                for call in legal_calls
                if isinstance(call, Bid) and call.denomination is denomination
            ),
            key=lambda call: call.order,
            default=None,
        )
        if cheapest_bid is not None:
            candidates.add(cheapest_bid)

    candidates.update(
        call
        for call in (
            Bid(3, Denomination.NOTRUMP),
            Bid(4, Denomination.HEARTS),
            Bid(4, Denomination.SPADES),
            Bid(5, Denomination.CLUBS),
            Bid(5, Denomination.DIAMONDS),
        )
        if call in legal_calls
    )
    return tuple(sorted(candidates, key=_call_order))


def _score_call_ns(
    call: Call,
    trick_table: TrickTable,
    vulnerability: Vulnerability,
    perspective: Seat,
    standing_contract: Contract | None,
    auction: Sequence[AuctionEntry] = (),
    bid_declarer: Seat | None = None,
    pass_actual_multiplier: bool = False,
) -> int:
    if call is PassCall.PASS:
        if standing_contract is None:
            return 0
        contract = standing_contract
        trick_delta = _contract_trick_delta(contract, trick_table)
        if trick_delta < 0 and contract.multiplier == 1 and not pass_actual_multiplier:
            contract = replace(contract, multiplier=2)
    elif isinstance(call, Bid):
        declaring_side = perspective in (Seat.NORTH, Seat.SOUTH)
        declarer = bid_declarer or next(
            (
                entry.seat
                for entry in auction
                if (entry.seat in (Seat.NORTH, Seat.SOUTH)) is declaring_side
                and isinstance(entry.call, Bid)
                and entry.call.denomination is call.denomination
            ),
            perspective,
        )
        declarer_tricks = trick_table[call.denomination][declarer]
        trick_delta = declarer_tricks - (call.level + 6)
        contract = Contract(
            call.level,
            call.denomination,
            declarer,
            multiplier=2 if trick_delta < 0 else 1,
        )
    elif call is DoubleCall.DOUBLE:
        if standing_contract is None:
            raise ValueError("A double can only be evaluated with a standing contract.")
        contract = replace(standing_contract, multiplier=2)
        trick_delta = _contract_trick_delta(contract, trick_table)
    elif call is RedoubleCall.REDOUBLE:
        if standing_contract is None:
            raise ValueError(
                "A redouble can only be evaluated with a standing contract."
            )
        contract = replace(standing_contract, multiplier=4)
        trick_delta = _contract_trick_delta(contract, trick_table)
    else:
        raise ValueError(f"Unsupported legal call: {call!s}.")

    return calculate_score_ns(contract, vulnerability, trick_delta)


def _contract_trick_delta(contract: Contract, trick_table: TrickTable) -> int:
    declarer_tricks = trick_table[contract.denomination][contract.declarer]
    return declarer_tricks - (contract.level + 6)


def _call_order(call: Call) -> tuple[int, int, int]:
    if call is PassCall.PASS:
        return 0, 0, 0
    if call is DoubleCall.DOUBLE:
        return 1, 0, 0
    if call is RedoubleCall.REDOUBLE:
        return 2, 0, 0
    if isinstance(call, Bid):
        level, denomination = call.order
        return 3, level, denomination
    raise ValueError(f"Unsupported legal call: {call!s}.")


def _result_as_json(result: ModelAssistantResult, seed: int) -> str:
    board_results = []
    for board, trick_table in zip(
        result.boards,
        result.trick_tables,
        strict=True,
    ):
        board_results.append(
            {
                "board": board.board_number,
                "dealer": board.dealer.value,
                "vulnerability": board.vulnerability.value,
                "deal": board.tags["Deal"],
                "tricks": {
                    seat.value: {
                        denomination.value: trick_table[denomination][seat]
                        for denomination in Denomination
                    }
                    for seat in Seat
                },
            }
        )
    return json.dumps(
        {
            "sample_size": len(result.boards),
            "seed": seed,
            "system_status": "out_of_book" if result.out_of_book else "in_book",
            "system_call": (
                None if result.system_call is None else str(result.system_call)
            ),
            "recommended_call": str(result.recommended_call),
            "recommendation_source": (
                "model_assistant" if result.out_of_book else "bidding_system"
            ),
            "call_ratings": [
                {
                    "call": str(rating.call),
                    "expected_imps": rating.expected_imps,
                    "note": rating.note,
                }
                for rating in result.ratings
            ],
            "boards": board_results,
        },
        indent=2,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Monte Carlo model-assistant simulation and solve each "
            "generated deal with double-dummy analysis."
        )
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
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument(
        "--advanced",
        action="store_true",
        help=(
            "When out of book, evaluate non-pass calls using one basic "
            "partner-assistant simulation level."
        ),
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--generate",
        type=int,
        default=DEFAULT_GENERATE_LIMIT,
        help=(
            "Maximum Dealer attempts before giving up "
            f"(default: {DEFAULT_GENERATE_LIMIT})."
        ),
    )
    parser.add_argument("--dealer-executable", type=Path)
    parser.add_argument("--dds-executable", type=Path)
    args = parser.parse_args(argv)

    try:
        dealer = Seat(args.dealer)
        provider = (
            DealerProvider(args.dealer_executable)
            if args.dealer_executable is not None
            else DealerProvider()
        )
        solver = (
            TablesPBN4Solver(args.dds_executable)
            if args.dds_executable is not None
            else TablesPBN4Solver()
        )
        result = run_model_assistant(
            perspective=Seat(args.seat),
            hand=_parse_hand(args.hand),
            auction=_parse_auction(args.auction, dealer),
            partner_system=args.partner_system,
            opponent_system=args.opponent_system,
            dealer=dealer,
            vulnerability=Vulnerability(args.vulnerability),
            n=args.n,
            seed=args.seed,
            generate=args.generate,
            advanced=args.advanced,
            dealer_provider=provider,
            dds_solver=solver,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(_result_as_json(result, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
