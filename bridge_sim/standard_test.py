from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import tempfile
import time
import tomllib
from collections import deque
from collections.abc import Collection, Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from math import sqrt
from pathlib import Path
from statistics import NormalDist, fmean, stdev
from typing import Sequence

from weasyprint import HTML

from .auction import _legal_calls, _partnership, run_auction
from .auction_assistant import DEFAULT_GENERATE_LIMIT, _deduplicate_dealer_shapes
from .feasibility import (
    QUICK_GENERATE_LIMIT,
    InfeasibleConstraintsError,
    verify_constraints_feasible,
)
from .deals import (
    DEFAULT_DEALER_TIMEOUT_SECONDS,
    DealerProvider,
    NoDealsGeneratedError,
    PBNBoard,
    Vulnerability,
    parse_pbn,
)
from .dds import TablesPBN4Solver
from .model import (
    AuctionEntry,
    AuctionResult,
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
from .imps import calculate_imps
from .model_assistant import _auction_state
from .par import calculate_par_result
from .scoring import calculate_score_ns
from .systems import (
    CompositeBiddingSystem,
    DecisionContext,
    DefaultPassReason,
    OutOfBookDecision,
    _context_with_public_signals,
    _matches_module_opening,
    load_system,
)

_DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1] / "simulation" / "standard-test.toml"
)
_SEAT_COLUMNS = {
    Seat.NORTH: 0,
    Seat.EAST: 1,
    Seat.SOUTH: 2,
    Seat.WEST: 3,
}
_SUIT_ROWS = (
    ("S", "&spades;", "black"),
    ("H", "&hearts;", "#b00020"),
    ("D", "&diams;", "#b00020"),
    ("C", "&clubs;", "black"),
)
_SUIT_INDICES = {
    Denomination.SPADES: 0,
    Denomination.HEARTS: 1,
    Denomination.DIAMONDS: 2,
    Denomination.CLUBS: 3,
}
_GAME_LEVELS = {
    Denomination.NOTRUMP: 3,
    Denomination.HEARTS: 4,
    Denomination.SPADES: 4,
    Denomination.CLUBS: 5,
    Denomination.DIAMONDS: 5,
}
_RANK_ORDER = "AKQJT98765432"
_DEALER_CYCLE = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)
_CONDITIONAL_MAX_ATTEMPTS = 256
_OPENING_SAMPLE_DEALS = 4096
_OPENING_SAMPLE_SEED = 917351
_VULNERABILITY_CYCLE = (
    Vulnerability.NONE,
    Vulnerability.NORTH_SOUTH,
    Vulnerability.EAST_WEST,
    Vulnerability.ALL,
    Vulnerability.NORTH_SOUTH,
    Vulnerability.EAST_WEST,
    Vulnerability.ALL,
    Vulnerability.NONE,
    Vulnerability.EAST_WEST,
    Vulnerability.ALL,
    Vulnerability.NONE,
    Vulnerability.NORTH_SOUTH,
    Vulnerability.ALL,
    Vulnerability.NONE,
    Vulnerability.NORTH_SOUTH,
    Vulnerability.EAST_WEST,
)


@dataclass(frozen=True)
class StandardTestSettings:
    config_path: Path
    deal_count: int
    seed: int
    decision_simulation_n: int
    advanced_out_of_book: bool
    north_south_system: Path
    north_south_abbreviation: str
    east_west_system: Path
    east_west_abbreviation: str
    output_directory: Path
    condition_label: str | None = None
    pass_unresolved_forcing: bool = False
    auction_prefix: tuple[AuctionEntry, ...] = ()
    auction_prefix_alternatives: tuple[tuple[AuctionEntry, ...], ...] = ()
    east_west_uncontested_only: bool = False
    scoring_mode: str = "teams"
    bidding_workers: int = 12

    @property
    def auction_prefix_options(
        self,
    ) -> tuple[tuple[AuctionEntry, ...], ...]:
        if self.auction_prefix_alternatives:
            return self.auction_prefix_alternatives
        if self.auction_prefix:
            return (self.auction_prefix,)
        return ()


@dataclass(frozen=True)
class BoardAuction:
    board: PBNBoard
    auction: AuctionResult
    unresolved_forcing_passes: tuple[int, ...] = ()
    second_auction: AuctionResult | None = None
    second_unresolved_forcing_passes: tuple[int, ...] = ()
    default_passes: tuple[tuple[int, DefaultPassReason], ...] | None = None
    second_default_passes: tuple[tuple[int, DefaultPassReason], ...] | None = None


_TrickTable = Mapping[Denomination, Mapping[Seat, int]]
_TrickTablesByBoard = Mapping[int, _TrickTable]


@dataclass(frozen=True)
class _ReportStatistic:
    label: str
    occurrences: int
    reference_label: str
    reference_count: int

    @property
    def percentage(self) -> float:
        if self.reference_count == 0:
            return 0.0
        return self.occurrences * 100 / self.reference_count


@dataclass(frozen=True)
class _ReportScoreSummary:
    average_per_deal: float
    confidence_low: float | None
    confidence_high: float | None
    deal_count: int


@dataclass(frozen=True)
class _HandTypeStatistic:
    strength: str
    shape: str
    frequency: int
    total_imps: int

    @property
    def average_imps(self) -> float:
        return self.total_imps / self.frequency


@dataclass(frozen=True)
class _OpeningStatistics:
    opening_percentage: float
    mean_call_index: float
    fifty_percent_hcp: float | str


@dataclass(frozen=True)
class _ContractOutcome:
    game_bid: bool
    made_double_dummy: bool
    declaring_hcp: int
    missed_major_fit: bool
    short_trump_fit: bool
    double_dummy_game_available: bool


def load_settings(path: str | Path = _DEFAULT_CONFIG) -> StandardTestSettings:
    config_path = Path(path).resolve()
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    if set(config) not in (
        {"schema_version", "simulation", "systems"},
        {"schema_version", "simulation", "systems", "condition"},
    ):
        raise ValueError("Standard-test settings have missing or unknown sections.")
    if config["schema_version"] != 1:
        raise ValueError("Standard-test settings must use schema_version 1.")

    simulation = config["simulation"]
    systems = config["systems"]
    condition = config.get("condition")
    if not isinstance(simulation, dict) or set(simulation) - {
        "pass_unresolved_forcing", "scoring_mode", "bidding_workers"
    } != {
        "deal_count",
        "seed",
        "decision_simulation_n",
        "advanced_out_of_book",
        "output_directory",
    }:
        raise ValueError("The simulation settings have missing or unknown keys.")
    if not isinstance(systems, dict) or set(systems) != {
        "north_south",
        "north_south_abbreviation",
        "east_west",
        "east_west_abbreviation",
    }:
        raise ValueError(
            "The systems section must define both system paths and abbreviations."
        )
    condition_label: str | None = None
    auction_prefix: tuple[AuctionEntry, ...] = ()
    auction_prefix_alternatives: tuple[tuple[AuctionEntry, ...], ...] = ()
    if condition is not None:
        if not isinstance(condition, dict):
            raise ValueError(
                "The condition section must define a label and auction prefix."
            )
        if set(condition) not in (
            {"label", "auction"},
            {"label", "auction_any"},
        ):
            raise ValueError(
                "The condition section must define label and exactly one of "
                "auction or auction_any."
            )
        condition_label = _system_abbreviation(
            condition["label"],
            "condition.label",
        )
        if "auction" in condition:
            raw_auction = condition["auction"]
            if (
                not isinstance(raw_auction, list)
                or not raw_auction
                or any(not isinstance(entry, str) for entry in raw_auction)
            ):
                raise ValueError(
                    "condition.auction must be a non-empty array of calls."
                )
            auction_prefix = _parse_auction_prefix(raw_auction)
        else:
            raw_auctions = condition["auction_any"]
            if (
                not isinstance(raw_auctions, list)
                or not raw_auctions
                or any(
                    not isinstance(auction, list)
                    or not auction
                    or any(not isinstance(entry, str) for entry in auction)
                    for auction in raw_auctions
                )
            ):
                raise ValueError(
                    "condition.auction_any must be a non-empty array of "
                    "non-empty call arrays."
                )
            auction_prefix_alternatives = tuple(
                _parse_auction_prefix(auction)
                for auction in raw_auctions
            )
            if len(set(auction_prefix_alternatives)) != len(
                auction_prefix_alternatives
            ):
                raise ValueError(
                    "condition.auction_any must not repeat a prefix."
                )

    deal_count = _integer_setting(simulation, "deal_count", minimum=1)
    decision_simulation_n = _integer_setting(
        simulation,
        "decision_simulation_n",
        minimum=1,
    )
    bidding_workers = _integer_setting(
        {"bidding_workers": simulation.get("bidding_workers", 12)},
        "bidding_workers",
        minimum=1,
    )
    if simulation["seed"] == "unix":
        seed = int(time.time())
    else:
        seed = _integer_setting(simulation, "seed", minimum=0)
    simulate_unresolved = simulation.get("pass_unresolved_forcing", False)
    if not isinstance(simulate_unresolved, bool):
        raise ValueError("pass_unresolved_forcing must be a boolean.")
    scoring_mode = simulation.get("scoring_mode", "teams")
    if scoring_mode not in ("teams", "par"):
        raise ValueError("scoring_mode must be 'teams' or 'par'.")
    advanced = simulation["advanced_out_of_book"]
    if not isinstance(advanced, bool):
        raise ValueError("advanced_out_of_book must be a boolean.")
    if advanced:
        raise ValueError(
            "The standard test runs its bidding systems directly; "
            "advanced out-of-book logic must be disabled."
        )

    def relative_path(value: object, key: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path.")
        resolved = Path(value)
        return (config_path.parent / resolved).resolve()

    return StandardTestSettings(
        config_path=config_path,
        deal_count=deal_count,
        seed=seed,
        decision_simulation_n=decision_simulation_n,
        advanced_out_of_book=advanced,
        north_south_system=relative_path(systems["north_south"], "north_south"),
        north_south_abbreviation=_system_abbreviation(
            systems["north_south_abbreviation"],
            "north_south_abbreviation",
        ),
        east_west_system=relative_path(systems["east_west"], "east_west"),
        east_west_abbreviation=_system_abbreviation(
            systems["east_west_abbreviation"],
            "east_west_abbreviation",
        ),
        output_directory=relative_path(
            simulation["output_directory"],
            "output_directory",
        ),
        condition_label=condition_label,
        auction_prefix=auction_prefix,
        auction_prefix_alternatives=auction_prefix_alternatives,
        pass_unresolved_forcing=simulate_unresolved,
        scoring_mode=scoring_mode,
        bidding_workers=bidding_workers,
    )


def run_standard_test(
    config_path: str | Path = _DEFAULT_CONFIG,
    *,
    output: str | Path | None = None,
    dealer_timeout: float | None = DEFAULT_DEALER_TIMEOUT_SECONDS,
    resume: bool = False,
) -> Path:
    return _run_standard_test(
        load_settings(config_path),
        output=output,
        dealer_timeout=dealer_timeout,
        resume=resume,
    )


def _run_standard_test(
    settings: StandardTestSettings,
    *,
    output: str | Path | None = None,
    predealt_boards: Sequence[PBNBoard] | None = None,
    dealer_timeout: float | None = DEFAULT_DEALER_TIMEOUT_SECONDS,
    resume: bool = False,
    include_opening_statistics: bool = True,
) -> Path:
    if resume and output is None:
        raise ValueError("Resuming requires the original report output path.")
    generated_at = datetime.now().astimezone()
    north_south = load_system(settings.north_south_system)
    east_west = load_system(settings.east_west_system)
    if settings.pass_unresolved_forcing:
        north_south = replace(north_south, pass_unresolved_forcing=True)
        east_west = replace(east_west, pass_unresolved_forcing=True)
    if settings.east_west_uncontested_only:
        east_west = replace(
            east_west,
            name=f"{east_west.name} (uncontested only)",
            uncontested_only=True,
        )
    output_path = (
        Path(output).resolve()
        if output is not None
        else settings.output_directory
        / _output_filename(settings, generated_at)
    )
    checkpoint = _AuctionCheckpoint(output_path.with_suffix(".checkpoint"), settings)
    if resume:
        boards, completed = checkpoint.load()
        if predealt_boards is not None and (
            boards is None
            or checkpoint.deal_text(predealt_boards) != checkpoint.deal_text(boards)
        ):
            raise ValueError("Replay deals do not match the checkpoint.")
        _report_progress(f"Resuming with {len(completed)}/{settings.deal_count} boards saved.")
    else:
        if checkpoint.path.exists():
            raise FileExistsError(f"Checkpoint already exists: {checkpoint.path}; use --resume or a new output path.")
        completed = ()
        if predealt_boards is None:
            predealt_boards = _load_cached_deals(settings)
        if predealt_boards is not None:
            boards = _validate_predealt_boards(predealt_boards, settings.deal_count)
        elif settings.auction_prefix_options:
            boards = None
        else:
            boards = _generate_unrestricted_boards(settings, dealer_timeout)
        checkpoint.create(boards)
    _report_progress(f"Auction checkpoint: {checkpoint.path}")

    dealer_seeds = None
    if boards is None:
        results, dealer_seeds = _run_conditional_auctions(
            settings,
            north_south,
            east_west,
            dealer_timeout=dealer_timeout,
            checkpoint=checkpoint,
            completed=completed,
        )
    else:
        results = _run_board_auctions(
            boards, settings, north_south, east_west,
            checkpoint=checkpoint, completed=completed,
        )
        if settings.auction_prefix_options:
            dealer_seeds = tuple(
                board.seed if board.seed is not None else settings.seed
                for board in boards
            )
    if settings.auction_prefix_options:
        _validate_auction_prefix(results, settings.auction_prefix_options)

    trick_tables = _calculate_report_trick_tables(results)
    statistics = _calculate_report_statistics(results, trick_tables=trick_tables)
    score_summary = _calculate_report_score_summary(results, trick_tables, settings.scoring_mode)
    opening_statistics = (
        _report_opening_statistics(
            north_south, east_west, results, settings.seed, dealer_timeout
        )
        if include_opening_statistics else None
    )
    document = _report_html(
        settings, north_south, east_west, results, generated_at,
        statistics=statistics,
        trick_tables=trick_tables,
        dealer_seeds=dealer_seeds,
        score_summary=score_summary,
        opening_statistics=opening_statistics,
    )
    _write_report_deals(results, output_path, settings)
    _write_default_passes(results, output_path, north_south, east_west)
    if settings.pass_unresolved_forcing:
        _write_forcing_passes(results, output_path)
    _render_pdf(document, output_path)
    return output_path


def _generate_unrestricted_boards(
    settings: StandardTestSettings, dealer_timeout: float | None,
) -> tuple[PBNBoard, ...]:
    _report_progress(
        f"Generating unrestricted deals: {settings.deal_count} requested."
    )
    with tempfile.TemporaryDirectory(prefix="bridge-standard-test-") as directory:
        dealer_script = Path(directory) / "unrestricted.dealer"
        dealer_script.write_text(_dealer_script(settings), encoding="utf-8")
        generated_boards = tuple(
            DealerProvider(timeout=dealer_timeout).generate(dealer_script, seed=settings.seed)
        )
    if len(generated_boards) != settings.deal_count:
        raise RuntimeError(
            f"Dealer produced {len(generated_boards)} boards; expected {settings.deal_count}."
        )
    if any(board.seed != settings.seed for board in generated_boards):
        raise RuntimeError("Dealer output did not retain the requested seed.")
    boards = tuple(_apply_standard_rotation(board) for board in generated_boards)
    _report_progress(f"Generated {len(boards)} deals; starting auctions.")
    return boards


def _run_board_auctions(
    boards: Sequence[PBNBoard],
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    *,
    checkpoint: _AuctionCheckpoint | None = None,
    completed: Sequence[BoardAuction] = (),
) -> tuple[BoardAuction, ...]:
    results = list(completed)
    total = len(boards)
    _report_progress(f"Starting auction processing (board count: {total}).")
    remaining = boards[len(results):]

    def save_result(index: int, result: BoardAuction) -> None:
        if checkpoint is not None:
            if settings.auction_prefix_options:
                _validate_auction_prefix((result,), settings.auction_prefix_options)
            checkpoint.save(index, result)
        results.append(result)
        _report_auction_progress(index, total, result)

    if settings.bidding_workers == 1 or len(remaining) < 2:
        for index, board in enumerate(remaining, start=len(results) + 1):
            save_result(index, _bid_report_board(board, settings, north_south, east_west))
    else:
        _report_progress(f"Using {min(settings.bidding_workers, len(remaining))} bidding workers.")
        with closing(_parallel_board_auctions(
            remaining, settings, north_south, east_west,
        )) as pending_results:
            for index, result in enumerate(pending_results, start=len(results) + 1):
                save_result(index, result)
    return tuple(results)


def _bid_report_board(
    board: PBNBoard,
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> BoardAuction:
    forcing_passes: list[int] = []
    default_passes: list[tuple[int, DefaultPassReason]] = []
    auction = run_auction(
        board,
        north_south,
        east_west,
        dealer=board.dealer,
        vulnerability=board.vulnerability,
        simulation_n=settings.decision_simulation_n,
        simulation_seed=settings.seed,
        on_unresolved_forcing_pass=forcing_passes.append,
        on_default_pass=lambda index, reason: default_passes.append((index, reason)),
    )
    return _complete_board_auction(
        board, auction, tuple(forcing_passes), tuple(default_passes),
        settings, north_south, east_west,
    )


@dataclass
class _ReportWorkerState:
    settings: StandardTestSettings
    north_south: CompositeBiddingSystem
    east_west: CompositeBiddingSystem
    dealer_timeout: float | None
    condition_cache: dict[tuple[Seat, Vulnerability, int], tuple[str, ...]]


_report_worker_state: _ReportWorkerState | None = None


def _initialize_report_worker(
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    dealer_timeout: float | None,
) -> None:
    global _report_worker_state
    _report_worker_state = _ReportWorkerState(
        settings, north_south, east_west, dealer_timeout, {},
    )


def _report_worker() -> _ReportWorkerState:
    if _report_worker_state is None:
        raise RuntimeError("Report worker was not initialized.")
    return _report_worker_state


def _worker_bid_report_board(board: PBNBoard) -> BoardAuction:
    worker = _report_worker()
    return _bid_report_board(board, worker.settings, worker.north_south, worker.east_west)


def _parallel_board_auctions(
    boards: Sequence[PBNBoard],
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> Iterator[BoardAuction]:
    worker_count = min(settings.bidding_workers, len(boards))
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_report_worker,
        initargs=(settings, north_south, east_west, None),
    ) as executor:
        pending: deque[Future[BoardAuction]] = deque()
        board_iter = iter(boards)
        for _ in range(worker_count):
            pending.append(executor.submit(_worker_bid_report_board, next(board_iter)))
        try:
            while pending:
                yield pending.popleft().result()
                board = next(board_iter, None)
                if board is not None:
                    pending.append(executor.submit(_worker_bid_report_board, board))
        finally:
            for future in pending:
                future.cancel()


def _report_auction_progress(index: int, total: int, result: BoardAuction) -> None:
    if result.unresolved_forcing_passes:
        _report_progress(
            f"Board {result.board.board_number}: {len(result.unresolved_forcing_passes)} "
            "unresolved one-round forcing pass(es)."
        )
    if result.second_unresolved_forcing_passes:
        _report_progress(
            f"Board {result.board.board_number} (second table): "
            f"{len(result.second_unresolved_forcing_passes)} "
            "unresolved one-round forcing pass(es)."
        )
    _report_progress(f"Auction progress: {index}/{total} deals complete.")


def _complete_board_auction(
    board: PBNBoard,
    auction: AuctionResult,
    forcing_passes: tuple[int, ...],
    default_passes: tuple[tuple[int, DefaultPassReason], ...],
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> BoardAuction:
    if settings.scoring_mode == "par":
        return BoardAuction(board, auction, forcing_passes, default_passes=default_passes)
    second_forcing_passes: list[int] = []
    second_default_passes: list[tuple[int, DefaultPassReason]] = []
    second = run_auction(
        board, east_west, north_south,
        dealer=board.dealer,
        vulnerability=board.vulnerability,
        simulation_n=settings.decision_simulation_n,
        simulation_seed=settings.seed,
        on_unresolved_forcing_pass=second_forcing_passes.append,
        on_default_pass=lambda index, reason: second_default_passes.append((index, reason)),
    )
    return BoardAuction(
        board, auction, forcing_passes, second, tuple(second_forcing_passes),
        default_passes, tuple(second_default_passes),
    )


def _write_default_passes(
    results: Sequence[BoardAuction],
    output_path: Path,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> Path:
    passes: list[dict[str, object]] = []
    unavailable: list[dict[str, int]] = []
    for result in results:
        auctions = (
            (1, result.auction, result.default_passes, north_south, east_west),
            (2, result.second_auction, result.second_default_passes, east_west, north_south),
        )
        for table, auction, defaults, ns_system, ew_system in auctions:
            if auction is None:
                continue
            if defaults is None:
                unavailable.append({"board": result.board.board_number, "table": table})
                continue
            for index, reason in defaults:
                entry = auction.entries[index]
                is_north_south = entry.seat in (Seat.NORTH, Seat.SOUTH)
                system = ns_system if is_north_south else ew_system
                hand = result.board.hands[entry.seat]
                passes.append({
                    "board": result.board.board_number,
                    "table": table,
                    "seat": entry.seat.value,
                    "system_number": 1 if (table == 1) == is_north_south else 2,
                    "system_id": system.system_id,
                    "system_name": system.name,
                    "dealer": result.board.dealer.value,
                    "vulnerability": result.board.vulnerability.value,
                    "hand": dict(zip(("S", "H", "D", "C"), hand.suits)),
                    "hcp": hand.hcp,
                    "shape": hand.shape,
                    "auction_before_pass": [
                        f"{previous.seat.value}:{previous.call}"
                        for previous in auction.entries[:index]
                    ],
                    "reason": reason.value,
                })
    path = output_path.with_suffix(".default-passes.json")
    _write_text_atomically(
        path,
        json.dumps({
            "complete": not unavailable,
            "unavailable_auctions": unavailable,
            "passes": passes,
        }, indent=2) + "\n",
    )
    if unavailable:
        _report_progress(
            f"Default-pass records are unavailable for {len(unavailable)} "
            "checkpoint auction(s); the saved analysis is incomplete."
        )
    return path


def _write_forcing_passes(
    results: Sequence[BoardAuction], output_path: Path
) -> Path:
    lines = ["Passes caused by unresolved one-round forcing continuations:"]
    for result in results:
        auctions = (
            (result.auction, result.unresolved_forcing_passes, ""),
            (result.second_auction, result.second_unresolved_forcing_passes, " (second table)"),
        )
        for played, indices, suffix in auctions:
            if played is None:
                continue
            for index in indices:
                entries = played.entries[: index + 1]
                auction = " ".join(f"{entry.seat.value}:{entry.call}" for entry in entries)
                lines.append(f"Board {result.board.board_number}{suffix}: {auction}")
    if len(lines) == 1:
        lines.append("None.")
    path = output_path.with_suffix(".forcing-passes.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _validate_predealt_boards(
    boards: Sequence[PBNBoard],
    expected_count: int,
) -> tuple[PBNBoard, ...]:
    validated = tuple(boards)
    if len(validated) != expected_count:
        raise ValueError(
            f"Replay deal file contains {len(validated)} boards; "
            f"expected {expected_count}."
        )
    board_numbers = tuple(board.board_number for board in validated)
    if len(set(board_numbers)) != len(board_numbers):
        raise ValueError("Replay deal file contains duplicate board numbers.")
    return validated


def _validate_auction_prefix(
    results: Sequence[BoardAuction],
    auction_prefixes: Sequence[Sequence[AuctionEntry]],
) -> None:
    for result in results:
        expected_prefixes = tuple(
            _conditional_prefix_for_dealer(prefix, result.board.dealer)
            for prefix in auction_prefixes
        )
        if not any(
            result.auction.entries[: len(expected)] == expected
            for expected in expected_prefixes
        ):
            raise ValueError(
                f"Replay board {result.board.board_number} does not produce "
                "any requested auction prefix with the configured systems."
            )


def _load_report_deals(path: str | Path) -> tuple[PBNBoard, ...]:
    with Path(path).open(encoding="utf-8") as pbn_file:
        boards = tuple(parse_pbn(pbn_file))
    if not boards:
        raise ValueError(f"Replay deal file contains no PBN boards: {path}")
    board_numbers = tuple(board.board_number for board in boards)
    if len(set(board_numbers)) != len(board_numbers):
        raise ValueError("Replay deal file contains duplicate board numbers.")
    return boards


def _auction_prefix_tag(settings: StandardTestSettings) -> str:
    return " OR ".join(
        _format_auction_prefix(prefix)
        for prefix in settings.auction_prefix_options
    )


def _format_auction_prefix(prefix: Sequence[AuctionEntry]) -> str:
    return " ".join(f"{entry.seat.value}:{entry.call}" for entry in prefix)


def summarize_auction_prefixes(
    prefixes: Sequence[Sequence[AuctionEntry]],
) -> str:
    """Losslessly condense prefixes that differ only by seat or final call.

    Prefixes are grouped by their call sequence; sequences that agree on
    everything but the last call merge into "1H-(1NT|1S)", and a group that
    occurs from all four seats is labelled "any seat".
    """
    if len(prefixes) == 1:
        return _format_auction_prefix(prefixes[0])
    seats_by_calls: dict[tuple[str, ...], set[Seat]] = {}
    for prefix in prefixes:
        if any(
            index and entry.seat != prefix[index - 1].seat.next
            for index, entry in enumerate(prefix)
        ):
            return " OR ".join(_format_auction_prefix(p) for p in prefixes)
        seats_by_calls.setdefault(
            tuple(str(entry.call) for entry in prefix), set()
        ).add(prefix[0].seat)

    by_stem: dict[tuple[tuple[str, ...], frozenset[Seat]], list[str]] = {}
    for calls, seats in seats_by_calls.items():
        by_stem.setdefault((calls[:-1], frozenset(seats)), []).append(
            calls[-1]
        )
    parts = []
    for (stem, seats), last_calls in by_stem.items():
        text = "-".join(stem)
        if len(last_calls) == 1:
            text = "-".join((*stem, last_calls[0]))
        else:
            options = "|".join(last_calls)
            text = f"{text}-({options})" if stem else f"({options})"
        where = (
            "any seat"
            if len(seats) == len(Seat)
            else "from " + "/".join(
                seat.value for seat in sorted(seats, key=list(Seat).index)
            )
        )
        parts.append(f"{text} ({where})")
    return "; ".join(parts)


def _deal_cache_path(settings: StandardTestSettings) -> Path:
    cache_key = "\n".join(
        (
            "1",
            str(settings.seed),
            str(settings.deal_count),
            _auction_prefix_tag(settings),
        )
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    return (
        settings.output_directory
        / ".deal-cache"
        / f"seed-{settings.seed}-count-{settings.deal_count}-{digest}.pbn"
    )


def _load_cached_deals(
    settings: StandardTestSettings,
) -> tuple[PBNBoard, ...] | None:
    cache_path = _deal_cache_path(settings)
    if not cache_path.is_file():
        return None
    boards = _validate_predealt_boards(
        _load_report_deals(cache_path),
        settings.deal_count,
    )
    expected_tags = {
        "BridgeSimRunSeed": str(settings.seed),
        "BridgeSimDealCount": str(settings.deal_count),
        "BridgeSimAuctionPrefix": _auction_prefix_tag(settings),
    }
    if any(
        any(board.tags.get(name) != value for name, value in expected_tags.items())
        for board in boards
    ):
        raise ValueError(f"Deal cache metadata does not match: {cache_path}")
    return boards


def _write_report_deals(
    results: Sequence[BoardAuction],
    output: Path,
    settings: StandardTestSettings,
) -> Path:
    pbn_path = output.with_suffix(".pbn")
    pbn_text = "\n".join(_report_deal_record(result.board, settings) for result in results)
    _write_text_atomically(pbn_path, pbn_text)
    _write_text_atomically(_deal_cache_path(settings), pbn_text)
    return pbn_path


def _report_deal_record(board: PBNBoard, settings: StandardTestSettings) -> str:
    board_seed = board.seed if board.seed is not None else settings.seed
    deal = "N:" + " ".join(".".join(hand) for hand in _deal_fingerprint(board))
    return "\n".join((
        f'[Event "BridgeSim dealer seed {board_seed}"]',
        f'[BridgeSimRunSeed "{settings.seed}"]',
        f'[BridgeSimDealCount "{settings.deal_count}"]',
        f'[BridgeSimAuctionPrefix "{_auction_prefix_tag(settings)}"]',
        f'[Board "{board.board_number}"]',
        f'[Dealer "{board.dealer.value}"]',
        f'[Vulnerable "{board.vulnerability.value}"]',
        f'[Deal "{deal}"]',
        "",
    ))


def _deal_fingerprint(board: PBNBoard) -> tuple[tuple[str, ...], ...]:
    return tuple(board.hands[seat].suits for seat in Seat)


@dataclass(frozen=True)
class _AuctionCheckpoint:
    path: Path
    settings: StandardTestSettings

    def _manifest(self, *, fixed_deals: bool) -> dict[str, object]:
        settings = self.settings
        manifest: dict[str, object] = {
            "version": 1,
            "fixed_deals": fixed_deals,
            "seed": settings.seed,
            "deal_count": settings.deal_count,
            "decision_simulation_n": settings.decision_simulation_n,
            "north_south_system": str(settings.north_south_system),
            "east_west_system": str(settings.east_west_system),
            "east_west_uncontested_only": settings.east_west_uncontested_only,
            "pass_unresolved_forcing": settings.pass_unresolved_forcing,
            "auction_prefix": _auction_prefix_tag(settings),
        }
        if settings.scoring_mode == "teams":
            manifest["scoring_mode"] = "teams"
        return manifest

    def deal_text(self, boards: Sequence[PBNBoard]) -> str:
        return "\n".join(_report_deal_record(board, self.settings) for board in boards)

    def create(self, boards: Sequence[PBNBoard] | None) -> None:
        self.path.mkdir(parents=True)
        if boards is not None:
            _write_text_atomically(self.path / "deals.pbn", self.deal_text(boards))
        _write_text_atomically(
            self.path / "manifest.json",
            json.dumps(self._manifest(fixed_deals=boards is not None), indent=2) + "\n",
        )

    def save(self, position: int, result: BoardAuction) -> None:
        if self.settings.scoring_mode == "teams" and result.second_auction is None:
            raise ValueError("Teams checkpoints require both auctions.")
        record: dict[str, object] = {
            "deal": _report_deal_record(result.board, self.settings),
            "calls": [f"{entry.seat.value}:{entry.call}" for entry in result.auction.entries],
            "forcing_passes": result.unresolved_forcing_passes,
            "default_passes": result.default_passes,
        }
        if result.second_auction is not None:
            record["second_calls"] = [
                f"{entry.seat.value}:{entry.call}" for entry in result.second_auction.entries
            ]
            record["second_forcing_passes"] = result.second_unresolved_forcing_passes
            record["second_default_passes"] = result.second_default_passes
        _write_text_atomically(
            self.path / f"auction-{position:08d}.json",
            json.dumps(record) + "\n",
        )

    def load(self) -> tuple[tuple[PBNBoard, ...] | None, tuple[BoardAuction, ...]]:
        manifest_path = self.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixed_deals = manifest.get("fixed_deals") if isinstance(manifest, dict) else None
        if not isinstance(fixed_deals, bool) or manifest != self._manifest(fixed_deals=fixed_deals):
            raise ValueError(f"Report settings do not match checkpoint: {manifest_path}")
        boards = (
            _validate_predealt_boards(_load_report_deals(self.path / "deals.pbn"), self.settings.deal_count)
            if fixed_deals else None
        )
        results = []
        for position, path in enumerate(sorted(self.path.glob("auction-*.json")), start=1):
            if path.name != f"auction-{position:08d}.json" or position > self.settings.deal_count:
                raise ValueError(f"Unexpected checkpoint auction position: {path}")
            record = json.loads(path.read_text(encoding="utf-8"))
            board, = parse_pbn(record["deal"].splitlines())
            if boards is not None:
                if board != boards[position - 1]:
                    raise ValueError(f"Checkpoint auction deal does not match saved input: {path}")
            elif board.board_number != position or board.seed is None:
                raise ValueError(f"Invalid generated deal in checkpoint: {path}")
            def read_auction(
                calls_key: str, passes_key: str, defaults_key: str,
            ) -> tuple[
                AuctionResult, tuple[int, ...],
                tuple[tuple[int, DefaultPassReason], ...] | None,
            ]:
                entries = _parse_auction_prefix(record[calls_key])
                last = entries[-1]
                legal_calls, contract = _auction_state(entries[:-1], board.dealer, last.seat)
                pass_count = 4 if contract is None else 3
                if (
                    last.call not in legal_calls
                    or len(entries) < pass_count
                    or any(entry.call is not PassCall.PASS for entry in entries[-pass_count:])
                ):
                    raise ValueError(f"Checkpoint auction is not complete: {path}")
                forcing_passes = tuple(record[passes_key])
                if any(
                    type(index) is not int or not 0 <= index < len(entries)
                    or entries[index].call is not PassCall.PASS
                    for index in forcing_passes
                ):
                    raise ValueError(f"Invalid forcing-pass index in checkpoint: {path}")
                saved_defaults = record.get(defaults_key)
                defaults: list[tuple[int, DefaultPassReason]] = []
                if saved_defaults is not None:
                    if not isinstance(saved_defaults, list):
                        raise ValueError(f"Invalid default passes in checkpoint: {path}")
                    for item in saved_defaults:
                        if (
                            not isinstance(item, list) or len(item) != 2
                            or type(item[0]) is not int
                            or not 0 <= item[0] < len(entries)
                            or entries[item[0]].call is not PassCall.PASS
                            or not isinstance(item[1], str)
                            or item[1] not in {reason.value for reason in DefaultPassReason}
                        ):
                            raise ValueError(f"Invalid default pass in checkpoint: {path}")
                        defaults.append((item[0], DefaultPassReason(item[1])))
                return (
                    AuctionResult(entries, contract), forcing_passes,
                    tuple(defaults) if saved_defaults is not None else None,
                )

            auction, forcing_passes, defaults = read_auction(
                "calls", "forcing_passes", "default_passes",
            )
            second, second_passes, second_defaults = (
                read_auction("second_calls", "second_forcing_passes", "second_default_passes")
                if self.settings.scoring_mode == "teams" else (None, (), None)
            )
            results.append(BoardAuction(
                board, auction, forcing_passes, second, second_passes,
                defaults, second_defaults,
            ))
        if self.settings.auction_prefix_options:
            _validate_auction_prefix(results, self.settings.auction_prefix_options)
        return boards, tuple(results)


def _write_text_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bridge-pbn-", dir=path.parent) as temp:
        temp_path = Path(temp) / path.name
        temp_path.write_text(text, encoding="utf-8")
        temp_path.replace(path)


def _run_conditional_auctions(
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    *,
    dealer_timeout: float | None = DEFAULT_DEALER_TIMEOUT_SECONDS,
    checkpoint: _AuctionCheckpoint | None = None,
    completed: Sequence[BoardAuction] = (),
) -> tuple[tuple[BoardAuction, ...], tuple[int, ...]]:
    if not settings.auction_prefix_options:
        raise ValueError("A conditional test requires an auction prefix.")

    _report_progress(
        "Generating auction-conditioned deals: "
        f"{settings.deal_count} requested."
    )
    results = list(completed)
    seen_deals = {_deal_fingerprint(result.board) for result in results}
    remaining = range(len(results) + 1, settings.deal_count + 1)

    def save_result(board_number: int, result: BoardAuction) -> None:
        fingerprint = _deal_fingerprint(result.board)
        if fingerprint in seen_deals:
            raise RuntimeError(f"Conditional board {board_number} is a duplicate.")
        if checkpoint is not None:
            checkpoint.save(board_number, result)
        seen_deals.add(fingerprint)
        results.append(result)
        _report_auction_progress(board_number, settings.deal_count, result)

    if settings.bidding_workers == 1 or len(remaining) < 2:
        provider = DealerProvider(timeout=dealer_timeout)
        condition_cache: dict[tuple[Seat, Vulnerability, int], tuple[str, ...]] = {}
        for board_number in remaining:
            result = _generate_conditional_board(
                board_number, settings, north_south, east_west,
                provider, condition_cache, seen_deals,
            )
            save_result(board_number, result)
    else:
        worker_count = min(settings.bidding_workers, len(remaining))
        _report_progress(f"Using {worker_count} bidding workers.")
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_initialize_report_worker,
            initargs=(settings, north_south, east_west, dealer_timeout),
        ) as executor:
            pending: deque[tuple[int, Future[BoardAuction]]] = deque()
            board_numbers = iter(remaining)
            for _ in range(worker_count):
                number = next(board_numbers)
                pending.append((
                    number,
                    executor.submit(_worker_generate_conditional_board, number, frozenset(seen_deals)),
                ))
            try:
                while pending:
                    number, future = pending.popleft()
                    result = future.result()
                    if _deal_fingerprint(result.board) in seen_deals:
                        result = executor.submit(
                            _worker_generate_conditional_board, number, frozenset(seen_deals),
                        ).result()
                    save_result(number, result)
                    next_number = next(board_numbers, None)
                    if next_number is not None:
                        pending.append((
                            next_number,
                            executor.submit(
                                _worker_generate_conditional_board, next_number,
                                frozenset(seen_deals),
                            ),
                        ))
            finally:
                for _, future in pending:
                    future.cancel()

    dealer_seeds = tuple(
        result.board.seed if result.board.seed is not None else settings.seed
        for result in results
    )
    return tuple(results), dealer_seeds


def _worker_generate_conditional_board(
    board_number: int, seen_deals: frozenset[tuple[tuple[str, ...], ...]],
) -> BoardAuction:
    worker = _report_worker()
    return _generate_conditional_board(
        board_number, worker.settings, worker.north_south, worker.east_west,
        DealerProvider(timeout=worker.dealer_timeout), worker.condition_cache, seen_deals,
    )


def _generate_conditional_board(
    board_number: int,
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    provider: DealerProvider,
    condition_cache: dict[tuple[Seat, Vulnerability, int], tuple[str, ...]],
    seen_deals: Collection[tuple[tuple[str, ...], ...]],
) -> BoardAuction:
    dealer, vulnerability = _standard_rotation(board_number)
    expected_prefixes = tuple(
        _conditional_prefix_for_dealer(prefix, dealer)
        for prefix in settings.auction_prefix_options
    )
    alternative_count = len(expected_prefixes)
    infeasible: dict[int, str] = {}
    for attempt in range(_CONDITIONAL_MAX_ATTEMPTS):
        if len(infeasible) == alternative_count:
            raise RuntimeError(
                f"No configured auction prefix can be generated for board "
                f"{board_number} with dealer {dealer.value}:\n"
                + "\n".join(
                    f"  {_format_prefix(expected_prefixes[index])}: {reason}"
                    for index, reason in sorted(infeasible.items())
                )
            )
        # Rotate alternatives to avoid always selecting the first feasible one.
        for offset in range(alternative_count):
            alternative_index = (board_number - 1 + offset) % alternative_count
            expected_prefix = expected_prefixes[alternative_index]
            if alternative_index in infeasible:
                continue
            condition_key = (dealer, vulnerability, alternative_index)
            if condition_key not in condition_cache:
                condition_cache[condition_key] = _conditional_dealer_conditions(
                    expected_prefix, dealer, vulnerability, north_south, east_west,
                )
            generation_seed = (
                settings.seed
                + (board_number - 1) * _CONDITIONAL_MAX_ATTEMPTS * alternative_count
                + attempt * alternative_count + alternative_index
            )
            try:
                generated = _generate_conditional_deals(
                    provider, dealer, vulnerability, condition_cache[condition_key], generation_seed,
                )
            except InfeasibleConstraintsError as error:
                infeasible[alternative_index] = str(error)
                continue
            if not generated:
                raise RuntimeError(f"Dealer produced no deals for board {board_number}.")
            if len(generated) != 1:
                raise RuntimeError(f"Dealer produced {len(generated)} deals; expected one.")
            candidate = generated[0]
            if candidate.seed != generation_seed:
                raise RuntimeError("Dealer output did not retain the requested conditional-test seed.")
            tags = dict(candidate.tags)
            tags["Board"] = str(board_number)
            candidate = _apply_standard_rotation(
                replace(candidate, board_number=board_number, tags=tags)
            )
            if _deal_fingerprint(candidate) in seen_deals:
                continue
            if _matches_prefix_without_simulation(
                candidate, expected_prefix, north_south, east_west,
            ) is False:
                continue
            forcing_passes: list[int] = []
            default_passes: list[tuple[int, DefaultPassReason]] = []
            auction = run_auction(
                candidate, north_south, east_west,
                dealer=dealer, vulnerability=vulnerability,
                simulation_n=settings.decision_simulation_n, simulation_seed=settings.seed,
                on_unresolved_forcing_pass=forcing_passes.append,
                on_default_pass=lambda index, reason: default_passes.append((index, reason)),
            )
            if tuple(auction.entries[:len(expected_prefix)]) != expected_prefix:
                continue
            return _complete_board_auction(
                candidate, auction, tuple(forcing_passes), tuple(default_passes),
                settings, north_south, east_west,
            )
    raise RuntimeError(
        f"Could not generate board {board_number} matching the "
        f"configured auction prefix(es) after {_CONDITIONAL_MAX_ATTEMPTS} attempts."
    )


def _conditional_prefix_for_dealer(
    configured_prefix: Sequence[AuctionEntry],
    dealer: Seat,
) -> tuple[AuctionEntry, ...]:
    prefix: list[AuctionEntry] = []
    seat = dealer
    while seat is not configured_prefix[0].seat:
        prefix.append(AuctionEntry(seat, PassCall.PASS))
        seat = seat.next
    prefix.extend(configured_prefix)

    auction: list[AuctionEntry] = []
    for entry in prefix:
        legal_calls, _ = _auction_state(auction, dealer, entry.seat)
        if entry.call not in legal_calls:
            raise ValueError(
                f"Configured call {entry.call!s} is illegal for "
                f"{entry.seat.value} after the generated passes."
            )
        auction.append(entry)
    return tuple(prefix)


def _generate_conditional_deals(
    provider: DealerProvider,
    dealer: Seat,
    vulnerability: Vulnerability,
    conditions: Sequence[str],
    seed: int,
) -> tuple[PBNBoard, ...]:
    def run(attempts: int) -> tuple[PBNBoard, ...]:
        script = _conditional_dealer_script(
            dealer, vulnerability, conditions, generate=attempts,
        )
        with tempfile.TemporaryDirectory(
            prefix="bridge-conditional-test-"
        ) as directory:
            dealer_script = Path(directory) / "condition.dealer"
            dealer_script.write_text(script, encoding="utf-8")
            return tuple(provider.generate(dealer_script, seed=seed))

    try:
        generated = run(QUICK_GENERATE_LIMIT)
    except NoDealsGeneratedError:
        generated = ()
    if generated or not conditions:
        return generated
    # A fruitless quick search may mean the calls contradict each other; check
    # before spending the full attempt limit on an impossible request.
    verify_constraints_feasible(conditions, executable=provider.executable)
    return run(DEFAULT_GENERATE_LIMIT)


def _format_prefix(prefix: Sequence[AuctionEntry]) -> str:
    return " ".join(f"{entry.seat.value}:{entry.call!s}" for entry in prefix)


def _conditional_dealer_conditions(
    prefix: Sequence[AuctionEntry],
    dealer: Seat,
    vulnerability: Vulnerability,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> tuple[str, ...]:
    conditions: list[str] = []
    auction: list[AuctionEntry] = []
    hand = HandProfile(0, (4, 3, 3, 3))
    for entry in prefix:
        legal_calls, _ = _auction_state(auction, dealer, entry.seat)
        system = (
            north_south
            if entry.seat in (Seat.NORTH, Seat.SOUTH)
            else east_west
        )
        context = DecisionContext(
            hand=hand,
            auction=tuple(auction),
            legal_calls=legal_calls,
            seat=entry.seat,
            dealer=dealer,
            vulnerability=vulnerability,
        )
        try:
            decision = system.dealer_call_condition(context, entry.call)
        except ValueError:
            if not _has_simulation_candidate(system, context, entry.call):
                raise
            decision = None
        if decision is not None:
            mapped_expressions = tuple(
                rule.condition.dealer_expression(context.seat)
                for module in system.modules
                if _matches_module_opening(context, module)
                for rule in module.rules
                if (
                    rule.evaluate_calls
                    and entry.call in dict(rule.simulated_call_map).values()
                    and rule.condition.matches_public_context(context)
                )
            )
            if decision.expressions and mapped_expressions:
                if all(expression is not None for expression in mapped_expressions):
                    branches = (
                        " && ".join(decision.expressions),
                        *mapped_expressions,
                    )
                    conditions.append(
                        "(" + " || ".join(f"({branch})" for branch in branches) + ")"
                    )
            else:
                conditions.extend(decision.expressions)
        auction.append(entry)
    return tuple(conditions)


def _has_simulation_candidate(
    system: CompositeBiddingSystem,
    context: DecisionContext,
    call: Call,
) -> bool:
    return any(
        _matches_module_opening(context, module)
        and rule.evaluate_calls
        and (
            call in rule.preferred_calls
            or call in dict(rule.simulated_call_map).values()
        )
        and rule.condition.matches_public_context(context)
        for module in system.modules
        for rule in module.rules
    )


def _conditional_dealer_script(
    dealer: Seat,
    vulnerability: Vulnerability,
    conditions: Sequence[str],
    generate: int = DEFAULT_GENERATE_LIMIT,
) -> str:
    vulnerability_name = {
        Vulnerability.NONE: "none",
        Vulnerability.NORTH_SOUTH: "ns",
        Vulnerability.EAST_WEST: "ew",
        Vulnerability.ALL: "all",
    }[vulnerability]
    lines = [
        f"generate {generate}",
        "produce 1",
        f"dealer {dealer.name.lower()}",
        f"vulnerable {vulnerability_name}",
    ]
    if conditions:
        shape_definitions, conditions = _deduplicate_dealer_shapes(conditions)
        lines.extend(shape_definitions)
        condition_names = []
        for index, condition in enumerate(conditions, start=1):
            name = f"conditionalcondition{index}"
            lines.append(f"{name} = ({condition})")
            condition_names.append(name)
        lines.append("condition " + " && ".join(condition_names))
    lines.extend(("action printpbn", ""))
    return "\n".join(lines)


def _matches_prefix_without_simulation(
    board: PBNBoard,
    prefix: Sequence[AuctionEntry],
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
) -> bool | None:
    auction: list[AuctionEntry] = []
    for entry in prefix:
        legal_calls, _ = _auction_state(auction, board.dealer, entry.seat)
        system = (
            north_south
            if entry.seat in (Seat.NORTH, Seat.SOUTH)
            else east_west
        )
        try:
            call = system.choose_call(
                DecisionContext(
                    hand=board.hand_for(entry.seat),
                    auction=tuple(auction),
                    legal_calls=legal_calls,
                    seat=entry.seat,
                    dealer=board.dealer,
                    vulnerability=board.vulnerability,
                )
            )
        except RuntimeError as error:
            if any(
                message in str(error)
                for message in (
                    "requires a simulation evaluator.",
                    "requires a partner-declarer simulation evaluator.",
                    "requires an opposite-HCP-range simulation evaluator.",
                )
            ):
                return None
            raise
        if call is OutOfBookDecision.OUT_OF_BOOK:
            return False
        if call != entry.call:
            return False
        auction.append(AuctionEntry(entry.seat, call))
    return True


def _integer_setting(
    settings: dict[str, object],
    key: str,
    *,
    minimum: int,
) -> int:
    value = settings[key]
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
    ):
        raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
    return value


def _system_abbreviation(value: object, key: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,15}", value) is None
    ):
        raise ValueError(
            f"{key} must be 1-16 letters, numbers, underscores, or hyphens."
        )
    return value.upper()


def _parse_auction_entry(value: str, index: int) -> AuctionEntry:
    seat_token, separator, call_token = value.partition(":")
    if not separator or not seat_token.strip() or not call_token.strip():
        raise ValueError(
            f"condition.auction entry {index} must use SEAT:CALL format."
        )
    seat_names = {
        "N": Seat.NORTH,
        "NORTH": Seat.NORTH,
        "E": Seat.EAST,
        "EAST": Seat.EAST,
        "S": Seat.SOUTH,
        "SOUTH": Seat.SOUTH,
        "W": Seat.WEST,
        "WEST": Seat.WEST,
    }
    seat = seat_names.get(seat_token.strip().upper())
    if seat is None:
        raise ValueError(f"Invalid seat in condition.auction entry {index}.")

    normalized_call = call_token.strip().upper()
    if normalized_call in ("P", "PASS"):
        call = PassCall.PASS
    elif normalized_call in ("X", "DOUBLE"):
        call = DoubleCall.DOUBLE
    elif normalized_call in ("XX", "REDOUBLE"):
        call = RedoubleCall.REDOUBLE
    else:
        if len(normalized_call) < 2 or normalized_call[0] not in "1234567":
            raise ValueError(f"Invalid call in condition.auction entry {index}.")
        try:
            call = Bid(
                int(normalized_call[0]),
                Denomination(normalized_call[1:]),
            )
        except ValueError as error:
            raise ValueError(
                f"Invalid call in condition.auction entry {index}."
            ) from error
    return AuctionEntry(seat, call)


def _parse_auction_prefix(values: Sequence[str]) -> tuple[AuctionEntry, ...]:
    if not values:
        raise ValueError("The auction prefix must contain at least one call.")
    entries = tuple(
        _parse_auction_entry(value, index)
        for index, value in enumerate(values, start=1)
    )
    if any(
        current.seat is not previous.seat.next
        for previous, current in zip(entries, entries[1:])
    ):
        raise ValueError(
            "Each auction prefix seat must follow the previous seat clockwise."
        )
    return entries


def _default_system_abbreviation(path: Path) -> str:
    words = re.findall(r"[A-Za-z0-9]+", path.stem)
    abbreviation = "".join(word[0] for word in words)[:16] or "SYS"
    return _system_abbreviation(abbreviation, "system path")


def _auction_condition_label(prefix: Sequence[AuctionEntry]) -> str:
    auction = " ".join(
        f"{entry.seat.value}:{entry.call}" for entry in prefix
    )
    digest = hashlib.sha256(auction.encode("utf-8")).hexdigest()[:8]
    return f"AUC-{digest.upper()}"


def _output_filename(
    settings: StandardTestSettings,
    generated_at: datetime,
) -> str:
    timestamp = generated_at.strftime("%Y%m%d_%H%M%S")
    filename = (
        f"{timestamp}_NS-{settings.north_south_abbreviation}_"
        f"EW-{settings.east_west_abbreviation}.pdf"
    )
    if settings.condition_label is not None:
        filename = filename.removesuffix(".pdf")
        filename += f"_COND-{settings.condition_label}.pdf"
    return filename


def _calculate_report_statistics(
    results: Sequence[BoardAuction],
    *,
    trick_tables: _TrickTablesByBoard | None = None,
) -> tuple[_ReportStatistic, ...]:
    if trick_tables is None:
        trick_tables = _calculate_report_trick_tables(results)
    return _build_report_statistics(results, trick_tables)


def _calculate_report_trick_tables(
    results: Sequence[BoardAuction],
) -> dict[int, dict[Denomination, dict[Seat, int]]]:
    _report_progress(
        f"Calculating double-dummy tables for {len(results)} deals."
    )
    trick_tables = TablesPBN4Solver().solve_trick_tables(
        tuple(result.board for result in results)
    )
    _report_progress("Double-dummy table calculation complete.")
    return {
        result.board.board_number: trick_table
        for result, trick_table in zip(
            results,
            trick_tables,
            strict=True,
        )
    }


def _calculate_report_score_summary(
    results: Sequence[BoardAuction],
    trick_tables: _TrickTablesByBoard,
    scoring_mode: str = "par",
) -> _ReportScoreSummary | None:
    imps_differences: list[int] = []
    for result in results:
        trick_table = trick_tables[result.board.board_number]
        if scoring_mode == "teams":
            imps_differences.append(_team_board_imps(result, trick_table))
        elif scoring_mode == "par":
            par_score_ns = calculate_par_result(
                trick_table, result.board.dealer, result.board.vulnerability,
            ).score_ns
            imps_differences.append(calculate_imps(
                _auction_score_ns(result.auction, result.board.vulnerability, trick_table) - par_score_ns
            ))
        else:
            raise ValueError(f"Unknown scoring mode: {scoring_mode}")

    if not imps_differences:
        return None
    average = fmean(imps_differences)
    if len(imps_differences) < 2:
        return _ReportScoreSummary(average, None, None, len(imps_differences))

    standard_error = stdev(imps_differences) / sqrt(len(imps_differences))
    margin = NormalDist().inv_cdf(0.975) * standard_error
    return _ReportScoreSummary(
        average,
        average - margin,
        average + margin,
        len(imps_differences),
    )


def _auction_score_ns(
    auction: AuctionResult, vulnerability: Vulnerability, trick_table: _TrickTable,
) -> int:
    contract = auction.contract
    if contract is None:
        return 0
    tricks = trick_table[contract.denomination][contract.declarer]
    return calculate_score_ns(contract, vulnerability, tricks - (contract.level + 6))


def _team_board_imps(result: BoardAuction, trick_table: _TrickTable) -> int:
    if result.second_auction is None:
        raise ValueError(f"Board {result.board.board_number} is missing its second auction.")
    return calculate_imps(
        _auction_score_ns(result.auction, result.board.vulnerability, trick_table)
        - _auction_score_ns(result.second_auction, result.board.vulnerability, trick_table)
    )


def _hand_type(hand: HandProfile) -> tuple[str, str]:
    hcp = hand.hcp
    lengths = sorted(hand.shape, reverse=True)
    if hcp < 12 and hcp + sum(lengths[:2]) < 20:
        strength = "Below opening"
    elif hcp <= 14:
        strength = "Minimum opening"
    elif hcp <= 17:
        strength = "15–17 HCP"
    elif hcp <= 21:
        strength = "18–21 HCP"
    else:
        strength = "22+ HCP"
    if tuple(lengths) in ((4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)):
        shape = "Balanced"
    elif tuple(lengths) in ((4, 4, 4, 1), (5, 4, 4, 0)):
        shape = "Three-suited"
    elif lengths[0] >= 5 and lengths[1] >= 5:
        shape = "Long two-suiter"
    elif lengths[0] >= 6 and lengths[1] <= 3:
        shape = "Single-suiter"
    elif lengths[0] >= 5 and lengths[1] == 4:
        shape = "Short two-suiter"
    else:
        shape = "Other"
    return strength, shape


def _hand_type_statistics(
    results: Sequence[BoardAuction], trick_tables: _TrickTablesByBoard,
) -> tuple[_HandTypeStatistic, ...]:
    totals: dict[tuple[str, str], tuple[int, int]] = {}
    for result in results:
        imps = _team_board_imps(result, trick_tables[result.board.board_number])
        for seats, signed_imps in (
            ((Seat.NORTH, Seat.SOUTH), imps),
            ((Seat.EAST, Seat.WEST), -imps),
        ):
            categories = {_hand_type(result.board.hand_for(seat)) for seat in seats}
            for category in categories:
                frequency, total = totals.get(category, (0, 0))
                totals[category] = frequency + 1, total + signed_imps
    return tuple(
        _HandTypeStatistic(strength, shape, frequency, total)
        for (strength, shape), (frequency, total) in totals.items()
    )


def _report_progress(message: str) -> None:
    print(f"[standard-test] {message}", file=sys.stderr, flush=True)


def _build_report_statistics(
    results: Sequence[BoardAuction],
    trick_tables: _TrickTablesByBoard,
) -> tuple[_ReportStatistic, ...]:
    outcomes: list[_ContractOutcome] = []
    contested_count = 0
    ambiguous_count = 0
    uncontested_count = 0
    for result in results:
        contract = result.auction.contract
        if contract is None:
            continue

        bid_sides = {
            _partnership(entry.seat)
            for entry in result.auction.entries
            if isinstance(entry.call, Bid)
        }
        if len(bid_sides) == 2:
            contested_count += 1
        elif len(bid_sides) == 1:
            if any(
                entry.call is DoubleCall.DOUBLE
                and _partnership(entry.seat) not in bid_sides
                for entry in result.auction.entries
            ):
                ambiguous_count += 1
            else:
                uncontested_count += 1

        trick_table = trick_tables[result.board.board_number]
        declaring_side = (contract.declarer, contract.declarer.next.next)
        declaring_hcp = sum(
            result.board.hand_for(seat).hcp for seat in declaring_side
        )
        combined_lengths = {
            denomination: sum(
                result.board.hand_for(seat).shape[suit_index]
                for seat in declaring_side
            )
            for denomination, suit_index in _SUIT_INDICES.items()
        }
        major_fits = {
            denomination
            for denomination in (Denomination.SPADES, Denomination.HEARTS)
            if combined_lengths[denomination] >= 8
        }
        double_dummy_game_available = any(
            max(trick_table[denomination][seat] for seat in declaring_side)
            >= game_level + 6
            for denomination, game_level in _GAME_LEVELS.items()
        )
        outcomes.append(
            _ContractOutcome(
                game_bid=_is_game_or_higher(contract),
                made_double_dummy=(
                    trick_table[contract.denomination][contract.declarer]
                    >= contract.level + 6
                ),
                declaring_hcp=declaring_hcp,
                missed_major_fit=(
                    bool(major_fits)
                    and contract.denomination not in major_fits
                ),
                short_trump_fit=(
                    contract.denomination is not Denomination.NOTRUMP
                    and combined_lengths[contract.denomination] <= 6
                ),
                double_dummy_game_available=double_dummy_game_available,
            )
        )

    deal_count = len(results)
    contract_count = len(outcomes)
    game_bid_count = sum(outcome.game_bid for outcome in outcomes)
    partscore_count = sum(not outcome.game_bid for outcome in outcomes)
    high_hcp_outcomes = tuple(
        outcome for outcome in outcomes if outcome.declaring_hcp >= 26
    )
    low_hcp_outcomes = tuple(
        outcome for outcome in outcomes if outcome.declaring_hcp <= 21
    )
    unequal_hcp_outcomes = tuple(
        outcome for outcome in outcomes if outcome.declaring_hcp != 20
    )
    passed_out_count = deal_count - contract_count

    return (
        _ReportStatistic(
            "Game or higher bid by declarer",
            game_bid_count,
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Game or higher bid and made double dummy",
            sum(
                outcome.game_bid and outcome.made_double_dummy
                for outcome in outcomes
            ),
            "game-or-higher contracts",
            game_bid_count,
        ),
        _ReportStatistic(
            "Declarer stopped in partscore",
            partscore_count,
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Game available double dummy after stopping in partscore",
            sum(
                not outcome.game_bid
                and outcome.double_dummy_game_available
                for outcome in outcomes
            ),
            "partscore contracts",
            partscore_count,
        ),
        _ReportStatistic(
            "North-South declared",
            sum(
                result.auction.contract is not None
                and result.auction.contract.declarer
                in (Seat.NORTH, Seat.SOUTH)
                for result in results
            ),
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Declared outside an available 8+ major fit",
            sum(outcome.missed_major_fit for outcome in outcomes),
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Played in a trump fit of 6 cards or fewer (Burn's Law)",
            sum(outcome.short_trump_fit for outcome in outcomes),
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Declaring side had 26+ HCP but did not bid game",
            sum(not outcome.game_bid for outcome in high_hcp_outcomes),
            "contracts with a 26+ HCP declaring side",
            len(high_hcp_outcomes),
        ),
        _ReportStatistic(
            "Declaring side had 21 or fewer HCP and bid game",
            sum(outcome.game_bid for outcome in low_hcp_outcomes),
            "contracts with a 21-or-fewer-HCP declaring side",
            len(low_hcp_outcomes),
        ),
        _ReportStatistic(
            "Bid contract made double dummy",
            sum(outcome.made_double_dummy for outcome in outcomes),
            "bid contracts",
            contract_count,
        ),
        _ReportStatistic("Contested auctions", contested_count, "deals", deal_count),
        _ReportStatistic("Ambiguous auctions", ambiguous_count, "deals", deal_count),
        _ReportStatistic("Uncontested auctions", uncontested_count, "deals", deal_count),
        _ReportStatistic(
            "Passed out",
            passed_out_count,
            "deals",
            deal_count,
        ),
        _ReportStatistic(
            "Stronger side declared",
            sum(outcome.declaring_hcp >= 21 for outcome in unequal_hcp_outcomes),
            "contracts excluding 20-20 HCP",
            len(unequal_hcp_outcomes),
        ),
    )


def _is_game_or_higher(contract: Contract) -> bool:
    return contract.level >= _GAME_LEVELS[contract.denomination]


def _standard_rotation(board_number: int) -> tuple[Seat, Vulnerability]:
    if (
        not isinstance(board_number, int)
        or isinstance(board_number, bool)
        or board_number < 1
    ):
        raise ValueError("Board numbers must be positive integers.")
    index = (board_number - 1) % len(_VULNERABILITY_CYCLE)
    return (
        _DEALER_CYCLE[(board_number - 1) % len(_DEALER_CYCLE)],
        _VULNERABILITY_CYCLE[index],
    )


def _apply_standard_rotation(board: PBNBoard) -> PBNBoard:
    dealer, vulnerability = _standard_rotation(board.board_number)
    tags = dict(board.tags)
    tags["Dealer"] = dealer.value
    tags["Vulnerable"] = vulnerability.value
    return replace(
        board,
        dealer=dealer,
        vulnerability=vulnerability,
        tags=tags,
    )


def _dealer_script(settings: StandardTestSettings) -> str:
    # Dealer generates the cards; standard board metadata is applied afterward.
    return "\n".join(
        (
            f"generate {settings.deal_count}",
            f"produce {settings.deal_count}",
            "dealer north",
            "vulnerable none",
            "action printpbn",
            "",
        )
    )


def _opening_hcp_threshold(
    totals: Sequence[int], opened: Sequence[int]
) -> float | str:
    if any(totals[hcp] == 0 for hcp in range(9, 16)):
        return "unavailable"
    rates = [opened[hcp] / totals[hcp] for hcp in range(9, 16)]
    for index in range(5, -1, -1):
        low, high = rates[index : index + 2]
        if low <= 0.5 <= high:
            if low == high:
                return 9 + index + 0.5
            if low == 0.5 and index > 0 and rates[index - 1] == 0.5:
                return 9 + index - 0.5
            return 9 + index + (0.5 - low) / (high - low)
    if all(rate > 0.5 for rate in rates):
        return "<9"
    if all(rate < 0.5 for rate in rates):
        return ">15"
    return "unavailable"


def _report_opening_statistics(
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    results: Sequence[BoardAuction],
    report_seed: int,
    dealer_timeout: float | None,
) -> tuple[_OpeningStatistics, _OpeningStatistics]:
    excluded_seeds = {report_seed}
    excluded_seeds.update(
        result.board.seed for result in results if result.board.seed is not None
    )
    seed = _OPENING_SAMPLE_SEED
    while seed in excluded_seeds:
        seed += 1
    _report_progress(
        f"Estimating first-seat openings from {_OPENING_SAMPLE_DEALS * 4} hands."
    )
    statistics = _sample_opening_statistics(
        north_south, east_west, dealer_timeout=dealer_timeout, seed=seed,
        sample_deals=_OPENING_SAMPLE_DEALS,
    )
    _report_progress("First-seat opening estimates complete.")
    return statistics


def _first_seat_opening_system(
    system: CompositeBiddingSystem, context: DecisionContext,
) -> CompositeBiddingSystem:
    if context.auction or context.seat is not context.dealer:
        raise ValueError("Opening statistics require an empty first-seat auction.")
    context = _context_with_public_signals(context, system.modules, system.fallback)
    modules = []
    for module in system.modules:
        module_context = module._context_for_activation(context)
        if not _matches_module_opening(module_context, module):
            continue
        # Public conditions are independent of the private hand and vulnerability.
        rules = tuple(
            rule for rule in module.rules
            if rule.systemic_preempt_overcall
            or rule.condition.matches_public_context(module_context)
        )
        if rules or module.public_signals:
            modules.append(replace(module, rules=rules))
    return replace(system, modules=tuple(modules))


def _sample_opening_statistics(
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    *,
    dealer_timeout: float | None,
    sample_deals: int,
    seed: int = _OPENING_SAMPLE_SEED,
) -> tuple[_OpeningStatistics, _OpeningStatistics]:
    with tempfile.TemporaryDirectory(prefix="bridge-opening-sample-") as directory:
        script = Path(directory) / "openings.dealer"
        script.write_text(
            "\n".join(
                (
                    f"generate {sample_deals}",
                    f"produce {sample_deals}",
                    "dealer north",
                    "vulnerable none",
                    "action printpbn",
                    "",
                )
            ),
            encoding="utf-8",
        )
        boards = tuple(
            DealerProvider(timeout=dealer_timeout).generate(
                script, seed=seed
            )
        )
    if len(boards) != sample_deals:
        raise RuntimeError(
            f"Dealer produced {len(boards)} opening-sample boards; "
            f"expected {sample_deals}."
        )

    systems = (north_south, east_west)
    legal_calls = {seat: _legal_calls(None, None, 1, seat) for seat in Seat}
    totals = [0] * 38
    opened = [[0] * 38 for _ in systems]
    open_counts = [0, 0]
    call_indices = [0, 0]
    opening_systems: tuple[CompositeBiddingSystem, ...] | None = None
    for board in boards:
        rotated = _apply_standard_rotation(board)
        for seat in Seat:
            hand = rotated.hand_for(seat)
            totals[hand.hcp] += 1
            context = DecisionContext(
                hand=hand,
                auction=(),
                legal_calls=legal_calls[seat],
                seat=seat,
                dealer=seat,
                vulnerability=rotated.vulnerability,
            )
            if opening_systems is None:
                opening_systems = tuple(
                    _first_seat_opening_system(system, context) for system in systems
                )
            for index, system in enumerate(opening_systems):
                call = system.choose_call(context)
                if call is PassCall.PASS:
                    continue
                if not isinstance(call, Bid) or call not in context.legal_calls:
                    raise RuntimeError(
                        f"System {system.name!r} did not select a legal "
                        f"first-seat opening call: {call!s}."
                    )
                open_counts[index] += 1
                opened[index][hand.hcp] += 1
                call_indices[index] += (call.level - 1) * 5 + call.order[1] + 1

    hand_count = len(boards) * 4
    results = tuple(
        _OpeningStatistics(
            100 * open_counts[index] / hand_count,
            call_indices[index] / hand_count,
            _opening_hcp_threshold(totals, opened[index]),
        )
        for index in range(2)
    )
    return results[0], results[1]


def _report_html(
    settings: StandardTestSettings,
    north_south: CompositeBiddingSystem,
    east_west: CompositeBiddingSystem,
    results: Sequence[BoardAuction],
    generated_at: datetime,
    *,
    statistics: Sequence[_ReportStatistic],
    trick_tables: _TrickTablesByBoard,
    opening_statistics: tuple[_OpeningStatistics, _OpeningStatistics] | None,
    score_summary: _ReportScoreSummary | None = None,
    dealer_seeds: Sequence[int] | None = None,
) -> str:
    show_board_seeds = (
        bool(settings.auction_prefix_options)
        and dealer_seeds is not None
        and len(dealer_seeds) > 8
    )
    if (
        show_board_seeds
        and dealer_seeds is not None
        and len(dealer_seeds) != len(results)
    ):
        raise ValueError("Dealer seeds must match the number of report boards.")
    system_details = (
        _system_html(
            "System 1 (North-South at table 1)" if settings.scoring_mode == "teams" else "North-South",
            north_south,
        ),
        _system_html(
            "System 2 (East-West at table 1)" if settings.scoring_mode == "teams" else "East-West",
            east_west,
        ),
    )
    boards = "\n".join(
        _board_html(
            result,
            first=index == 0,
            trick_table=trick_tables[result.board.board_number],
            dealer_seed=(
                dealer_seeds[index]
                if show_board_seeds and dealer_seeds is not None
                else None
            ),
        )
        for index, result in enumerate(results)
    )
    statistic_rows = "\n".join(
        "<tr>"
        f'<th scope="row">{html.escape(statistic.label)}</th>'
        f'<td class="number">{statistic.occurrences}</td>'
        f'<td>{statistic.reference_count} '
        f"{html.escape(statistic.reference_label)}</td>"
        f'<td class="rate">{statistic.percentage:.1f}%</td>'
        "</tr>"
        for statistic in statistics
    )
    def format_hcp(value: float | str) -> str:
        return html.escape(value) if isinstance(value, str) else f"{value:.2f}"

    opening_note = ""
    opening_rows = ""
    if opening_statistics is not None:
        ns_openings, ew_openings = opening_statistics
        opening_note = (
            f"First-seat opening estimates use {_OPENING_SAMPLE_DEALS * 4:,} "
            "random hands, half vulnerable, independent of the report deals. "
        )
        statistics_header = (
            "<thead><tr><th>First-seat opening estimates</th><th>North-South</th>"
            "<th>East-West</th><th>Reference set</th></tr></thead>"
        )
        opening_rows = (
            f'<tr><th scope="row">Hands opened</th><td class="rate">{ns_openings.opening_percentage:.1f}%</td><td class="rate">{ew_openings.opening_percentage:.1f}%</td><td>Random hands</td></tr>'
            f'<tr><th scope="row">Mean opening-call index</th><td class="rate">{ns_openings.mean_call_index:.2f}</td><td class="rate">{ew_openings.mean_call_index:.2f}</td><td>Random hands</td></tr>'
            f'<tr><th scope="row">50% opening HCP</th><td class="rate">{format_hcp(ns_openings.fifty_percent_hcp)}</td><td class="rate">{format_hcp(ew_openings.fifty_percent_hcp)}</td><td>9–15 HCP</td></tr>'
            '<tr class="table-heading"><th>Outcome statistics</th><th>Occurrences</th><th>Reference set</th><th>Percentage</th></tr>'
        )
    else:
        statistics_header = (
            "<thead><tr><th>Outcome statistics</th><th>Occurrences</th>"
            "<th>Reference set</th><th>Percentage</th></tr></thead>"
        )

    if settings.scoring_mode == "teams":
        opening_note += "Outcome statistics describe table 1. "

    score_summary_html = ""
    if score_summary is not None:
        score_text = (
            "95% CI unavailable for one deal"
            if score_summary.confidence_low is None
            or score_summary.confidence_high is None
            else (
                "95% normal-approximation CI: "
                f"{score_summary.confidence_low:+,.1f} to "
                f"{score_summary.confidence_high:+,.1f} IMPs"
            )
        )
        score_label = (
            f"Average {html.escape(north_south.name)} teams IMPs"
            if settings.scoring_mode == "teams" else "Average NS IMPs vs PAR"
        )
        score_summary_html = (
            f'<p class="score-summary"><strong>{score_label}:</strong> '
            f"{score_summary.average_per_deal:+,.1f} IMPs per deal; "
            f"{score_text}.</p>"
        )
    hand_analysis = ""
    if settings.scoring_mode == "teams":
        hand_stats = _hand_type_statistics(results, trick_tables)

        def ranking(title: str) -> str:
            selected = sorted(
                hand_stats,
                key=lambda item: (
                    -abs(item.total_imps), item.strength, item.shape,
                ),
            )[:10]
            ordered = sorted(
                selected, key=lambda item: (-item.total_imps, item.strength, item.shape),
            )

            def score_cell(value: int | float, precision: str) -> str:
                colour = " gain" if value > 0 else " loss" if value < 0 else ""
                return f'<td class="number{colour}">{value:{precision}}</td>'

            rows = "".join(
                "<tr>"
                f"<td>{html.escape(item.strength)} / {html.escape(item.shape)}</td>"
                f'<td class="number">{item.frequency}</td>'
                f'<td class="number">{100 * item.frequency / (2 * len(results)):.1f}%</td>'
                f'{score_cell(item.total_imps, "+d")}'
                f'{score_cell(item.average_imps, "+.2f")}'
                "</tr>"
                for item in ordered
            )
            return (
                f"<h3>{html.escape(title)}</h3>"
                '<table class="statistics-table"><thead><tr><th>Hand type</th>'
                "<th>Partnerships</th><th>Frequency</th><th>Total IMPs</th>"
                f"<th>IMPs per deal</th></tr></thead><tbody>{rows}</tbody></table>"
            )

        hand_analysis = (
            '<section class="hand-analysis"><h2>Teams results by hand type</h2>'
            '<p class="small">Exploratory rankings by absolute total IMPs, not a significance test. '
            'Each matching partnership is counted once per deal; each system plays both '
            f'partnerships. Frequency is out of {2 * len(results)} partnership-deals '
            f'(twice {len(results)} deals). IMPs are '
            'System 1 gains over System 2 playing the same hands; negative values '
            'are losses. Categories combine strength and shape. '
            'Opening strength is 12+ HCP or the rule of 20; shapes are exclusive, '
            'with balanced and three-suited taking priority over short two-suiters.</p>'
            + ranking(f"System 1 ({north_south.name}): top 10")
            + "</section>"
        )
    condition_details = ""
    seed_label = "Dealer seed"
    if settings.auction_prefix_options:
        seed_label = "Simulation seed"
        prefix_noun = (
            "prefix"
            if len(settings.auction_prefix_options) == 1
            else "prefixes"
        )
        prefix_text = summarize_auction_prefixes(
            settings.auction_prefix_options
        )
        subtitle = f"Conditional test for auction {prefix_noun} {prefix_text}"
        condition_details = (
            '<p class="setting"><span class="label">Condition label:</span> '
            f"{html.escape(settings.condition_label or '')}</p>\n"
            f'<p class="setting"><span class="label">Required auction {prefix_noun}:</span> '
            f"{html.escape(prefix_text)}</p>\n"
        )
        if dealer_seeds is not None:
            seed_text = (
                "shown on each board and in the deal archive"
                if show_board_seeds
                else ", ".join(str(seed) for seed in dealer_seeds)
            )
            condition_details += (
                '<p class="setting"><span class="label">Dealer seeds '
                "(boards 1\u2013N):</span> "
                f"{html.escape(seed_text)}</p>\n"
            )
    else:
        subtitle = "Randomly generated deals and deterministic system auctions"
    return f"""\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Bridge standard test</title>
<style>
@page {{ size: A4; margin: 12mm; }}
* {{ box-sizing: border-box; }}
body {{ color: #17212b; font: 10pt/1.3 Arial, sans-serif; margin: 0; }}
h1 {{ color: #123b5d; font-size: 20pt; margin: 0 0 2mm; }}
h2 {{ color: #123b5d; font-size: 16pt; margin: 4mm 0 2mm; }}
h3 {{ font-size: 10pt; margin: 0 0 1mm; text-align: center; }}
.report-header {{ border-bottom: 1px solid #8199aa; break-after: page; margin-bottom: 4mm; padding-bottom: 3mm; page-break-after: always; }}
.subtitle {{ color: #536978; margin: 0 0 3mm; }}
.metadata {{ display: grid; gap: 2mm 7mm; grid-template-columns: 1fr 1fr; }}
.setting {{ margin: 0; }}
.label {{ color: #536978; font-weight: bold; }}
.statistics {{ margin-top: 3mm; }}
.statistics h2 {{ margin-top: 0; }}
.statistics-table {{ border-collapse: collapse; margin-top: 2mm; width: 100%; }}
.statistics-table th, .statistics-table td {{ border: 1px solid #aebdc7; padding: 1mm 1.5mm; text-align: left; }}
.statistics-table thead th {{ background: #edf3f6; }}
.statistics-table .table-heading th {{ background: #edf3f6; }}
.statistics-table tbody tr {{ break-inside: avoid; page-break-inside: avoid; }}
.statistics-table .number, .statistics-table .rate {{ text-align: right; white-space: nowrap; }}
.score-summary {{ background: #edf5f9; border: 1px solid #a8c0cc; border-left: 4px solid #176b87; border-radius: 1.5mm; color: #123b5d; font-size: 10.5pt; font-weight: bold; margin: 2.5mm 0 0; padding: 2mm 3mm; }}
.hand-analysis {{ break-after: page; page-break-after: always; }}
.hand-analysis h3 {{ text-align: left; margin: 2mm 0 0; }}
.hand-analysis .statistics-table {{ margin-top: 0.5mm; font-size: 8pt; }}
.hand-analysis .statistics-table th, .hand-analysis .statistics-table td {{ padding: 0.5mm 1mm; }}
.hand-analysis .gain {{ color: #08752c; }}
.hand-analysis .loss {{ color: #b00020; }}
.board {{ break-before: page; page-break-before: always; }}
.board.first {{ break-before: auto; page-break-before: auto; }}
.board-meta {{ color: #536978; display: flex; gap: 7mm; margin-bottom: 3mm; }}
.deal-layout {{ display: grid; grid-template-columns: 1fr 1fr 1fr; grid-template-rows: auto auto auto; gap: 2mm; }}
.hand {{ border: 1px solid #c5d0d8; border-radius: 2mm; padding: 2mm; }}
.hand.north {{ grid-area: 1 / 2; }}
.hand.west {{ grid-area: 2 / 1; }}
.hand.east {{ grid-area: 2 / 3; }}
.hand.south {{ grid-area: 3 / 2; }}
.suit-row {{ display: grid; grid-template-columns: 6mm 1fr; font-family: "Liberation Mono", monospace; font-size: 8.5pt; white-space: nowrap; }}
.double-dummy {{ align-self: end; grid-area: 3 / 1; margin: 0; max-width: 100%; }}
.double-dummy table, .auction table {{ border-collapse: collapse; width: 100%; }}
.double-dummy table {{ table-layout: fixed; }}
.double-dummy h3 {{ font-size: 7pt; margin-bottom: .5mm; }}
.double-dummy th, .double-dummy td {{ border: 1px solid #aebdc7; font-size: 7pt; line-height: 1.05; padding: .45mm .5mm; text-align: center; }}
.auction th, .auction td {{ border: 1px solid #aebdc7; padding: 1.2mm 3mm; text-align: center; }}
.double-dummy thead th, .auction th {{ background: #edf3f6; }}
.double-dummy tbody th {{ text-align: center; }}
.par-summary {{ margin: 2mm 0 0; max-width: 125mm; }}
.auction {{ margin-top: 3mm; max-width: 125mm; }}
.auction-pair {{ break-inside: avoid; display: flex; gap: 5mm; page-break-inside: avoid; }}
.auction-pair .auction {{ flex: 1; }}
.auction th.vulnerable {{ background: #b00020; color: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.contract {{ font-weight: bold; margin-top: 2mm; }}
.small {{ color: #536978; font-size: 8.5pt; }}
</style>
</head>
<body>
<header class="report-header">
  <h1>Bridge Standard Test</h1>
  <p class="subtitle">{html.escape(subtitle)}</p>
  <div class="metadata">
    <p class="setting"><span class="label">Deals:</span> {settings.deal_count}</p>
    <p class="setting"><span class="label">{seed_label}:</span> {settings.seed}</p>
    <p class="setting"><span class="label">Decision simulation N:</span>
      {settings.decision_simulation_n}
    </p>
    <p class="setting"><span class="label">Advanced out-of-book logic:</span> Disabled</p>
    <p class="setting"><span class="label">Dealer / vulnerability:</span>
      Standard 16-board rotation
    </p>
    <p class="setting"><span class="label">Generated:</span>
      {html.escape(generated_at.strftime("%Y-%m-%d %H:%M:%S %Z"))}
    </p>
    {condition_details}
    {system_details[0]}
    {system_details[1]}
  </div>
  <section class="statistics">
    <h2>Report statistics</h2>
    <p class="small">{opening_note}Deal-based rates include passed-out deals; HCP rates use contracts. A zero denominator gives 0%.</p>
    <table class="statistics-table">
      {statistics_header}
      <tbody>
        {opening_rows}
        {statistic_rows}
      </tbody>
    </table>
    {score_summary_html}
  </section>
</header>
{hand_analysis}
{boards}
</body>
</html>
"""


def _system_html(
    label: str,
    system: CompositeBiddingSystem,
) -> str:
    return (
        f'<p class="setting"><span class="label">{html.escape(label)}:</span> '
        f"{html.escape(system.name)}</p>"
    )


def _board_html(
    result: BoardAuction,
    *,
    first: bool,
    trick_table: _TrickTable,
    dealer_seed: int | None = None,
) -> str:
    board = result.board
    dealer = html.escape(board.dealer.name.title())
    vulnerability = html.escape(board.vulnerability.value)
    contract = (
        "Passed out"
        if result.auction.contract is None
        else html.escape(str(result.auction.contract))
    )
    first_class = " first" if first else ""
    hands = "\n".join(
        _hand_html(board, seat, seat.name.lower())
        for seat in (Seat.NORTH, Seat.WEST, Seat.EAST, Seat.SOUTH)
    )
    par_result = calculate_par_result(
        trick_table,
        board.dealer,
        board.vulnerability,
    )
    par_contracts = "; ".join(
        html.escape(str(contract)) for contract in par_result.contracts
    ) or "Passed out"
    rows = _auction_rows(result.auction)
    headers = _auction_headers(board.vulnerability)
    seed_html = (
        f"<span>Dealer seed: {dealer_seed}</span>"
        if dealer_seed is not None
        else ""
    )
    auction_html = f"""\
  <section class="auction">
    <h3>{'Table 1: System 1 NS, System 2 EW' if result.second_auction is not None else 'Auction'}</h3>
    <table>
      <thead>{headers}</thead>
      <tbody>{rows}</tbody>
    </table>
    <p class="contract">Result: {contract}</p>
  </section>"""
    if result.second_auction is not None:
        second_contract = (
            "Passed out" if result.second_auction.contract is None
            else html.escape(str(result.second_auction.contract))
        )
        first_score = _auction_score_ns(result.auction, board.vulnerability, trick_table)
        second_score = _auction_score_ns(result.second_auction, board.vulnerability, trick_table)
        auction_html = f"""\
  <p class="contract">System 1: {_team_board_imps(result, trick_table):+d} IMPs
    (table 1 NS {first_score:+d}; table 2 NS {second_score:+d})</p>
  <div class="auction-pair">
    {auction_html}
    <section class="auction">
      <h3>Table 2: System 2 NS, System 1 EW</h3>
      <table><thead>{headers}</thead><tbody>{_auction_rows(result.second_auction)}</tbody></table>
      <p class="contract">Result: {second_contract}</p>
    </section>
  </div>"""
    return f"""\
<article class="board{first_class}">
  <h2>Board {board.board_number}</h2>
  <div class="board-meta">
    <span>Dealer: {dealer}</span>
    <span>Vulnerability: {vulnerability}</span>
    {seed_html}
  </div>
  <div class="deal-layout">
    {hands}
    {_double_dummy_table_html(trick_table)}
  </div>
  <p class="par-summary"><strong>PAR score (NS):</strong>
    {par_result.score_ns:+d}
    &nbsp; <strong>Contract(s):</strong> {par_contracts}
  </p>
{auction_html}
</article>
"""


def _double_dummy_table_html(trick_table: _TrickTable) -> str:
    strains = (
        (Denomination.NOTRUMP, "NT"),
        (Denomination.SPADES, "♠"),
        (Denomination.HEARTS, "♥"),
        (Denomination.DIAMONDS, "♦"),
        (Denomination.CLUBS, "♣"),
    )
    headers = "".join(
        f'<th scope="col">{strain}</th>'
        for _, strain in strains
    )
    rows = "".join(
        "<tr>"
        f'<th scope="row">{seat.value}</th>'
        + "".join(
            f"<td>{trick_table[denomination][seat]}</td>"
            for denomination, _ in strains
        )
        + "</tr>"
        for seat in (Seat.NORTH, Seat.SOUTH, Seat.EAST, Seat.WEST)
    )
    return f"""\
<section class="double-dummy">
  <h3>Double-dummy tricks</h3>
  <table>
    <thead><tr><th scope="col">Declarer</th>{headers}</tr></thead>
    <tbody>{rows}</tbody>
  </table>
</section>
"""


def _hand_html(board: PBNBoard, seat: Seat, position: str) -> str:
    hand = board.hands[seat]
    rows = []
    for suit, symbol, color in _SUIT_ROWS:
        ranks = "".join(
            rank for rank in _RANK_ORDER if rank in hand.suits["SHDC".index(suit)]
        )
        ranks = ranks or "&mdash;"
        rows.append(
            f'<div class="suit-row"><span style="color:{color}">{symbol}</span>'
            f"<span>{ranks}</span></div>"
        )
    return (
        f'<section class="hand {position}"><h3>{seat.name.title()}</h3>'
        + "".join(rows)
        + "</section>"
    )


def _auction_rows(auction: AuctionResult) -> str:
    if not auction.entries:
        return ""
    first_column = _SEAT_COLUMNS[auction.entries[0].seat]
    rows: list[list[str]] = []
    for call_index, entry in enumerate(auction.entries):
        row_index = (first_column + call_index) // 4
        while len(rows) <= row_index:
            rows.append([""] * 4)
        rows[row_index][_SEAT_COLUMNS[entry.seat]] = html.escape(str(entry.call))
    return "".join(
        "<tr>" + "".join(f"<td>{call}</td>" for call in calls) + "</tr>"
        for calls in rows
    )


def _auction_headers(vulnerability: Vulnerability) -> str:
    headers: list[str] = []
    for seat in (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST):
        vulnerable = (
            vulnerability is Vulnerability.ALL
            or (
                vulnerability is Vulnerability.NORTH_SOUTH
                and seat in (Seat.NORTH, Seat.SOUTH)
            )
            or (
                vulnerability is Vulnerability.EAST_WEST
                and seat in (Seat.EAST, Seat.WEST)
            )
        )
        class_name = ' class="vulnerable"' if vulnerable else ""
        headers.append(f"<th{class_name}>{seat.name.title()}</th>")
    return "<tr>" + "".join(headers) + "</tr>"


def _render_pdf(document: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=document).write_pdf(target=output)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("WeasyPrint completed without producing a PDF.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a standard bridge deal-and-auction PDF."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="TOML settings file (default: simulation/standard-test.toml)",
    )
    parser.add_argument(
        "--north-south-system",
        "--ns-system",
        type=Path,
        help="override the North-South system TOML path",
    )
    parser.add_argument(
        "--east-west-system",
        "--ew-system",
        type=Path,
        help="override the East-West system TOML path",
    )
    parser.add_argument(
        "--auction-prefix",
        "--auction",
        nargs="+",
        metavar="SEAT:CALL",
        help="condition deals on a clockwise auction prefix",
    )
    parser.add_argument(
        "--ew-uncontested-only",
        action="store_true",
        help="make East-West pass after any opposing non-pass call",
    )
    parser.add_argument(
        "--scoring", choices=("teams", "par"),
        help="scoring mode: two-table teams (default) or IMPs versus par",
    )
    parser.add_argument("--seed", type=int, help="reproducible simulation seed")
    parser.add_argument(
        "--dealer-timeout",
        type=float,
        default=DEFAULT_DEALER_TIMEOUT_SECONDS,
        help=(
            "maximum seconds for each Dealer process "
            f"(default: {DEFAULT_DEALER_TIMEOUT_SECONDS:g}; use 0 to disable)"
        ),
    )
    parser.add_argument(
        "--deal-count",
        type=int,
        help="number of boards to generate (inferred from --replay-deals if omitted)",
    )
    parser.add_argument(
        "--decision-simulation-n",
        type=int,
        help="number of samples for simulation-based bidding decisions",
    )
    parser.add_argument(
        "--bidding-workers",
        type=int,
        help="number of parallel board-bidding processes (default: 12)",
    )
    parser.add_argument(
        "--replay-deals",
        type=Path,
        help="reuse exact PBN deals saved beside a previous report",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="override the PDF output path from the settings file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the saved auction checkpoint for the original --output path",
    )
    arguments = parser.parse_args(argv)
    if arguments.resume and arguments.output is None:
        parser.error("--resume requires the original --output path")
    settings = load_settings(arguments.config)
    overrides: dict[str, object] = {}
    if arguments.scoring is not None:
        overrides["scoring_mode"] = arguments.scoring
    if arguments.north_south_system is not None:
        system_path = arguments.north_south_system.expanduser().resolve()
        overrides["north_south_system"] = system_path
        overrides["north_south_abbreviation"] = _default_system_abbreviation(
            system_path
        )
    if arguments.east_west_system is not None:
        system_path = arguments.east_west_system.expanduser().resolve()
        overrides["east_west_system"] = system_path
        overrides["east_west_abbreviation"] = _default_system_abbreviation(
            system_path
        )
    if arguments.ew_uncontested_only:
        overrides["east_west_uncontested_only"] = True
        overrides["east_west_abbreviation"] = (
            f"{overrides.get('east_west_abbreviation', settings.east_west_abbreviation)}-QUIET"
        )
    if arguments.auction_prefix is not None:
        prefix = _parse_auction_prefix(arguments.auction_prefix)
        overrides["auction_prefix"] = prefix
        overrides["auction_prefix_alternatives"] = ()
        overrides["condition_label"] = _auction_condition_label(prefix)
    if arguments.seed is not None:
        overrides["seed"] = _integer_setting(
            {"seed": arguments.seed},
            "seed",
            minimum=0,
        )
    if arguments.deal_count is not None:
        overrides["deal_count"] = _integer_setting(
            {"deal_count": arguments.deal_count},
            "deal_count",
            minimum=1,
        )
    if arguments.decision_simulation_n is not None:
        overrides["decision_simulation_n"] = _integer_setting(
            {"decision_simulation_n": arguments.decision_simulation_n},
            "decision_simulation_n",
            minimum=1,
        )
    if arguments.bidding_workers is not None:
        overrides["bidding_workers"] = _integer_setting(
            {"bidding_workers": arguments.bidding_workers}, "bidding_workers", minimum=1,
        )

    replay_boards = (
        _load_report_deals(arguments.replay_deals)
        if arguments.replay_deals is not None
        else None
    )
    if replay_boards is not None:
        if arguments.deal_count is None:
            overrides["deal_count"] = len(replay_boards)
        if arguments.seed is None:
            run_seed = replay_boards[0].tags.get("BridgeSimRunSeed")
            if run_seed is not None:
                try:
                    overrides["seed"] = _integer_setting(
                        {"replay run seed": int(run_seed)},
                        "replay run seed",
                        minimum=0,
                    )
                except ValueError as error:
                    raise ValueError(
                        "Replay deal file has an invalid BridgeSimRunSeed tag."
                    ) from error

    settings = replace(settings, **overrides)
    output = _run_standard_test(
        settings,
        output=arguments.output,
        predealt_boards=replay_boards,
        resume=arguments.resume,
        dealer_timeout=(
            None if arguments.dealer_timeout == 0 else arguments.dealer_timeout
        ),
    )
    print(
        f"Generated {settings.deal_count} boards with seed {settings.seed}: "
        f"{output}"
    )
    print(f"Exact deals saved to: {output.with_suffix('.pbn')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
