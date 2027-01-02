from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from . import model as _model
from .deals import NoDealsGeneratedError, PBNBoard, Vulnerability
from .model import (
    AuctionEntry,
    AuctionDeal,
    Bid,
    Call,
    Contract,
    Denomination,
    DoubleCall,
    PassCall,
    RedoubleCall,
    Seat,
    _same_partnership,
)
from .systems import (
    AuctionStateGenerator,
    BiddingSystem,
    CompositeBiddingSystem,
    DecisionContext,
    DefaultPassReason,
    OutOfBookDecision,
    _auction_call_pattern_matches,
    _simulation_auction_patterns,
)


DEFAULT_SIMULATION_N = 64


def _preserve_opponent_calls(calls: tuple[Call, ...]) -> bool:
    from .support_doubles import support_auction_prefixes

    return calls in support_auction_prefixes() or any(
        _auction_call_pattern_matches(prefix, calls)
        for prefix in _simulation_auction_patterns("preserve_opponents")
    )


def _simulation_unconstrained_entries(
    auction: Sequence[AuctionEntry], perspective: Seat,
    system: CompositeBiddingSystem | None = None,
) -> tuple[int, ...]:
    start = next(
        (index for index, entry in enumerate(auction) if entry.call is not PassCall.PASS),
        len(auction),
    )
    calls = tuple(entry.call for entry in auction[start:start + 4])
    if system is not None and any(
        calls in module.simulation_preserve_opponents for module in system.modules
    ):
        return ()
    if len(calls) == 4 and _preserve_opponent_calls(calls):
        return ()
    return tuple(
        index for index, entry in enumerate(auction)
        if not _same_partnership(entry.seat, perspective)
    )


@dataclass
class _AuctionState:
    seat: Seat
    bid: Bid | None = field(init=False, default=None)
    bidder: Seat | None = field(init=False, default=None)
    multiplier: int = field(init=False, default=1)
    consecutive_passes: int = field(init=False, default=0)

    def legal_calls(self) -> frozenset[Call]:
        return _legal_calls(self.bid, self.bidder, self.multiplier, self.seat)

    def legal_calls_for_entry(self, entry: AuctionEntry) -> frozenset[Call]:
        if entry.seat is not self.seat:
            raise ValueError(
                f"Auction turn expected {self.seat.value}, got {entry.seat.value}."
            )
        legal_calls = self.legal_calls()
        if entry.call not in legal_calls:
            raise ValueError(
                f"Auction call {entry.call!s} is illegal for seat {entry.seat.value}."
            )
        return legal_calls

    @property
    def closing_passes(self) -> int:
        return 4 if self.bid is None else 3

    @property
    def complete(self) -> bool:
        return self.consecutive_passes == self.closing_passes

    def advance(self, call: Call) -> None:
        if isinstance(call, Bid):
            self.bid, self.bidder, self.multiplier = call, self.seat, 1
        elif call is DoubleCall.DOUBLE:
            self.multiplier = 2
        elif call is RedoubleCall.REDOUBLE:
            self.multiplier = 4
        else:
            self.consecutive_passes += 1
            self.seat = self.seat.next
            return
        self.consecutive_passes = 0
        self.seat = self.seat.next

    def contract(self, entries: Sequence[AuctionEntry]) -> Contract | None:
        return None if self.bid is None else _make_contract(self.bid, entries, self.multiplier)


def run_auction(
    deal: AuctionDeal,
    north_south_system: BiddingSystem,
    east_west_system: BiddingSystem,
    dealer: Seat = Seat.NORTH,
    *,
    vulnerability: Vulnerability = Vulnerability.NONE,
    simulation_n: int = DEFAULT_SIMULATION_N,
    simulation_seed: int | None = None,
    on_unresolved_forcing_pass: Callable[[int], None] | None = None,
    on_default_pass: Callable[[int, DefaultPassReason], None] | None = None,
) -> _model.AuctionResult:
    """Run an auction from an existing deal's HCP/shape profiles.

    Systems receive the current bidder's profile, public auction, legal calls,
    seat, dealer, and vulnerability. The auction supports PASS, contract bids,
    doubles, and redoubles. Simulation-driven rules use ``simulation_n`` sampled
    deals and ``simulation_seed``, defaulting to Unix time in seconds.
    """
    if not isinstance(simulation_n, int) or isinstance(simulation_n, bool) or simulation_n < 1:
        raise ValueError("simulation_n must be a positive integer.")
    if simulation_seed is not None and (
        not isinstance(simulation_seed, int)
        or isinstance(simulation_seed, bool)
        or simulation_seed < 0
    ):
        raise ValueError("simulation_seed must be a non-negative integer.")
    resolved_simulation_seed = (
        int(time.time()) if simulation_seed is None else simulation_seed
    )
    entries: list[AuctionEntry] = []
    state = _AuctionState(dealer)
    state_generators = {
        id(system): AuctionStateGenerator(system.modules, fallback=system.fallback)
        for system in (north_south_system, east_west_system)
        if isinstance(system, CompositeBiddingSystem)
    }

    while True:
        current_seat = state.seat
        legal_calls = state.legal_calls()
        if _partnership(current_seat) == "NS":
            system, opponent_system = north_south_system, east_west_system
        else:
            system, opponent_system = east_west_system, north_south_system

        def evaluate_candidate_calls(
            candidates: Sequence[Call],
            opposite_hcp_range: tuple[int, int] | None,
            bid_declarer: Seat | None = None,
            *,
            allow_hypothetical_contracts: bool = False,
        ) -> Call:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError(
                    "Simulation-based bidding requires a PBNBoard with the "
                    "complete cards for each hand."
                )
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError(
                    "Simulation-based bidding requires modular composite systems."
                )
            from .model_assistant import (
                _highest_rated_call,
                _warn_no_compatible_deals,
                rate_candidate_calls,
            )

            auction = tuple(entries)
            unconstrained_entries = _simulation_unconstrained_entries(auction, current_seat, system)
            try:
                ratings = rate_candidate_calls(
                    perspective=current_seat,
                    hand=deal.hands[current_seat],
                    auction=auction,
                    partner_system=system,
                    opponent_system=opponent_system,
                    dealer=dealer,
                    vulnerability=vulnerability,
                    candidates=candidates,
                    n=simulation_n,
                    seed=resolved_simulation_seed,
                    unconstrained_entries=unconstrained_entries,
                    opposite_hcp_range=opposite_hcp_range,
                    bid_declarer=bid_declarer,
                    allow_hypothetical_contracts=allow_hypothetical_contracts,
                )
            except NoDealsGeneratedError:
                _warn_no_compatible_deals()
                return PassCall.PASS
            return _highest_rated_call(candidates, ratings)

        def evaluate_candidates(candidates: Sequence[Call]) -> Call:
            return evaluate_candidate_calls(candidates, None)

        def evaluate_candidates_with_opposite_hcp(
            candidates: Sequence[Call],
            opposite_hcp_range: tuple[int, int],
        ) -> Call:
            return evaluate_candidate_calls(candidates, opposite_hcp_range)

        def evaluate_candidates_for_partner(candidates: Sequence[Call]) -> Call:
            return evaluate_candidate_calls(candidates, None, current_seat.next.next)

        def evaluate_hypothetical_contracts(candidates: Sequence[Call]) -> Call:
            return evaluate_candidate_calls(
                candidates, None, allow_hypothetical_contracts=True,
            )

        def evaluate_pass_blast_invite(
            candidates: Sequence[Call], fit_suit: Denomination | None,
            hcp_range: tuple[int, int] | None,
        ) -> tuple[Call, Call]:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError(
                    "Simulation-based bidding requires a PBNBoard with the complete cards."
                )
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError(
                    "Simulation-based bidding requires modular composite systems."
                )
            from .model_assistant import rate_pass_blast_invite

            auction = tuple(entries)
            return rate_pass_blast_invite(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=auction, partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, candidates=candidates, fit_suit=fit_suit,
                partner_hcp_range=hcp_range, n=simulation_n,
                seed=resolved_simulation_seed,
            )

        def evaluate_pass_blast_notrump(
            majors: Sequence[Denomination], hcp_range: tuple[int, int] | None,
        ) -> tuple[bool, bool]:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Simulation-based bidding requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Simulation-based bidding requires modular composite systems.")
            from .model_assistant import rate_pass_blast_notrump

            return rate_pass_blast_notrump(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, majors=majors,
                partner_hcp_range=hcp_range, n=simulation_n, seed=resolved_simulation_seed,
            )

        def evaluate_pass_blast_response(candidates: Sequence[Call]) -> Call:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Simulation-based bidding requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Simulation-based bidding requires modular composite systems.")
            from .model_assistant import _highest_rated_call, rate_candidate_calls

            ratings = rate_candidate_calls(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, candidates=candidates,
                n=simulation_n, seed=resolved_simulation_seed,
            )
            return _highest_rated_call(candidates, ratings)

        def evaluate_xynt_majors(
            partscores: Sequence[Call], games: Sequence[Call],
            hcp_range: tuple[int, int] | None,
        ) -> tuple[bool, bool]:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Simulation-based bidding requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Simulation-based bidding requires modular composite systems.")
            from .model_assistant import rate_xynt_majors

            return rate_xynt_majors(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, partscores=partscores, games=games,
                partner_hcp_range=hcp_range, n=simulation_n, seed=resolved_simulation_seed,
            )

        def evaluate_preempt_response(
            partscores: Sequence[Call], games: Sequence[Call], preferred_games: Sequence[Call],
            hcp_range: tuple[int, int] | None,
        ) -> tuple[bool, bool, Call, Call]:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Simulation-based bidding requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Simulation-based bidding requires modular composite systems.")
            from .model_assistant import rate_preempt_response

            return rate_preempt_response(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, partscores=partscores, games=games,
                preferred_games=preferred_games, partner_hcp_range=hcp_range,
                n=simulation_n, seed=resolved_simulation_seed,
            )

        def evaluate_preempt_maximum() -> bool:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Simulation-based bidding requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Simulation-based bidding requires modular composite systems.")
            from .model_assistant import rate_preempt_maximum

            return rate_preempt_maximum(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system,
                opponent_system=opponent_system, dealer=dealer,
                vulnerability=vulnerability, n=simulation_n, seed=resolved_simulation_seed,
            )

        def evaluate_expected_fit(candidates: Sequence[Call]) -> Call:
            if not isinstance(deal, PBNBoard):
                raise RuntimeError("Expected-fit simulation requires a PBNBoard.")
            if not isinstance(system, CompositeBiddingSystem) or not isinstance(
                opponent_system, CompositeBiddingSystem
            ):
                raise RuntimeError("Expected-fit simulation requires modular composite systems.")
            from .model_assistant import rate_expected_fit

            return rate_expected_fit(
                perspective=current_seat, hand=deal.hands[current_seat],
                auction=tuple(entries), partner_system=system, opponent_system=opponent_system,
                dealer=dealer, vulnerability=vulnerability, candidates=candidates,
                n=simulation_n, seed=resolved_simulation_seed,
                unconstrained_entries=_simulation_unconstrained_entries(entries, current_seat, system),
            )

        context = DecisionContext(
            hand=deal.hand_for(current_seat),
            auction=tuple(entries),
            legal_calls=legal_calls,
            seat=current_seat,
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
            expected_fit_evaluator=evaluate_expected_fit,
            on_unresolved_forcing_pass=(
                (lambda: on_unresolved_forcing_pass(len(entries)))
                if on_unresolved_forcing_pass is not None
                else None
            ),
            on_default_pass=(
                (lambda reason: on_default_pass(len(entries), reason))
                if on_default_pass is not None
                else None
            ),
        )
        if isinstance(system, CompositeBiddingSystem):
            call = system.choose_call_with_state(
                context,
                state_generators[id(system)],
            )
        else:
            call = system.choose_call(context)
        if call is OutOfBookDecision.OUT_OF_BOOK:
            raise RuntimeError(
                f"System {type(system).__name__!r} is out of book for "
                f"{current_seat.value}; use the model assistant to choose a call."
            )
        if call not in legal_calls:
            raise ValueError(
                f"System {type(system).__name__!r} returned illegal call {call!s} "
                f"for seat {current_seat.value}."
            )

        entry = AuctionEntry(current_seat, call)
        for state_generator in state_generators.values():
            state_generator.advance(entry, context)
        entries.append(entry)
        state.advance(call)
        if state.complete:
            return _model.AuctionResult(tuple(entries), state.contract(entries))


def _legal_calls(
    current_bid: Bid | None,
    current_bidder: Seat | None,
    multiplier: int,
    current_seat: Seat,
) -> frozenset[Call]:
    calls: set[Call] = {PassCall.PASS}
    for level in range(1, 8):
        for denomination in Denomination:
            bid = Bid(level, denomination)
            if current_bid is None or bid.order > current_bid.order:
                calls.add(bid)
    if current_bid is not None and current_bidder is not None:
        same_side = _same_partnership(current_seat, current_bidder)
        if multiplier == 1 and not same_side:
            calls.add(DoubleCall.DOUBLE)
        elif multiplier == 2 and same_side:
            calls.add(RedoubleCall.REDOUBLE)
    return frozenset(calls)


def _make_contract(
    final_bid: Bid,
    entries: Sequence[AuctionEntry],
    multiplier: int,
) -> Contract:
    final_bidder = next(entry.seat for entry in reversed(entries) if entry.call == final_bid)
    declarer = next(
        entry.seat
        for entry in entries
        if _same_partnership(entry.seat, final_bidder)
        and isinstance(entry.call, Bid)
        and entry.call.denomination == final_bid.denomination
    )
    return Contract(final_bid.level, final_bid.denomination, declarer, multiplier)


def _partnership(seat: Seat) -> str:
    return "NS" if _same_partnership(seat, Seat.NORTH) else "EW"
