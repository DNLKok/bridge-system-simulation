import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Sequence
from types import SimpleNamespace
from unittest.mock import patch

from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, PBNBoard, Vulnerability, parse_pbn
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Contract,
    Denomination,
    DoubleCall,
    PassCall,
    RedoubleCall,
    Seat,
)
from bridge_sim.feasibility import QUICK_GENERATE_LIMIT
from bridge_sim.model_assistant import (
    DEFAULT_N,
    InsufficientDealsGeneratedError,
    ModelAssistantResult,
    _advanced_candidate_calls,
    _best_sampled_fit,
    _result_as_json,
    _preempt_reply_filter,
    _sample_auction_boards,
    _score_call_ns,
    rate_candidate_calls,
    rate_expected_fit,
    rate_preempt_maximum,
    rate_preempt_response,
    run_model_assistant,
)


ROOT = Path(__file__).resolve().parents[1]
PBN_SAMPLE = ROOT / "dealer" / "output2.txt"
PASSOUT_SYSTEM = ROOT / "systems" / "passout-cheapest-call.toml"


class FakeDealerProvider:
    def __init__(self, boards: Sequence[PBNBoard]) -> None:
        self.boards = boards
        self.script: str | None = None
        self.seed: int | None = None
        self.calls: list[tuple[str, int | None]] = []

    def generate(
        self,
        script_path: str | Path,
        *,
        seed: int | None = None,
    ) -> Iterator[PBNBoard]:
        self.script = Path(script_path).read_text(encoding="utf-8")
        self.seed = seed
        self.calls.append((self.script, seed))
        requested = next(
            int(line.split()[1])
            for line in self.script.splitlines()
            if line.startswith("produce ")
        )
        yield from self.boards[:requested]


class FakeDDS:
    def __init__(
        self,
        table_count: int | None = None,
        table: dict[Denomination, dict[Seat, int]] | None = None,
    ) -> None:
        self.table_count = table_count
        self.table = table
        self.boards: tuple[PBNBoard, ...] | None = None
        self.call_count = 0

    def solve_trick_tables(
        self,
        boards: Sequence[PBNBoard],
    ) -> tuple[dict[Denomination, dict[Seat, int]], ...]:
        self.call_count += 1
        self.boards = tuple(boards)
        count = (
            len(self.boards)
            if self.table_count is None
            else self.table_count
        )
        table = self.table or {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        return (table,) * count


class ModelAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        with PBN_SAMPLE.open(encoding="utf-8") as sample:
            self.board = next(parse_pbn(sample))
        self.hand = self.board.hands[self.board.dealer]

    def test_expected_fit_uses_sampled_lengths_without_double_dummy(self) -> None:
        b = lambda level, suit: Bid(level, Denomination(suit))
        auction = (
            AuctionEntry(Seat.WEST, b(1, "H")), AuctionEntry(Seat.NORTH, DoubleCall.DOUBLE),
            AuctionEntry(Seat.EAST, PassCall.PASS), AuctionEntry(Seat.SOUTH, PassCall.PASS),
            AuctionEntry(Seat.WEST, RedoubleCall.REDOUBLE), AuctionEntry(Seat.NORTH, PassCall.PASS),
            AuctionEntry(Seat.EAST, b(2, "C")), AuctionEntry(Seat.SOUTH, PassCall.PASS),
            AuctionEntry(Seat.WEST, b(2, "D")), AuctionEntry(Seat.NORTH, PassCall.PASS),
        )
        provider = FakeDealerProvider((self.board,))
        with patch("bridge_sim.model_assistant.TablesPBN4Solver") as solver:
            result = rate_expected_fit(
                perspective=Seat.EAST, hand=self.board.hands[Seat.EAST], auction=auction,
                partner_system=ROOT / "systems/dutch-doubleton.toml",
                opponent_system=ROOT / "systems/dutch-doubleton.toml",
                dealer=self.board.dealer, vulnerability=self.board.vulnerability,
                candidates=(PassCall.PASS, b(2, "H")), n=1, seed=7,
                dealer_provider=provider, unconstrained_entries=(1, 3, 5, 7, 9),
            )
        self.assertEqual(result, b(2, "H"))
        solver.return_value.solve_trick_tables.assert_not_called()

    def test_expected_fit_averages_samples_and_prefers_pass_on_ties(self) -> None:
        hands = dict(self.board.hands)
        hands[Seat.SOUTH], hands[Seat.WEST] = hands[Seat.WEST], hands[Seat.SOUTH]
        swapped = replace(self.board, hands=hands)
        auction = (AuctionEntry(Seat.SOUTH, Bid(2, Denomination.HEARTS)),)
        candidates = (PassCall.PASS, Bid(2, Denomination.SPADES))
        self.assertEqual(
            _best_sampled_fit((self.board, swapped, swapped), Seat.NORTH, auction, candidates),
            PassCall.PASS,
        )
        self.assertEqual(
            _best_sampled_fit((self.board, swapped, swapped, swapped), Seat.NORTH, auction, candidates),
            Bid(2, Denomination.SPADES),
        )

    def preempt_board(self, shape: tuple[int, int, int, int]) -> PBNBoard:
        spades, hearts, diamonds, clubs = ("98765432"[:length] for length in shape)
        opener = CardHand((spades, hearts, diamonds, clubs))
        remaining = [
            (suit, rank) for suit in range(4) for rank in "AKQJT98765432"
            if rank not in opener.suits[suit]
        ]
        hands = {Seat.NORTH: opener}
        for index, seat in enumerate((Seat.EAST, Seat.SOUTH, Seat.WEST)):
            cards = remaining[index * 13:(index + 1) * 13]
            spades, hearts, diamonds, clubs = (
                "".join(rank for card_suit, rank in cards if card_suit == suit)
                for suit in range(4)
            )
            hands[seat] = CardHand((spades, hearts, diamonds, clubs))
        return PBNBoard(1, Seat.NORTH, Vulnerability.NONE, hands)

    def test_inquiry_filter_applies_shape_and_public_score_cutoff(self) -> None:
        system = ROOT / "systems/six-card-preempts.toml"
        cases = (
            ("2D", "3D", (2, 3, 6, 2), False, True),
            ("2D", "3D", (2, 3, 6, 2), True, False),
            ("2D", "3H", (3, 1, 6, 3), False, False),
            ("2D", "3H", (3, 1, 6, 3), True, True),
            ("2H", "3H", (1, 6, 3, 3), False, True),
            ("2H", "3H", (1, 6, 3, 3), True, False),
            ("2H", "3S", (1, 6, 3, 3), True, True),
            ("2S", "3NT", (6, 3, 2, 2), True, True),
            ("2S", "3NT", (6, 3, 2, 2), False, False),
            ("2S", "3S", (6, 3, 2, 2), False, True),
            ("2S", "3D", (6, 3, 1, 3), False, True),
            ("2S", "3D", (6, 3, 1, 3), True, True),
            ("2S", "3H", (6, 1, 5, 1), True, False),
            ("2S", "3NT", (6, 3, 1, 3), True, False),
        )
        for opening, reply, shape, maximum, expected in cases:
            with self.subTest(opening=opening, reply=reply, maximum=maximum, shape=shape):
                board = self.preempt_board(shape)
                auction = (
                    AuctionEntry(Seat.NORTH, Bid(int(opening[0]), Denomination(opening[1:]))),
                    AuctionEntry(Seat.EAST, PassCall.PASS),
                    AuctionEntry(Seat.SOUTH, Bid(2, Denomination.NOTRUMP)),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                    AuctionEntry(Seat.NORTH, Bid(int(reply[0]), Denomination(reply[1:]))),
                    AuctionEntry(Seat.EAST, PassCall.PASS),
                )
                provider = FakeDealerProvider((board,))
                reference = {Denomination.NOTRUMP: {Seat.SOUTH: 8}}
                candidate = {Denomination.NOTRUMP: {Seat.SOUTH: 9 if maximum else 8}}
                accepts = _preempt_reply_filter(
                    perspective=Seat.SOUTH, auction=auction,
                    partner_system=system, opponent_system=PASSOUT_SYSTEM,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, n=1, seed=7,
                    generate=QUICK_GENERATE_LIMIT, provider=provider,
                    solver=FakeDDS(table=reference), unconstrained_entries=(),
                )
                assert accepts is not None
                self.assertEqual(accepts((board,), (candidate,)), (expected,))
                self.assertEqual(accepts((board,), (candidate,)), (expected,))
                self.assertLessEqual(len(provider.calls), 1)
                if opening == "2S" and reply == "3D" and shape == (6, 3, 1, 3):
                    self.assertFalse(provider.calls)

    def test_unconstrained_inquiry_reply_is_not_filtered(self) -> None:
        p = PassCall.PASS
        accepts = _preempt_reply_filter(
            perspective=Seat.SOUTH,
            auction=(
                AuctionEntry(Seat.NORTH, Bid(2, Denomination.HEARTS)),
                AuctionEntry(Seat.EAST, p), AuctionEntry(Seat.SOUTH, Bid(2, Denomination.NOTRUMP)),
                AuctionEntry(Seat.WEST, p), AuctionEntry(Seat.NORTH, Bid(3, Denomination.HEARTS)),
                AuctionEntry(Seat.EAST, p),
            ),
            partner_system="unused", opponent_system="unused",
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, n=1, seed=7,
            generate=QUICK_GENERATE_LIMIT, provider=FakeDealerProvider((self.board,)),
            solver=FakeDDS(), unconstrained_entries=(4,),
        )
        self.assertIsNone(accepts)

    def test_inquiry_sampler_refills_independently_and_reuses_trick_tables(self) -> None:
        minimum = self.preempt_board((2, 6, 2, 3))
        maximum = self.preempt_board((3, 6, 2, 2))
        provider = FakeDealerProvider((minimum, maximum))
        auction = (
            AuctionEntry(Seat.NORTH, Bid(2, Denomination.HEARTS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(2, Denomination.NOTRUMP)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
            AuctionEntry(Seat.NORTH, Bid(3, Denomination.HEARTS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        low = {Denomination.NOTRUMP: {Seat.SOUTH: 8}}
        high = {Denomination.NOTRUMP: {Seat.SOUTH: 9}}
        solver = FakeDDS()
        with patch.object(
            solver, "solve_trick_tables", side_effect=[(low, high), (low, high), (high, low)]
        ) as solve:
            boards, tables = _sample_auction_boards(
                perspective=Seat.SOUTH, hand=None, auction=auction,
                partner_system=ROOT / "systems/six-card-preempts.toml", opponent_system=PASSOUT_SYSTEM,
                dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, n=2, seed=7,
                generate=QUICK_GENERATE_LIMIT, provider=provider, solver=solver,
                unconstrained_entries=(),
            )
        self.assertEqual(boards, (minimum, maximum))
        self.assertEqual(tables, (low, low))
        self.assertEqual(solve.call_count, 3)
        self.assertEqual([seed for _, seed in provider.calls], [8, 7, 9])
        self.assertTrue(all("predeal " not in script for script, _ in provider.calls))

        with patch.object(
            solver, "solve_trick_tables", side_effect=[(high, high), (low, low), (high, high)]
        ):
            with self.assertRaisesRegex(InsufficientDealsGeneratedError, "matched the weak-two"):
                _sample_auction_boards(
                    perspective=Seat.SOUTH, hand=None, auction=auction,
                    partner_system=ROOT / "systems/six-card-preempts.toml", opponent_system=PASSOUT_SYSTEM,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, n=2, seed=7,
                    generate=QUICK_GENERATE_LIMIT, provider=provider, solver=solver,
                    unconstrained_entries=(),
                )

    def test_preempt_endpoints_compare_best_games_per_deal_and_select_maximum_partscore(self) -> None:
        p = PassCall.PASS
        h, s, nt = Bid(4, Denomination.HEARTS), Bid(2, Denomination.SPADES), Bid(3, Denomination.NOTRUMP)
        minimum = (
            {"PASS": 7, "2S": 6, "4H": 12, "3NT": 0},
            {"PASS": 7, "2S": 6, "4H": 0, "3NT": 12},
        )
        maximum = ({"PASS": 1, "2S": 11, "4H": 6, "3NT": 6},) * 2
        boards = (self.board,) * 2
        auction = (AuctionEntry(Seat.NORTH, Bid(2, Denomination.HEARTS)), AuctionEntry(Seat.EAST, p))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   side_effect=((boards, minimum), (boards, maximum))) as sample, \
             patch("bridge_sim.model_assistant._score_call_ns",
                   side_effect=lambda *args: args[1][str(args[0])]), \
             patch("bridge_sim.model_assistant.calculate_par_result",
                   return_value=SimpleNamespace(score_ns=0)), \
             patch("bridge_sim.model_assistant.calculate_imps", side_effect=lambda value: value):
            result = rate_preempt_response(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, partscores=(p, s), games=(h, nt),
                preferred_games=(h,), partner_hcp_range=(7, 10), n=2, seed=7,
            )
        self.assertEqual(result, (True, True, h, s))
        self.assertEqual(
            [call.kwargs["opposite_hcp_range"] for call in sample.call_args_list],
            [(7, 7), (10, 10)],
        )

    def test_preempt_wide_range_uses_strength_halves(self) -> None:
        p, h = PassCall.PASS, Bid(4, Denomination.HEARTS)
        auction = (AuctionEntry(Seat.NORTH, Bid(2, Denomination.HEARTS)), AuctionEntry(Seat.EAST, p))
        tables = tuple({"PASS": score, "4H": 25} for score in (40, 10, 30, 20))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((self.board,) * 4, tables)) as sample, \
             patch("bridge_sim.model_assistant._score_call_ns",
                   side_effect=lambda *args: args[1][str(args[0])]), \
             patch("bridge_sim.model_assistant.calculate_par_result",
                   return_value=SimpleNamespace(score_ns=0)), \
             patch("bridge_sim.model_assistant.calculate_imps", side_effect=lambda value: value):
            result = rate_preempt_response(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, partscores=(p,), games=(h,),
                preferred_games=(h,), partner_hcp_range=(0, 11), n=4, seed=7,
            )
        self.assertEqual(result, (True, True, h, p))
        self.assertEqual(sample.call_count, 1)
        self.assertIsNone(sample.call_args.kwargs["opposite_hcp_range"])

    def test_preempt_maximum_ranks_actual_hand_against_public_three_notrump_scores(self) -> None:
        auction = (
            AuctionEntry(Seat.NORTH, Bid(2, Denomination.HEARTS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(2, Denomination.NOTRUMP)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        for actual, expected in ((35, True), (10, False), (20, False)):
            with self.subTest(actual=actual):
                samples = (
                    ((self.board,) * 3, (10, 30, 20)),
                    ((self.board,) * 3, (actual,) * 3),
                )
                def score(call, table, *args):
                    self.assertEqual(call, Bid(3, Denomination.NOTRUMP))
                    self.assertIs(args[1], Seat.NORTH)
                    return table

                with patch("bridge_sim.model_assistant._sample_auction_boards",
                           side_effect=samples) as sample, \
                     patch("bridge_sim.model_assistant._score_call_ns", side_effect=score):
                    maximum = rate_preempt_maximum(
                        perspective=Seat.NORTH, hand=self.board.hands[Seat.NORTH], auction=auction,
                        partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                        vulnerability=Vulnerability.NONE, n=3, seed=7,
                    )
                self.assertEqual(maximum, expected)
                self.assertEqual(
                    [call.kwargs["hand"] for call in sample.call_args_list],
                    [None, self.board.hands[Seat.NORTH]],
                )

        script = generate_dealer_script(
            perspective=Seat.NORTH, hand=None, auction=auction,
            partner_system=ROOT / "systems/six-card-preempts.toml",
            opponent_system=PASSOUT_SYSTEM, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        )
        self.assertNotIn("predeal ", script)
        self.assertIn("// north 2H:", script)
        self.assertIn("hearts(north)", script)

    def test_two_level_preempt_simulations_are_wired_into_both_entry_points(self) -> None:
        from bridge_sim.auction import run_auction
        from bridge_sim.model_assistant import CallRating
        from bridge_sim.systems import (
            BiddingModule, BiddingRule, CompositeBiddingSystem, RuleCondition, load_module,
        )

        p, opening_bid, game = PassCall.PASS, Bid(2, Denomination.DIAMONDS), Bid(5, Denomination.DIAMONDS)
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(no_contract_bid=True), (opening_bid,)),
        ))
        responses = load_module(ROOT / "systems/modules/responding-to-two-level-preempts.toml")
        system = CompositeBiddingSystem("test", "1", "test", (opening, responses), p)
        opponents = CompositeBiddingSystem("pass", "1", "pass", (), p)
        board = replace(self.board, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE)
        ratings = (CallRating(game, 1),)

        def rate_candidates(**kwargs):
            return tuple(CallRating(call, int(call == game)) for call in kwargs["candidates"])

        with patch("bridge_sim.model_assistant.rate_preempt_response",
                   return_value=(False, False, game, p)) as responder, \
             patch("bridge_sim.model_assistant.rate_preempt_maximum",
                   return_value=False) as opener, \
             patch("bridge_sim.model_assistant.rate_candidate_calls", side_effect=rate_candidates):
            auction = run_auction(
                board, system, opponents, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                simulation_n=1, simulation_seed=7,
            )
        self.assertEqual(auction.entries[2].call, Bid(2, Denomination.NOTRUMP))
        self.assertEqual(auction.entries[6].call, game)
        self.assertEqual(responder.call_args.kwargs["hand"], board.hands[Seat.SOUTH])
        self.assertEqual(opener.call_args.kwargs["hand"], board.hands[Seat.NORTH])
        self.assertNotIn("unconstrained_entries", responder.call_args.kwargs)

        initial_auction = (
            AuctionEntry(Seat.NORTH, opening_bid), AuctionEntry(Seat.EAST, p),
        )
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((board,), ({},))), \
             patch("bridge_sim.model_assistant._rate_calls", return_value=ratings), \
             patch("bridge_sim.model_assistant.rate_preempt_response",
                   return_value=(False, False, game, p)) as responder, \
             patch("bridge_sim.model_assistant.rate_preempt_maximum",
                   return_value=False) as opener:
            response = run_model_assistant(
                perspective=Seat.SOUTH, hand=board.hands[Seat.SOUTH], auction=initial_auction,
                partner_system=system, opponent_system=opponents, dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, n=1, seed=7,
            )
            reply = run_model_assistant(
                perspective=Seat.NORTH, hand=board.hands[Seat.NORTH],
                auction=(*initial_auction, AuctionEntry(Seat.SOUTH, Bid(2, Denomination.NOTRUMP)),
                         AuctionEntry(Seat.WEST, p)),
                partner_system=system, opponent_system=opponents, dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, n=1, seed=7,
            )
        self.assertEqual(response.system_call, Bid(2, Denomination.NOTRUMP))
        self.assertIsNotNone(reply.system_call)
        self.assertEqual(responder.call_args.kwargs["hand"], board.hands[Seat.SOUTH])
        self.assertEqual(opener.call_args.kwargs["hand"], board.hands[Seat.NORTH])

    def _run(
        self,
        provider: FakeDealerProvider,
        solver: FakeDDS,
        *,
        n: int = DEFAULT_N,
        advanced: bool = False,
    ) -> ModelAssistantResult:
        return run_model_assistant(
            perspective=self.board.dealer,
            hand=self.hand,
            auction=(),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=PASSOUT_SYSTEM,
            dealer=self.board.dealer,
            vulnerability=self.board.vulnerability,
            n=n,
            seed=20261127,
            advanced=advanced,
            dealer_provider=provider,
            dds_solver=solver,
        )

    def test_partial_dealer_sample_raises_specific_error_before_solving(self) -> None:
        solver = FakeDDS()
        with self.assertRaisesRegex(InsufficientDealsGeneratedError, "produced 1 boards"):
            self._run(FakeDealerProvider((self.board,)), solver, n=2)
        self.assertEqual(solver.call_count, 0)

    def test_defaults_to_64_and_solves_all_boards_in_one_batch(self) -> None:
        provider = FakeDealerProvider((self.board,) * DEFAULT_N)
        solver = FakeDDS()

        result = self._run(provider, solver)

        self.assertIn(f"produce {DEFAULT_N}", provider.script or "")
        self.assertIn(
            f"generate {QUICK_GENERATE_LIMIT}",
            provider.script or "",
        )
        self.assertEqual(provider.seed, 20261127)
        self.assertEqual(len(result.boards), DEFAULT_N)
        self.assertEqual(len(result.trick_tables), DEFAULT_N)
        self.assertEqual(solver.call_count, 1)
        self.assertEqual(solver.boards, result.boards)
        self.assertFalse(result.out_of_book)
        self.assertEqual(result.system_call, PassCall.PASS)
        self.assertEqual(result.recommended_call, PassCall.PASS)

    def test_no_generated_deals_warns_and_recommends_pass(self) -> None:
        with self.assertWarnsRegex(RuntimeWarning, "incompatible"):
            result = self._run(FakeDealerProvider(()), FakeDDS(), n=1)

        self.assertEqual(result.boards, ())
        self.assertEqual(result.system_call, PassCall.PASS)
        self.assertEqual(result.recommended_call, PassCall.PASS)
        self.assertEqual(tuple(rating.call for rating in result.ratings), (PassCall.PASS,))

    def test_advanced_flag_keeps_basic_ratings_when_in_book(self) -> None:
        provider = FakeDealerProvider((self.board,))
        result = self._run(provider, FakeDDS(), n=1, advanced=True)

        self.assertFalse(result.out_of_book)
        self.assertEqual(len(provider.calls), 1)

    def test_advanced_candidates_include_cheapest_strains_and_game_bids(self) -> None:
        legal_calls = frozenset(
            {
                PassCall.PASS,
                *(
                    Bid(level, denomination)
                    for level in range(1, 8)
                    for denomination in Denomination
                ),
            }
        )

        self.assertEqual(
            _advanced_candidate_calls(legal_calls),
            (
                Bid(1, Denomination.CLUBS),
                Bid(1, Denomination.DIAMONDS),
                Bid(1, Denomination.HEARTS),
                Bid(1, Denomination.SPADES),
                Bid(1, Denomination.NOTRUMP),
                Bid(3, Denomination.NOTRUMP),
                Bid(4, Denomination.HEARTS),
                Bid(4, Denomination.SPADES),
                Bid(5, Denomination.CLUBS),
                Bid(5, Denomination.DIAMONDS),
            ),
        )

    def test_advanced_candidates_include_legal_doubles_and_deduplicate_overlap(
        self,
    ) -> None:
        game_bids = (
            Bid(3, Denomination.NOTRUMP),
            Bid(4, Denomination.HEARTS),
            Bid(4, Denomination.SPADES),
            Bid(5, Denomination.CLUBS),
            Bid(5, Denomination.DIAMONDS),
        )
        legal_calls = frozenset(
            {PassCall.PASS, DoubleCall.DOUBLE, RedoubleCall.REDOUBLE, *game_bids}
        )

        self.assertEqual(
            _advanced_candidate_calls(legal_calls),
            (
                DoubleCall.DOUBLE,
                RedoubleCall.REDOUBLE,
                *game_bids,
            ),
        )

    def test_uses_requested_sample_size_in_generated_script(self) -> None:
        provider = FakeDealerProvider((self.board,) * 3)
        solver = FakeDDS()

        result = self._run(provider, solver, n=3)

        self.assertIn("produce 3", provider.script or "")
        self.assertEqual(len(result.boards), 3)

    def test_rates_only_configured_candidate_calls(self) -> None:
        candidates = (
            PassCall.PASS,
            Bid(1, Denomination.CLUBS),
        )
        provider = FakeDealerProvider((self.board,))

        ratings = rate_candidate_calls(
            perspective=self.board.dealer,
            hand=self.hand,
            auction=(),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=PASSOUT_SYSTEM,
            dealer=self.board.dealer,
            vulnerability=self.board.vulnerability,
            candidates=candidates,
            n=1,
            seed=20261127,
            dealer_provider=provider,
            dds_solver=FakeDDS(),
        )

        self.assertEqual(tuple(rating.call for rating in ratings), candidates)
        self.assertIn("produce 1", provider.script or "")

    def test_hypothetical_contract_can_be_scored_after_it_is_blocked(self) -> None:
        board = self.preempt_board((2, 3, 4, 4))
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.SPADES)),
            AuctionEntry(Seat.EAST, Bid(2, Denomination.HEARTS)),
            AuctionEntry(Seat.SOUTH, Bid(3, Denomination.SPADES)),
        )
        candidates = (Bid(3, Denomination.HEARTS), Bid(4, Denomination.HEARTS))
        table = {suit: {seat: 0 for seat in Seat} for suit in Denomination}
        table[Denomination.HEARTS][Seat.EAST] = 9

        def rate(*, hypothetical: bool) -> tuple[CallRating, ...]:
            return rate_candidate_calls(
                perspective=Seat.WEST,
                hand=board.hands[Seat.WEST],
                auction=auction,
                partner_system=PASSOUT_SYSTEM,
                opponent_system=PASSOUT_SYSTEM,
                dealer=board.dealer,
                vulnerability=board.vulnerability,
                candidates=candidates,
                n=1,
                seed=20261127,
                dealer_provider=FakeDealerProvider((board,)),
                dds_solver=FakeDDS(table=table),
                unconstrained_entries=(0, 1, 2),
                allow_hypothetical_contracts=hypothetical,
            )

        with self.assertRaisesRegex(ValueError, "Cannot simulate illegal call"):
            rate(hypothetical=False)
        partscore, game = rate(hypothetical=True)
        self.assertEqual((partscore.call, game.call), candidates)
        self.assertGreater(partscore.expected_imps, game.expected_imps)

    def test_pass_is_not_automatically_doubled_when_double_is_a_candidate(self) -> None:
        board = self.preempt_board((2, 3, 4, 4))
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.HEARTS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(2, Denomination.HEARTS)),
            AuctionEntry(Seat.WEST, Bid(3, Denomination.SPADES)),
        )
        table = {suit: {seat: 0 for seat in Seat} for suit in Denomination}
        table[Denomination.SPADES][Seat.WEST] = 8
        with patch(
            "bridge_sim.model_assistant._sample_auction_boards",
            return_value=((board,), (table,)),
        ):
            ratings = rate_candidate_calls(
                perspective=Seat.NORTH,
                hand=board.hands[Seat.NORTH],
                auction=auction,
                partner_system=PASSOUT_SYSTEM,
                opponent_system=PASSOUT_SYSTEM,
                dealer=board.dealer,
                vulnerability=board.vulnerability,
                candidates=(PassCall.PASS, DoubleCall.DOUBLE),
                n=1,
                seed=20261127,
            )
        scores = {rating.call: rating.expected_imps for rating in ratings}
        self.assertGreater(scores[DoubleCall.DOUBLE], scores[PassCall.PASS])

    def test_candidate_pass_score_matches_displayed_score(self) -> None:
        from bridge_sim.model_assistant import CallRating

        board = self.preempt_board((2, 3, 4, 4))
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.HEARTS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(2, Denomination.HEARTS)),
            AuctionEntry(Seat.WEST, Bid(3, Denomination.SPADES)),
        )

        def candidate_ratings(**kwargs):
            return tuple(CallRating(candidate, 0) for candidate in kwargs["candidates"])

        with patch(
            "bridge_sim.model_assistant._sample_auction_boards",
            return_value=((board,), ({},)),
        ), patch(
            "bridge_sim.model_assistant.rate_candidate_calls", side_effect=candidate_ratings,
        ), patch(
            "bridge_sim.model_assistant._rate_calls", return_value=(CallRating(PassCall.PASS, 0),),
        ) as displayed_ratings:
            run_model_assistant(
                perspective=Seat.NORTH, hand=board.hands[Seat.NORTH], auction=auction,
                partner_system=ROOT / "systems/dutch-doubleton.toml",
                opponent_system=PASSOUT_SYSTEM, dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, n=1, seed=7,
            )
        self.assertTrue(displayed_ratings.call_args.kwargs["pass_actual_multiplier"])

    def test_advanced_mode_uses_partner_basic_rating_for_non_pass_calls(self) -> None:
        system_config = """\
schema_version = 2
id = "test-one-no-trump"
version = "1.0.0"
name = "Test 1NT system"
out_of_book = "when_no_rule_matches"

[rule]
id = "open-1nt"
call = "1NT"
min_hcp = 7
max_hcp = 7
balanced_shapes = ["4333"]
"""
        table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        table[Denomination.NOTRUMP][Seat.EAST] = 6
        seed = 20261127

        with TemporaryDirectory() as directory:
            system_path = Path(directory) / "system.toml"
            system_path.write_text(system_config, encoding="utf-8")
            provider = FakeDealerProvider((self.board,) * 2)
            solver = FakeDDS(table=table)
            result = run_model_assistant(
                perspective=Seat.WEST,
                hand=self.board.hands[Seat.WEST],
                auction=(),
                partner_system=system_path,
                opponent_system=system_path,
                dealer=Seat.WEST,
                vulnerability=self.board.vulnerability,
                n=2,
                seed=seed,
                advanced=True,
                dealer_provider=provider,
                dds_solver=solver,
            )
            basic_result = run_model_assistant(
                perspective=Seat.WEST,
                hand=self.board.hands[Seat.WEST],
                auction=(),
                partner_system=system_path,
                opponent_system=system_path,
                dealer=Seat.WEST,
                vulnerability=self.board.vulnerability,
                n=2,
                seed=seed,
                dealer_provider=FakeDealerProvider((self.board,) * 2),
                dds_solver=FakeDDS(table=table),
            )
            partner_result = run_model_assistant(
                perspective=Seat.EAST,
                hand=self.board.hands[Seat.EAST],
                auction=(
                    AuctionEntry(Seat.WEST, Bid(1, Denomination.CLUBS)),
                    AuctionEntry(Seat.NORTH, PassCall.PASS),
                ),
                partner_system=system_path,
                opponent_system=system_path,
                dealer=Seat.WEST,
                vulnerability=self.board.vulnerability,
                n=2,
                seed=seed + 1,
                dealer_provider=FakeDealerProvider((self.board,) * 2),
                dds_solver=FakeDDS(table=table),
                unconstrained_entries=(0, 1),
            )

        self.assertTrue(result.out_of_book)
        self.assertEqual(
            partner_result.recommended_call,
            Bid(1, Denomination.NOTRUMP),
        )
        advanced_rating = next(
            rating
            for rating in result.ratings
            if rating.call == Bid(1, Denomination.CLUBS)
        )
        partner_rating = next(
            rating
            for rating in partner_result.ratings
            if rating.call == partner_result.recommended_call
        )
        self.assertEqual(
            advanced_rating.expected_imps,
            partner_rating.expected_imps,
        )
        self.assertLess(partner_rating.expected_imps, 0)
        self.assertNotEqual(
            advanced_rating.expected_imps,
            next(
                rating.expected_imps
                for rating in basic_result.ratings
                if rating.call == Bid(1, Denomination.CLUBS)
            ),
        )
        self.assertEqual(
            next(
                rating.expected_imps
                for rating in result.ratings
                if rating.call is PassCall.PASS
            ),
            next(
                rating.expected_imps
                for rating in basic_result.ratings
                if rating.call is PassCall.PASS
            ),
        )
        self.assertEqual(
            next(
                rating.expected_imps
                for rating in result.ratings
                if rating.call == Bid(2, Denomination.CLUBS)
            ),
            next(
                rating.expected_imps
                for rating in basic_result.ratings
                if rating.call == Bid(2, Denomination.CLUBS)
            ),
        )
        candidate_count = len(
            _advanced_candidate_calls(
                frozenset(rating.call for rating in result.ratings)
            )
        )
        self.assertEqual(
            len(provider.calls),
            2 + candidate_count,
        )
        self.assertEqual(
            len({call_seed for _, call_seed in provider.calls}),
            2 + candidate_count,
        )
        self.assertEqual(solver.call_count, 1 + candidate_count)
        self.assertIn("produce 2", provider.calls[0][0])
        self.assertIn("produce 1", provider.calls[1][0])

    def test_fails_if_dealer_cannot_produce_requested_sample_size(self) -> None:
        provider = FakeDealerProvider((self.board,))
        solver = FakeDDS()

        with self.assertRaisesRegex(RuntimeError, "requested exactly 2"):
            self._run(provider, solver, n=2)

        self.assertIsNone(solver.boards)

    def test_fails_if_dds_returns_the_wrong_number_of_tables(self) -> None:
        provider = FakeDealerProvider((self.board,) * 2)
        solver = FakeDDS(table_count=1)

        with self.assertRaisesRegex(RuntimeError, "returned 1 trick tables"):
            self._run(provider, solver, n=2)

    def test_out_of_book_recommendation_uses_ratings_and_fixed_seed(self) -> None:
        perspective = next(
            seat
            for seat in Seat
            if not (
                15 <= self.board.hands[seat].hcp <= 17
                and self.board.hands[seat].profile.canonical_shape
                in {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)}
            )
        )
        board = PBNBoard(
            self.board.board_number,
            perspective,
            self.board.vulnerability,
            self.board.hands,
            self.board.seed,
            self.board.tags,
        )
        table = {
            denomination: {
                seat: 13 if seat is perspective else 0
                for seat in Seat
            }
            for denomination in Denomination
        }
        provider = FakeDealerProvider((board,) * 2)
        solver = FakeDDS(table=table)
        system_config = """\
schema_version = 2
id = "partial-one-no-trump"
version = "1.0.0"
name = "Partial 1NT system"
out_of_book = "when_no_rule_matches"

[rule]
id = "open-1nt"
call = "1NT"
min_hcp = 15
max_hcp = 17
balanced_shapes = ["4333", "4432", "5332"]
"""

        with TemporaryDirectory() as directory:
            system_path = Path(directory) / "system.toml"
            system_path.write_text(system_config, encoding="utf-8")
            result = run_model_assistant(
                perspective=perspective,
                hand=board.hands[perspective],
                auction=(),
                partner_system=system_path,
                opponent_system=system_path,
                dealer=perspective,
                vulnerability=board.vulnerability,
                n=2,
                seed=20261127,
                dealer_provider=provider,
                dds_solver=solver,
            )

        self.assertTrue(result.out_of_book)
        self.assertIsNone(result.system_call)
        self.assertEqual(provider.seed, 20261127)
        self.assertEqual(
            result.recommended_call,
            Bid(7, Denomination.HEARTS),
        )
        self.assertEqual(
            result.recommended_call,
            max(result.ratings, key=lambda rating: rating.expected_imps).call,
        )
        pass_rating = next(
            rating for rating in result.ratings if rating.call is PassCall.PASS
        )
        self.assertIn("TODO", pass_rating.note or "")
        payload = json.loads(_result_as_json(result, 20261127))
        self.assertEqual(payload["system_status"], "out_of_book")
        self.assertEqual(payload["recommended_call"], "7H")
        self.assertEqual(payload["sample_size"], 2)
        self.assertEqual(len(payload["call_ratings"]), len(result.ratings))

    def test_down_contract_is_assumed_doubled_and_pass_keeps_that_score(self) -> None:
        table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        table[Denomination.CLUBS][Seat.NORTH] = 5
        contract = Contract(1, Denomination.CLUBS, Seat.NORTH)

        self.assertEqual(
            _score_call_ns(
                Bid(1, Denomination.CLUBS),
                table,
                Vulnerability.NONE,
                Seat.NORTH,
                None,
            ),
            -300,
        )
        self.assertEqual(
            _score_call_ns(
                PassCall.PASS,
                table,
                Vulnerability.NONE,
                Seat.EAST,
                contract,
            ),
            -300,
        )
        self.assertEqual(
            _score_call_ns(
                DoubleCall.DOUBLE,
                table,
                Vulnerability.NONE,
                Seat.EAST,
                contract,
            ),
            -300,
        )
        self.assertEqual(
            _score_call_ns(
                RedoubleCall.REDOUBLE,
                table,
                Vulnerability.NONE,
                Seat.EAST,
                Contract(1, Denomination.CLUBS, Seat.NORTH, multiplier=2),
            ),
            -600,
        )
        self.assertEqual(
            _score_call_ns(
                PassCall.PASS,
                table,
                Vulnerability.NONE,
                Seat.NORTH,
                None,
            ),
            0,
        )
        making_table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        making_table[Denomination.CLUBS][Seat.NORTH] = 8
        self.assertEqual(
            _score_call_ns(
                Bid(1, Denomination.CLUBS),
                making_table,
                Vulnerability.NONE,
                Seat.NORTH,
                None,
            ),
            90,
        )

    def test_candidate_contract_uses_partners_first_bid_as_declarer(self) -> None:
        table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        table[Denomination.HEARTS][Seat.NORTH] = 5
        table[Denomination.HEARTS][Seat.SOUTH] = 10
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(3, Denomination.HEARTS)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )

        score = _score_call_ns(
            Bid(4, Denomination.HEARTS),
            table,
            Vulnerability.NONE,
            Seat.NORTH,
            None,
            auction,
        )

        self.assertEqual(score, 420)


if __name__ == "__main__":
    unittest.main()
