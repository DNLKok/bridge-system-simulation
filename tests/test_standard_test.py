import json
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weasyprint import HTML

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.dds import TablesPBN4Solver
from bridge_sim.feasibility import InfeasibleConstraintsError
from bridge_sim.deals import CardHand, DealerProvider, PBNBoard, Vulnerability, parse_pbn
from bridge_sim.model import (
    AuctionEntry,
    AuctionResult,
    Bid,
    Call,
    Contract,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.standard_test import (
    BoardAuction,
    _OpeningStatistics,
    _AuctionCheckpoint,
    _ReportStatistic,
    _ReportScoreSummary,
    _HandTypeStatistic,
    _board_html,
    _build_report_statistics,
    _auction_headers,
    _auction_prefix_tag,
    _auction_rows,
    _calculate_report_statistics,
    _calculate_report_score_summary,
    _hand_type,
    _hand_type_statistics,
    _team_board_imps,
    _conditional_dealer_conditions,
    _conditional_dealer_script,
    _conditional_prefix_for_dealer,
    _double_dummy_table_html,
    _generate_conditional_deals,
    _first_seat_opening_system,
    _load_report_deals,
    _matches_prefix_without_simulation,
    _matches_prefix_without_simulation,
    _render_pdf,
    _report_html,
    _report_opening_statistics,
    _output_filename,
    _opening_hcp_threshold,
    _run_standard_test,
    _run_board_auctions,
    _run_conditional_auctions,
    _sample_opening_statistics,
    _standard_rotation,
    _validate_auction_prefix,
    _write_report_deals,
    _write_default_passes,
    _write_forcing_passes,
    load_settings,
    main,
    summarize_auction_prefixes,
    _parse_auction_prefix,
)
from bridge_sim.systems import (
    AuctionStateGenerator,
    BiddingModule,
    BiddingRule,
    CompositeBiddingSystem,
    DecisionContext,
    DefaultPassReason,
    RuleCondition,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "simulation" / "standard-test.toml"
DUTCH_DOUBLETON = ROOT / "systems" / "dutch-doubleton.toml"
CONDITIONAL_CONFIG = ROOT / "simulation" / "conditional-test.toml"
CONDITIONAL_ALTERNATIVES_CONFIG = ROOT / "simulation" / "2-1-gf-1d-report.toml"
OPENING_STATS = (
    _OpeningStatistics(45.0, 1.25, 11.5),
    _OpeningStatistics(40.0, 1.0, ">15"),
)


def _statistics_board(board_number: int) -> PBNBoard:
    shapes = {
        Seat.NORTH: (5, 4, 2, 2),
        Seat.EAST: (2, 3, 4, 4),
        Seat.SOUTH: (4, 4, 3, 2),
        Seat.WEST: (2, 2, 4, 5),
    }
    ranks = "AKQJT98765432"
    suit_cards = {seat: ["", "", "", ""] for seat in Seat}
    for suit_index in range(4):
        rank_offset = 0
        for seat in (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST):
            suit_length = shapes[seat][suit_index]
            suit_cards[seat][suit_index] = ranks[
                rank_offset : rank_offset + suit_length
            ]
            rank_offset += suit_length

    return PBNBoard(
        board_number=board_number,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
        hands={
            seat: CardHand(
                (
                    suit_cards[seat][0],
                    suit_cards[seat][1],
                    suit_cards[seat][2],
                    suit_cards[seat][3],
                )
            )
            for seat in Seat
        },
    )


class StandardTestReportTests(unittest.TestCase):
    def test_dealer_replays_diamond_preference_before_game_jump(self) -> None:
        system = load_system(DUTCH_DOUBLETON)
        auction = _parse_auction_prefix([
            "S:PASS", "W:PASS", "N:1D", "E:PASS",
            "S:2D", "W:PASS", "N:2H", "E:PASS",
        ])
        preference = Bid(3, Denomination.DIAMONDS)
        game = Bid(5, Denomination.DIAMONDS)
        context = DecisionContext(
            HandProfile(0, (4, 3, 3, 3)),
            auction,
            frozenset({PassCall.PASS, preference, game, Bid(3, Denomination.NOTRUMP),
                       Bid(4, Denomination.HEARTS), Bid(4, Denomination.SPADES)}),
            Seat.SOUTH,
            Seat.SOUTH,
            Vulnerability.NONE,
        )
        self.assertTrue(system.dealer_call_condition(context, preference).selects_call)
        self.assertTrue(system.dealer_call_condition(context, game).selects_call)

    def test_uncontested_dutch_doubleton_keeps_quiet_bidding(self) -> None:
        system = load_system(DUTCH_DOUBLETON)
        quiet = replace(system, uncontested_only=True)
        for prefix, hcp, shape, expected in (
            ([], 14, (4, 3, 3, 3), Bid(1, Denomination.CLUBS)),
            (["W:1NT", "N:PASS"], 3, (5, 3, 3, 2), Bid(2, Denomination.HEARTS)),
        ):
            with self.subTest(prefix=prefix):
                auction = _parse_auction_prefix(prefix) if prefix else ()
                context = DecisionContext(
                    HandProfile(hcp, shape),
                    auction,
                    frozenset({PassCall.PASS, expected}),
                    Seat.EAST,
                    auction[0].seat if auction else Seat.EAST,
                    Vulnerability.NONE,
                )
                self.assertEqual(system.choose_call(context), expected)
                self.assertEqual(quiet.choose_call(context), expected)

    def test_uncontested_dutch_doubleton_passes_after_opposing_nonpass(self) -> None:
        quiet = replace(load_system(DUTCH_DOUBLETON), uncontested_only=True)
        for prefix in (
            ["N:1C"],
            ["W:1C", "N:1D"],
            ["W:1C", "N:DOUBLE"],
            ["N:1C", "E:PASS", "S:PASS", "W:DOUBLE", "N:REDOUBLE"],
        ):
            with self.subTest(prefix=prefix):
                auction = _parse_auction_prefix(prefix)
                bid = Bid(2, Denomination.SPADES)
                context = DecisionContext(
                    HandProfile(14, (5, 4, 3, 1)),
                    auction,
                    frozenset({PassCall.PASS, bid}),
                    Seat.EAST,
                    auction[0].seat,
                    Vulnerability.NONE,
                    one_round_forcing=True,
                )
                self.assertIs(quiet.choose_call(context), PassCall.PASS)
                state = AuctionStateGenerator(quiet.modules, fallback=quiet.fallback)
                self.assertIs(quiet.choose_call_with_state(context, state), PassCall.PASS)
                condition = quiet.dealer_call_condition(context, PassCall.PASS)
                self.assertTrue(condition.selects_call)
                self.assertFalse(condition.expressions)
                with self.assertRaises(ValueError):
                    quiet.dealer_call_condition(context, bid)

    def test_double_dummy_rows_group_partnerships(self) -> None:
        values = {Seat.NORTH: 1, Seat.SOUTH: 2, Seat.EAST: 3, Seat.WEST: 4}
        trick_table = {
            denomination: values for denomination in Denomination
        }
        html = _double_dummy_table_html(trick_table)
        expected_rows = "".join(
            f'<tr><th scope="row">{seat.value}</th>'
            + f"<td>{values[seat]}</td>" * len(Denomination)
            + "</tr>"
            for seat in (Seat.NORTH, Seat.SOUTH, Seat.EAST, Seat.WEST)
        )
        self.assertIn(f"<tbody>{expected_rows}</tbody>", html)

    def test_predealt_report_reuses_and_archives_exact_deals(self) -> None:
        board = _statistics_board(1)
        settings = replace(
            load_settings(CONFIG),
            deal_count=1,
            seed=12345,
            north_south_system=ROOT / "systems/always-pass.toml",
            north_south_abbreviation="AP",
            east_west_system=ROOT / "systems/always-pass.toml",
            east_west_abbreviation="AP",
        )
        trick_table = {
            denomination: {seat: 7 for seat in Seat}
            for denomination in Denomination
        }

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(settings, output_directory=Path(directory))
            output = Path(directory) / "report.pdf"
            with (
                patch("bridge_sim.standard_test.DealerProvider") as dealer_provider,
                patch(
                    "bridge_sim.standard_test._sample_opening_statistics",
                    return_value=OPENING_STATS,
                ),
                patch(
                    "bridge_sim.standard_test._calculate_report_trick_tables",
                    return_value={board.board_number: trick_table},
                ),
                patch(
                    "bridge_sim.standard_test._calculate_report_statistics",
                    return_value=(),
                ),
                patch("bridge_sim.standard_test._render_pdf"),
            ):
                _run_standard_test(
                    settings,
                    output=output,
                    predealt_boards=(board,),
                )
                cached_output = Path(directory) / "cached-report.pdf"
                _run_standard_test(settings, output=cached_output)

            dealer_provider.assert_not_called()
            archived, = _load_report_deals(output.with_suffix(".pbn"))
            self.assertEqual(archived.hands, board.hands)
            self.assertEqual(archived.dealer, board.dealer)
            self.assertEqual(archived.vulnerability, board.vulnerability)
            self.assertEqual(archived.seed, settings.seed)
            self.assertEqual(archived.tags["BridgeSimRunSeed"], str(settings.seed))
            cached, = _load_report_deals(cached_output.with_suffix(".pbn"))
            self.assertEqual(cached.hands, board.hands)
            default_passes = json.loads(output.with_suffix(".default-passes.json").read_text())
            self.assertTrue(default_passes["complete"])
            self.assertEqual(len(default_passes["passes"]), 8)

    def test_resume_reuses_saved_auction_after_next_board_fails(self) -> None:
        boards = (_statistics_board(1), _statistics_board(2))
        always_pass = ROOT / "systems/always-pass.toml"
        settings = replace(
            load_settings(CONFIG), deal_count=2, seed=12345,
            north_south_system=always_pass, east_west_system=always_pass,
            pass_unresolved_forcing=True, bidding_workers=1,
        )
        entries = _parse_auction_prefix([
            "N:1H", "E:DOUBLE", "S:PASS", "W:PASS", "N:PASS",
        ])
        first_auction = AuctionResult(entries, Contract(1, Denomination.HEARTS, Seat.NORTH, 2))
        trick_table = {denomination: {seat: 7 for seat in Seat} for denomination in Denomination}

        def interrupt(board, *args, on_unresolved_forcing_pass, **kwargs):
            if board.board_number == 2:
                raise RuntimeError("interrupted on board 2")
            on_unresolved_forcing_pass(2)
            return first_auction

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(settings, output_directory=Path(directory))
            output = Path(directory) / "report.pdf"
            with patch("bridge_sim.standard_test.run_auction", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted on board 2"):
                    _run_standard_test(settings, output=output, predealt_boards=boards)
            self.assertFalse(output.with_suffix(".pbn").exists())
            with self.assertRaisesRegex(ValueError, "settings do not match"):
                _run_standard_test(replace(settings, seed=54321), output=output, resume=True)
            with (
                patch("bridge_sim.standard_test.DealerProvider") as dealer,
                patch("bridge_sim.standard_test.run_auction", wraps=run_auction) as bid_board,
                patch("bridge_sim.standard_test._sample_opening_statistics", return_value=OPENING_STATS),
                patch(
                    "bridge_sim.standard_test._calculate_report_trick_tables",
                    return_value={1: trick_table, 2: trick_table},
                ) as scoring,
                patch("bridge_sim.standard_test._render_pdf"),
            ):
                _run_standard_test(settings, output=output, resume=True)
                dealer.assert_not_called()
                self.assertEqual(bid_board.call_count, 2)
                self.assertTrue(all(call.args[0].board_number == 2 for call in bid_board.call_args_list))
                results = scoring.call_args.args[0]
                self.assertEqual(results[0].auction, first_auction)
                self.assertEqual(results[0].unresolved_forcing_passes, (2,))
                self.assertEqual(results[0].second_auction, first_auction)
                self.assertEqual(results[0].second_unresolved_forcing_passes, (2,))
                self.assertIsNone(results[1].auction.contract)
                bid_board.reset_mock()
                _run_standard_test(settings, output=output, resume=True)
                bid_board.assert_not_called()
                self.assertIsNone(scoring.call_args.args[0][1].auction.contract)
            self.assertEqual(
                [board.hands for board in _load_report_deals(output.with_suffix(".pbn"))],
                [board.hands for board in boards],
            )

    def test_conditional_resume_skips_saved_board_and_rejects_its_deal_as_duplicate(self) -> None:
        always_pass = ROOT / "systems/always-pass.toml"
        settings = replace(
            load_settings(CONFIG), deal_count=2, seed=12345,
            north_south_system=always_pass, east_west_system=always_pass,
            auction_prefix=_parse_auction_prefix(["N:PASS"]),
            bidding_workers=1,
        )
        first = _statistics_board(1)
        other_hands = {seat: first.hands[seat.next] for seat in Seat}
        trick_table = {denomination: {seat: 7 for seat in Seat} for denomination in Denomination}

        def generate_first(_provider, _dealer, _vulnerability, _conditions, seed):
            if seed != settings.seed:
                raise RuntimeError("interrupted during generation")
            return (replace(first, seed=seed),)

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(settings, output_directory=Path(directory))
            output = Path(directory) / "conditional.pdf"
            with patch("bridge_sim.standard_test._generate_conditional_deals", side_effect=generate_first):
                with self.assertRaisesRegex(RuntimeError, "interrupted during generation"):
                    _run_standard_test(settings, output=output)
            generated_seeds: list[int] = []

            def generate_remaining(_provider, _dealer, _vulnerability, _conditions, seed):
                generated_seeds.append(seed)
                hands = first.hands if len(generated_seeds) == 1 else other_hands
                return (replace(first, seed=seed, hands=hands),)

            with (
                patch(
                    "bridge_sim.standard_test._generate_conditional_deals",
                    side_effect=generate_remaining,
                ),
                patch("bridge_sim.standard_test.run_auction", wraps=run_auction) as bid_board,
                patch("bridge_sim.standard_test._sample_opening_statistics", return_value=OPENING_STATS),
                patch(
                    "bridge_sim.standard_test._calculate_report_trick_tables",
                    return_value={1: trick_table, 2: trick_table},
                ),
                patch("bridge_sim.standard_test._render_pdf"),
            ):
                _run_standard_test(settings, output=output, resume=True)
                self.assertEqual(bid_board.call_count, 2)
                self.assertTrue(all(call.args[0].board_number == 2 for call in bid_board.call_args_list))
            self.assertEqual(len(generated_seeds), 2)
            self.assertGreater(generated_seeds[0], settings.seed)
            saved_first, saved_second = _load_report_deals(output.with_suffix(".pbn"))
            self.assertEqual(saved_first.seed, settings.seed)
            self.assertEqual(saved_first.hands, first.hands)
            self.assertEqual(saved_second.seed, generated_seeds[-1])
            self.assertEqual(saved_second.hands, other_hands)

    def test_board_auction_progress_is_reported_to_stderr(self) -> None:
        settings = replace(load_settings(CONFIG), deal_count=1)
        board = _statistics_board(1)
        system = load_system(ROOT / "systems/always-pass.toml")
        progress = StringIO()

        with redirect_stderr(progress):
            results = _run_board_auctions(
                (board,),
                settings,
                system,
                system,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            progress.getvalue().splitlines(),
            [
                "[standard-test] Starting auction processing (board count: 1).",
                "[standard-test] Auction progress: 1/1 deals complete.",
            ],
        )

    def test_parallel_boards_match_sequential_and_checkpoint_in_order(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 4))
        settings = replace(load_settings(CONFIG), deal_count=3, seed=123, bidding_workers=1)
        system = load_system(ROOT / "systems/always-pass.toml")
        with redirect_stderr(StringIO()):
            sequential = _run_board_auctions(boards, settings, system, system)
            with tempfile.TemporaryDirectory() as directory:
                parallel_settings = replace(settings, bidding_workers=2)
                checkpoint = _AuctionCheckpoint(Path(directory) / "saved.checkpoint", parallel_settings)
                checkpoint.create(boards)
                parallel = _run_board_auctions(
                    boards, parallel_settings, system, system, checkpoint=checkpoint,
                )
                _, saved = checkpoint.load()
                _, resumed_with_one_worker = _AuctionCheckpoint(
                    checkpoint.path, replace(parallel_settings, bidding_workers=1),
                ).load()
        self.assertEqual(parallel, sequential)
        self.assertEqual([result.board.board_number for result in saved], [1, 2, 3])
        self.assertEqual(resumed_with_one_worker, saved)
        self.assertEqual(
            [result.default_passes for result in saved],
            [result.default_passes for result in sequential],
        )
        self.assertEqual(
            [result.second_default_passes for result in saved],
            [result.second_default_passes for result in sequential],
        )

    def test_parallel_board_failure_preserves_completed_checkpoint(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 3))
        settings = replace(load_settings(CONFIG), deal_count=2, seed=123, bidding_workers=2)
        system = load_system(ROOT / "systems/always-pass.toml")
        auction = AuctionResult(_parse_auction_prefix(
            ["N:PASS", "E:PASS", "S:PASS", "W:PASS"],
        ), None)

        def submit(_function, board):
            future = Future()
            if board.board_number == 1:
                future.set_result(BoardAuction(
                    board, auction, second_auction=auction,
                    default_passes=(), second_default_passes=(),
                ))
            else:
                future.set_exception(RuntimeError("worker failed"))
            return future

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _AuctionCheckpoint(Path(directory) / "saved.checkpoint", settings)
            checkpoint.create(boards)
            with (
                patch("bridge_sim.standard_test.ProcessPoolExecutor") as executor,
                redirect_stderr(StringIO()),
            ):
                executor.return_value.__enter__.return_value.submit.side_effect = submit
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    _run_board_auctions(boards, settings, system, system, checkpoint=checkpoint)
            _, saved = checkpoint.load()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].board.board_number, 1)
        self.assertEqual(saved[0].auction, auction)

    def test_parallel_boards_preserve_simulation_decisions(self) -> None:
        if not (ROOT / "bin/dealer").is_file() or not TablesPBN4Solver().executable.is_file():
            self.skipTest("Dealer or double-dummy solver is unavailable")
        boards = tuple(_statistics_board(number) for number in range(1, 3))
        settings = replace(
            load_settings(CONFIG), deal_count=2, seed=123,
            decision_simulation_n=1, bidding_workers=1,
        )
        opening = Bid(1, Denomination.CLUBS)
        rule = BiddingRule(
            "simulation", RuleCondition(min_hcp=30),
            (PassCall.PASS, opening), evaluate_calls=True,
        )
        system = CompositeBiddingSystem(
            "simulation", "1", "Simulation",
            (BiddingModule("simulation", "1", "Simulation", (rule,)),), PassCall.PASS,
        )
        opponent = replace(system, system_id="pass", modules=())
        with redirect_stderr(StringIO()):
            sequential = _run_board_auctions(boards, settings, system, opponent)
            parallel = _run_board_auctions(
                boards, replace(settings, bidding_workers=2), system, opponent,
            )
        self.assertEqual(parallel, sequential)
        self.assertEqual(sequential[0].auction.entries[0].call, opening)

    def test_parallel_conditional_retries_later_duplicate(self) -> None:
        settings = replace(
            load_settings(CONFIG), deal_count=2, seed=123, bidding_workers=2,
            auction_prefix=_parse_auction_prefix(["N:PASS"]),
        )
        system = load_system(ROOT / "systems/always-pass.toml")
        first = _statistics_board(1)
        duplicate = replace(first, board_number=2)
        unique = replace(
            duplicate, hands={seat: first.hands[seat.next] for seat in Seat},
        )
        auction = AuctionResult(_parse_auction_prefix(
            ["N:PASS", "E:PASS", "S:PASS", "W:PASS"],
        ), None)
        submitted = []

        def submit(_function, number, seen):
            submitted.append((number, len(seen)))
            board = first if number == 1 else unique if seen else duplicate
            future = Future()
            future.set_result(BoardAuction(board, auction, second_auction=auction))
            return future

        with (
            patch("bridge_sim.standard_test.ProcessPoolExecutor") as executor,
            redirect_stderr(StringIO()),
        ):
            executor.return_value.__enter__.return_value.submit.side_effect = submit
            results, _ = _run_conditional_auctions(settings, system, system)
        self.assertEqual(submitted, [(1, 0), (2, 0), (2, 1)])
        self.assertEqual([result.board.hands for result in results], [first.hands, unique.hands])

    @unittest.skipUnless((ROOT / "bin/dealer").is_file(), "Dealer executable is unavailable")
    def test_parallel_conditional_matches_sequential(self) -> None:
        system = load_system(ROOT / "systems/always-pass.toml")
        alternatives = (
            (_parse_auction_prefix(["N:PASS"]),),
            (
                _parse_auction_prefix(["N:PASS"]),
                _parse_auction_prefix(["S:PASS"]),
            ),
        )
        for prefixes in alternatives:
            settings = replace(
                load_settings(CONFIG), deal_count=2, seed=123, bidding_workers=1,
                auction_prefix_alternatives=prefixes,
            )
            with self.subTest(alternatives=len(prefixes)), redirect_stderr(StringIO()):
                sequential, sequential_seeds = _run_conditional_auctions(settings, system, system)
                parallel, parallel_seeds = _run_conditional_auctions(
                    replace(settings, bidding_workers=2), system, system,
                )
                self.assertEqual(parallel_seeds, sequential_seeds)
                for actual, expected in zip(parallel, sequential, strict=True):
                    self.assertEqual(actual.board.hands, expected.board.hands)
                    self.assertEqual(actual.board.dealer, expected.board.dealer)
                    self.assertEqual(actual.board.vulnerability, expected.board.vulnerability)
                    self.assertEqual(actual.auction, expected.auction)
                    self.assertEqual(actual.second_auction, expected.second_auction)
                    self.assertEqual(actual.default_passes, expected.default_passes)
                    self.assertEqual(actual.second_default_passes, expected.second_default_passes)

    def test_conditional_prefix_can_require_simulation(self) -> None:
        if not (ROOT / "bin/dealer").is_file() or not TablesPBN4Solver().executable.is_file():
            self.skipTest("Dealer or double-dummy solver is unavailable")
        settings = replace(
            load_settings(CONFIG), deal_count=1, seed=123, bidding_workers=1,
            decision_simulation_n=1, auction_prefix=_parse_auction_prefix(["N:1C"]),
        )
        opening = Bid(1, Denomination.CLUBS)
        rule = BiddingRule(
            "simulation", RuleCondition(no_contract_bid=True), (opening,), evaluate_calls=True,
        )
        system = CompositeBiddingSystem(
            "simulation", "1", "Simulation",
            (BiddingModule("simulation", "1", "Simulation", (rule,)),), PassCall.PASS,
        )
        opponent = replace(system, system_id="pass", modules=())
        preliminary = []

        def check_prefix(*args):
            decision = _matches_prefix_without_simulation(*args)
            preliminary.append(decision)
            return decision

        with (
            patch("bridge_sim.standard_test._matches_prefix_without_simulation", side_effect=check_prefix),
            redirect_stderr(StringIO()),
        ):
            results, _ = _run_conditional_auctions(settings, system, opponent)
        self.assertEqual(preliminary, [None])
        self.assertEqual(results[0].auction.entries[0].call, opening)

    def test_teams_board_uses_both_seatings_with_same_deal_and_seed(self) -> None:
        settings = replace(load_settings(CONFIG), deal_count=1, seed=123)
        board = _statistics_board(1)
        system1 = load_system(ROOT / "systems/always-pass.toml")
        system2 = replace(system1, name="Second system")
        auction = AuctionResult(_parse_auction_prefix(
            ["N:PASS", "E:PASS", "S:PASS", "W:PASS"]
        ), None)
        with patch("bridge_sim.standard_test.run_auction", return_value=auction) as run:
            results = _run_board_auctions((board,), settings, system1, system2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args, (board, system1, system2))
        self.assertEqual(run.call_args_list[1].args, (board, system2, system1))
        self.assertEqual(run.call_args_list[0].kwargs["simulation_seed"], 123)
        self.assertEqual(run.call_args_list[1].kwargs["simulation_seed"], 123)
        self.assertEqual(results[0].second_auction, auction)

    def test_unresolved_forcing_pass_is_recorded_with_auction_prefix(self) -> None:
        settings = replace(load_settings(CONFIG), deal_count=1)
        board = _statistics_board(1)
        system = replace(
            load_system(ROOT / "systems/always-pass.toml"),
            pass_unresolved_forcing=True,
        )

        def context_for(_generator, context):
            return replace(context, one_round_forcing=len(context.auction) == 1)

        progress = StringIO()
        with (
            patch.object(AuctionStateGenerator, "context_for", autospec=True, side_effect=context_for),
            redirect_stderr(progress),
        ):
            results = _run_board_auctions((board,), settings, system, system)

        self.assertEqual(results[0].unresolved_forcing_passes, (1,))
        assert results[0].default_passes is not None
        self.assertIn(
            (1, DefaultPassReason.UNRESOLVED_FORCING), results[0].default_passes,
        )
        self.assertIn("Board 1: 1 unresolved one-round forcing pass", progress.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            path = _write_forcing_passes(results, Path(directory) / "report.pdf")
            self.assertEqual(path.name, "report.forcing-passes.txt")
            self.assertIn("Board 1: N:PASS E:PASS", path.read_text(encoding="utf-8"))

    def test_default_passes_distinguish_rules_and_survive_checkpoint(self) -> None:
        board = _statistics_board(1)
        settings = replace(load_settings(CONFIG), deal_count=1, scoring_mode="teams")
        fallback = load_system(ROOT / "systems/always-pass.toml")
        deliberate = replace(
            fallback,
            system_id="deliberate-pass",
            name="Deliberate pass",
            modules=(BiddingModule(
                "pass", "1", "Pass",
                (BiddingRule("pass", RuleCondition(), (PassCall.PASS,)),),
            ),),
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _AuctionCheckpoint(Path(directory) / "saved.checkpoint", settings)
            checkpoint.create((board,))
            with redirect_stderr(StringIO()):
                result, = _run_board_auctions(
                    (board,), settings, deliberate, fallback, checkpoint=checkpoint,
                )
            reason = DefaultPassReason.NO_RULE_SELECTED
            self.assertEqual(result.default_passes, ((1, reason), (3, reason)))
            self.assertEqual(result.second_default_passes, ((0, reason), (2, reason)))
            _, saved = checkpoint.load()
            self.assertEqual(saved[0].auction, result.auction)
            self.assertEqual(saved[0].second_auction, result.second_auction)
            self.assertEqual(saved[0].default_passes, result.default_passes)
            self.assertEqual(saved[0].second_default_passes, result.second_default_passes)

            output = Path(directory) / "report.pdf"
            path = _write_default_passes(saved, output, deliberate, fallback)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(data["complete"])
            self.assertEqual(data["unavailable_auctions"], [])
            self.assertEqual(
                [(item["table"], item["seat"]) for item in data["passes"]],
                [(1, "E"), (1, "W"), (2, "N"), (2, "S")],
            )
            self.assertTrue(all(item["system_id"] == fallback.system_id for item in data["passes"]))
            self.assertTrue(all(item["system_number"] == 2 for item in data["passes"]))
            self.assertEqual(data["passes"][0]["auction_before_pass"], ["N:PASS"])
            self.assertEqual(
                data["passes"][0]["hand"],
                dict(zip(("S", "H", "D", "C"), board.hands[Seat.EAST].suits)),
            )
            self.assertEqual(data["passes"][0]["hcp"], board.hands[Seat.EAST].hcp)
            self.assertEqual(data["passes"][0]["shape"], list(board.hands[Seat.EAST].shape))
            self.assertEqual(data["passes"][0]["reason"], "no_rule_selected")

            record_path = checkpoint.path / "auction-00000001.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            invalid = dict(record, default_passes=[[99, "no_rule_selected"]])
            record_path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid default pass"):
                checkpoint.load()
            del record["default_passes"]
            del record["second_default_passes"]
            record_path.write_text(json.dumps(record), encoding="utf-8")
            _, legacy = checkpoint.load()
            _write_default_passes(legacy, output, deliberate, fallback)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(data["complete"])
            self.assertEqual(data["unavailable_auctions"], [
                {"board": 1, "table": 1}, {"board": 1, "table": 2},
            ])

    def test_default_pass_callback_excludes_nonpass_and_uncontested_policy(self) -> None:
        board = _statistics_board(1)
        opening = Bid(1, Denomination.CLUBS)
        events: list[DefaultPassReason] = []
        context = DecisionContext(
            board.hand_for(Seat.NORTH), (), _legal_calls(None, None, 1, Seat.NORTH),
            Seat.NORTH, Seat.NORTH, Vulnerability.NONE, on_default_pass=events.append,
        )
        system = replace(load_system(ROOT / "systems/always-pass.toml"), fallback=opening)
        self.assertEqual(system.choose_call(context), opening)
        self.assertEqual(events, [])

        context = replace(
            context, seat=Seat.EAST, hand=board.hand_for(Seat.EAST),
            auction=(AuctionEntry(Seat.NORTH, opening),),
        )
        self.assertIs(
            replace(system, uncontested_only=True).choose_call(context), PassCall.PASS,
        )
        self.assertEqual(events, [])

    def test_opening_threshold_interpolation_and_edge_cases(self) -> None:
        totals = [0] * 38
        totals[9:16] = [10] * 7

        def threshold(counts: list[int]) -> float | str:
            opened = [0] * 38
            opened[9:16] = counts
            return _opening_hcp_threshold(totals, opened)

        interpolated = threshold([1, 2, 4, 8, 7, 9, 10])
        self.assertIsInstance(interpolated, float)
        assert isinstance(interpolated, float)
        self.assertAlmostEqual(interpolated, 11.25)
        self.assertEqual(threshold([0, 5, 10, 0, 10, 10, 10]), 12.5)
        self.assertEqual(threshold([0, 0, 5, 5, 8, 9, 10]), 11.5)
        self.assertEqual(threshold([0, 0, 0, 0, 0, 5, 5]), 14.5)
        self.assertEqual(threshold([6, 6, 6, 6, 6, 6, 6]), "<9")
        self.assertEqual(threshold([4, 4, 4, 4, 4, 4, 4]), ">15")
        self.assertEqual(threshold([9, 8, 7, 6, 4, 3, 2]), "unavailable")
        totals[12] = 0
        self.assertEqual(threshold([0, 0, 0, 0, 10, 10, 10]), "unavailable")

    def test_opening_sample_evaluates_both_systems_in_first_seat(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 17))
        contexts: list[DecisionContext] = []
        first = load_system(ROOT / "systems/always-pass.toml")
        second = load_system(ROOT / "systems/always-pass.toml")

        def choose_opening(
            system: CompositeBiddingSystem, context: DecisionContext
        ) -> Call:
            if system is second:
                return Bid(2, Denomination.CLUBS)
            contexts.append(context)
            self.assertEqual(context.auction, ())
            self.assertEqual(context.seat, context.dealer)
            vulnerable = context.vulnerability in (
                Vulnerability.ALL,
                Vulnerability.NORTH_SOUTH
                if context.seat in (Seat.NORTH, Seat.SOUTH)
                else Vulnerability.EAST_WEST,
            )
            return Bid(1, Denomination.NOTRUMP) if vulnerable else PassCall.PASS

        with (
            patch("bridge_sim.standard_test.DealerProvider") as provider,
            patch(
                "bridge_sim.standard_test._first_seat_opening_system",
                side_effect=lambda system, context: system,
            ),
            patch.object(
                CompositeBiddingSystem, "choose_call",
                autospec=True, side_effect=choose_opening,
            ),
        ):
            provider.return_value.generate.return_value = iter(boards)
            ns, ew = _sample_opening_statistics(first, second, dealer_timeout=12, sample_deals=16)

        provider.assert_called_once_with(timeout=12)
        self.assertEqual(provider.return_value.generate.call_args.kwargs["seed"], 917351)
        self.assertEqual(len(contexts), 64)
        self.assertEqual(ns.opening_percentage, 50.0)
        self.assertEqual(ns.mean_call_index, 2.5)
        self.assertEqual(ew.opening_percentage, 100.0)
        self.assertEqual(ew.mean_call_index, 6.0)

    def test_opening_projection_matches_full_systems(self) -> None:
        hands = (
            CardHand(("AKQ", "KQJ", "AQJ", "KQJT")),
            CardHand(("KQJT98", "43", "432", "32")),
            CardHand(("987", "654", "JT98", "765")),
            CardHand(("AKT98", "KQ43", "J2", "32")),
            CardHand(("32", "AKQJ987", "32", "32")),
        )
        contexts = tuple(
            DecisionContext(
                hand.profile, (), _legal_calls(None, None, 1, seat),
                seat, seat, vulnerability,
            )
            for hand in hands for seat in Seat for vulnerability in Vulnerability
        )
        for path in (
            DUTCH_DOUBLETON,
            ROOT / "systems/standard-2-1-gf.toml",
            ROOT / "systems/always-pass.toml",
        ):
            with self.subTest(system=path.name):
                system = load_system(path)
                projected = _first_seat_opening_system(system, contexts[0])
                self.assertEqual(
                    [projected.choose_call(context) for context in contexts],
                    [system.choose_call(context) for context in contexts],
                )

    def test_opening_projection_keeps_unscoped_rules_and_fallback(self) -> None:
        opening = Bid(1, Denomination.CLUBS)
        continuation = BiddingRule(
            "continuation", RuleCondition(opening_call=opening),
            (Bid(2, Denomination.CLUBS),),
        )
        unscoped = BiddingRule(
            "unscoped", RuleCondition(min_hcp=12), (opening,),
        )
        module = BiddingModule("unscoped", "1", "Unscoped", (continuation, unscoped))
        system = replace(
            load_system(ROOT / "systems/always-pass.toml"), modules=(module,),
        )
        board = _statistics_board(1)
        context = DecisionContext(
            board.hand_for(Seat.NORTH), (), _legal_calls(None, None, 1, Seat.NORTH),
            Seat.NORTH, Seat.NORTH, Vulnerability.NONE,
        )
        projected = _first_seat_opening_system(system, context)
        self.assertEqual(projected.modules[0].rules, (unscoped,))
        self.assertEqual(projected.choose_call(context), opening)
        weak = replace(context, hand=board.hand_for(Seat.WEST))
        self.assertEqual(projected.choose_call(weak), system.choose_call(weak))
        self.assertEqual(projected.choose_call(weak), PassCall.PASS)

    def test_opening_sample_matches_full_system_statistics(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 17))
        first = load_system(DUTCH_DOUBLETON)
        second = load_system(ROOT / "systems/always-pass.toml")
        with patch("bridge_sim.standard_test.DealerProvider") as provider:
            provider.return_value.generate.side_effect = lambda *args, **kwargs: iter(boards)
            actual = _sample_opening_statistics(first, second, dealer_timeout=12, sample_deals=16)
            with patch(
                "bridge_sim.standard_test._first_seat_opening_system",
                side_effect=lambda system, context: system,
            ):
                expected = _sample_opening_statistics(first, second, dealer_timeout=12, sample_deals=16)
        self.assertEqual(actual, expected)

    def test_opening_sample_avoids_report_deal_seeds(self) -> None:
        board = replace(_statistics_board(1), seed=917352)
        result = BoardAuction(board, AuctionResult((), None))
        system = load_system(ROOT / "systems/always-pass.toml")
        with patch(
            "bridge_sim.standard_test._sample_opening_statistics",
            return_value=OPENING_STATS,
        ) as sample, redirect_stderr(StringIO()):
            actual = _report_opening_statistics(
                system, system, (result,), 917351, 12
            )
        self.assertEqual(actual, OPENING_STATS)
        self.assertEqual(sample.call_args.kwargs["seed"], 917353)
        self.assertEqual(sample.call_args.kwargs["sample_deals"], 4096)

    def test_opening_sample_is_independent_of_report_size(self) -> None:
        board = _statistics_board(1)
        result = BoardAuction(board, AuctionResult((), None))
        system = load_system(ROOT / "systems/always-pass.toml")
        for deal_count in (1, 32, 512, 1024):
            with (
                self.subTest(deal_count=deal_count),
                patch("bridge_sim.standard_test._sample_opening_statistics", return_value=OPENING_STATS) as sample,
                redirect_stderr(StringIO()),
            ):
                _report_opening_statistics(system, system, (result,) * deal_count, 123, 12)
                self.assertEqual(sample.call_args.kwargs["sample_deals"], 4096)

    def test_cli_overrides_systems_auction_seed_and_simulation_sizes(self) -> None:
        output = ROOT / "reports" / "cli-test.pdf"
        with patch(
            "bridge_sim.standard_test._run_standard_test",
            return_value=output,
        ) as run_standard_test, redirect_stdout(StringIO()):
            main(
                [
                    "--ns-system",
                    str(ROOT / "systems/standard-stayman-jacoby.toml"),
                    "--ew-system",
                    str(ROOT / "systems/always-pass.toml"),
                    "--auction-prefix",
                    "N:1NT",
                    "E:PASS",
                    "S:2S",
                    "--seed",
                    "24680",
                    "--deal-count",
                    "32",
                    "--decision-simulation-n",
                    "128",
                    "--bidding-workers",
                    "3",
                    "--dealer-timeout",
                    "12.5",
                ]
            )

        self.assertEqual(
            run_standard_test.call_args.kwargs["dealer_timeout"],
            12.5,
        )
        settings = run_standard_test.call_args.args[0]
        self.assertEqual(settings.north_south_system, ROOT / "systems/standard-stayman-jacoby.toml")
        self.assertEqual(settings.east_west_system, ROOT / "systems/always-pass.toml")
        self.assertEqual(settings.north_south_abbreviation, "SSJ")
        self.assertEqual(settings.east_west_abbreviation, "AP")
        self.assertEqual(settings.seed, 24680)
        self.assertEqual(settings.deal_count, 32)
        self.assertEqual(settings.decision_simulation_n, 128)
        self.assertEqual(settings.bidding_workers, 3)
        self.assertEqual(
            tuple((entry.seat, str(entry.call)) for entry in settings.auction_prefix),
            (
                (Seat.NORTH, "1NT"),
                (Seat.EAST, "PASS"),
                (Seat.SOUTH, "2S"),
            ),
        )

    def test_cli_replays_saved_deals_and_infers_seed_and_count(self) -> None:
        board = _statistics_board(1)
        result = BoardAuction(board, AuctionResult((), None))
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(
                load_settings(CONFIG),
                deal_count=1,
                seed=13579,
                output_directory=Path(directory),
            )
            pbn_path = _write_report_deals(
                (result,),
                Path(directory) / "previous.pdf",
                settings,
            )
            with patch(
                "bridge_sim.standard_test._run_standard_test",
                return_value=Path(directory) / "new.pdf",
            ) as run_standard_test, redirect_stdout(StringIO()):
                main(["--replay-deals", str(pbn_path)])

        settings = run_standard_test.call_args.args[0]
        replayed, = run_standard_test.call_args.kwargs["predealt_boards"]
        self.assertEqual(settings.deal_count, 1)
        self.assertEqual(settings.seed, 13579)
        self.assertEqual(replayed.hands, board.hands)

    def test_pdf_renderer_writes_a_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.pdf"
            _render_pdf(
                "<!doctype html><html><body><p>PDF smoke test</p></body></html>",
                output,
            )

            self.assertTrue(output.is_file())
            self.assertTrue(output.read_bytes().startswith(b"%PDF-"))

    def test_settings_pin_both_sides_seed_count_and_basic_mode(self) -> None:
        with patch("bridge_sim.standard_test.time.time", return_value=1_795_000_123):
            settings = load_settings(CONFIG)

        self.assertEqual(settings.deal_count, 16)
        self.assertEqual(settings.seed, 1_795_000_123)
        self.assertEqual(settings.decision_simulation_n, 64)
        self.assertFalse(settings.advanced_out_of_book)
        self.assertEqual(settings.scoring_mode, "teams")
        self.assertEqual(settings.bidding_workers, 12)
        self.assertEqual(
            settings.north_south_system,
            ROOT / "systems/standard-test.toml",
        )
        self.assertEqual(
            settings.east_west_system,
            ROOT / "systems/standard-test.toml",
        )
        self.assertEqual(settings.north_south_abbreviation, "STD")
        self.assertEqual(settings.east_west_abbreviation, "STD")
        self.assertEqual(settings.output_directory, ROOT / "reports")
        system = load_system(ROOT / "systems/standard-test.toml")
        self.assertEqual(
            tuple(module.module_id for module in system.modules),
            ("standard-openings", "six-card-preempts", "simple-overcalls",
             "respond-to-invitational-only", "jump-to-game-in-GF"),
        )

    def test_unix_seed_changes_each_second_and_explicit_seed_is_supported(self) -> None:
        with patch(
            "bridge_sim.standard_test.time.time",
            side_effect=(1_795_000_123, 1_795_000_124),
        ):
            seeds = (load_settings(CONFIG).seed, load_settings(CONFIG).seed)
        self.assertEqual(seeds, (1_795_000_123, 1_795_000_124))

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "standard-test.toml"
            config.write_text(
                CONFIG.read_text(encoding="utf-8").replace(
                    'seed = "unix"',
                    "seed = 20261128",
                ).replace(
                    "decision_simulation_n = 64",
                    "decision_simulation_n = 3",
                ),
                encoding="utf-8",
            )
            settings = load_settings(config)
            self.assertEqual(settings.seed, 20261128)
            self.assertEqual(settings.decision_simulation_n, 3)

    def test_bidding_workers_setting_requires_positive_integer(self) -> None:
        original = CONFIG.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "standard-test.toml"
            for value, expected in (("4", 4), ("0", None), ("true", None)):
                with self.subTest(value=value):
                    config.write_text(
                        original.replace("[simulation]", f"[simulation]\nbidding_workers = {value}"),
                        encoding="utf-8",
                    )
                    if expected is None:
                        with self.assertRaisesRegex(ValueError, "bidding_workers"):
                            load_settings(config)
                    else:
                        self.assertEqual(load_settings(config).bidding_workers, expected)

    def test_standard_board_rotation_repeats_after_sixteen_boards(self) -> None:
        expected_vulnerability = (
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
        rotations = tuple(_standard_rotation(number) for number in range(1, 17))
        self.assertEqual(
            tuple(dealer for dealer, _ in rotations),
            (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST) * 4,
        )
        self.assertEqual(
            tuple(vulnerability for _, vulnerability in rotations),
            expected_vulnerability,
        )
        self.assertEqual(_standard_rotation(17), rotations[0])
        self.assertEqual(_standard_rotation(32), rotations[15])

    def test_auction_seat_headers_are_red_only_for_vulnerable_sides(self) -> None:
        north_south = _auction_headers(Vulnerability.NORTH_SOUTH)
        self.assertIn('<th class="vulnerable">North</th>', north_south)
        self.assertIn('<th class="vulnerable">South</th>', north_south)
        self.assertIn("<th>East</th>", north_south)
        self.assertIn("<th>West</th>", north_south)

        east_west = _auction_headers(Vulnerability.EAST_WEST)
        self.assertIn('<th class="vulnerable">East</th>', east_west)
        self.assertIn('<th class="vulnerable">West</th>', east_west)
        self.assertIn("<th>North</th>", east_west)
        self.assertIn("<th>South</th>", east_west)

        all_vulnerable = _auction_headers(Vulnerability.ALL)
        self.assertEqual(all_vulnerable.count('class="vulnerable"'), 4)
        none_vulnerable = _auction_headers(Vulnerability.NONE)
        self.assertNotIn('class="vulnerable"', none_vulnerable)

    def test_auction_rows_start_at_the_dealer_and_wrap_after_west(self) -> None:
        expected_rows = {
            Seat.NORTH: (
                ("PASS", "PASS", "PASS", "PASS"),
                ("PASS", "", "", ""),
            ),
            Seat.EAST: (
                ("", "PASS", "PASS", "PASS"),
                ("PASS", "PASS", "", ""),
            ),
            Seat.SOUTH: (
                ("", "", "PASS", "PASS"),
                ("PASS", "PASS", "PASS", ""),
            ),
            Seat.WEST: (
                ("", "", "", "PASS"),
                ("PASS", "PASS", "PASS", "PASS"),
            ),
        }
        for dealer, expected in expected_rows.items():
            entries = []
            seat = dealer
            for _ in range(5):
                entries.append(AuctionEntry(seat, PassCall.PASS))
                seat = seat.next
            auction = AuctionResult(tuple(entries), None)
            expected_html = "".join(
                "<tr>" + "".join(f"<td>{call}</td>" for call in row) + "</tr>"
                for row in expected
            )
            with self.subTest(dealer=dealer):
                self.assertEqual(_auction_rows(auction), expected_html)

    def test_filename_uses_timestamp_and_both_system_abbreviations(self) -> None:
        settings = load_settings(CONFIG)
        timestamp = datetime(2026, 11, 28, 10, 12, 42, tzinfo=timezone.utc)
        self.assertEqual(
            _output_filename(settings, timestamp),
            "20261128_101242_NS-STD_EW-STD.pdf",
        )

    def test_conditional_settings_load_systems_and_auction_prefix(self) -> None:
        settings = load_settings(CONDITIONAL_CONFIG)
        self.assertEqual(settings.condition_label, "SJ-2S")
        self.assertEqual(
            tuple(
                (entry.seat, str(entry.call))
                for entry in settings.auction_prefix
            ),
            (
                (Seat.NORTH, "1NT"),
                (Seat.EAST, "PASS"),
                (Seat.SOUTH, "2S"),
            ),
        )
        north_south = load_system(settings.north_south_system)
        self.assertEqual(
            tuple(module.module_id for module in north_south.modules),
            (
                "standard-openings",
                "after-partner-limited-the-hand",
                "respond-to-invitational-only",
                "stayman-gf-fit-raises",
                "stayman-transfer-nt-corrections",
                "jump-to-game-in-GF",
                "1nt-system",
            ),
        )
        self.assertEqual(load_system(settings.east_west_system).modules, ())
        timestamp = datetime(2026, 11, 28, 10, 12, 42, tzinfo=timezone.utc)
        self.assertEqual(
            _output_filename(settings, timestamp),
            "20261128_101242_NS-SJ_EW-PASS_COND-SJ-2S.pdf",
        )

    def test_conditional_alternatives_load_and_validate_either_opening_seat(self) -> None:
        settings = load_settings(CONDITIONAL_ALTERNATIVES_CONFIG)
        self.assertEqual(settings.deal_count, 32)
        self.assertEqual(
            tuple(
                tuple((entry.seat, str(entry.call)) for entry in prefix)
                for prefix in settings.auction_prefix_options
            ),
            (
                ((Seat.NORTH, "1D"),),
                ((Seat.SOUTH, "1D"),),
            ),
        )
        self.assertEqual(_auction_prefix_tag(settings), "N:1D OR S:1D")

        north_opening = BoardAuction(
            _statistics_board(1),
            AuctionResult(
                (AuctionEntry(Seat.NORTH, Bid(1, Denomination.DIAMONDS)),),
                None,
            ),
        )
        _validate_auction_prefix(
            (north_opening,),
            settings.auction_prefix_options,
        )

        with self.assertRaisesRegex(ValueError, "any requested auction prefix"):
            _validate_auction_prefix(
                (
                    BoardAuction(
                        _statistics_board(1),
                        AuctionResult(
                            (AuctionEntry(Seat.NORTH, PassCall.PASS),),
                            None,
                        ),
                    ),
                ),
                settings.auction_prefix_options,
            )

    def test_conditional_alternatives_generate_separate_dealer_scripts(self) -> None:
        settings = load_settings(CONDITIONAL_ALTERNATIVES_CONFIG)
        dealer = Seat.EAST
        prefixes = tuple(
            _conditional_prefix_for_dealer(prefix, dealer)
            for prefix in settings.auction_prefix_options
        )
        systems = load_system(settings.north_south_system)
        pass_system = load_system(settings.east_west_system)
        scripts = []
        for prefix in prefixes:
            conditions = _conditional_dealer_conditions(
                prefix,
                dealer,
                Vulnerability.NONE,
                systems,
                pass_system,
            )
            script = _conditional_dealer_script(
                dealer,
                Vulnerability.NONE,
                conditions,
            )
            scripts.append(script)
            condition_line = next(
                line for line in script.splitlines()
                if line.startswith("condition ")
            )
            self.assertNotIn(" || ", condition_line)
        self.assertEqual(len(scripts), 2)

    def test_conditional_constraints_are_lazy_and_reused_for_matching_boards(self) -> None:
        prefixes = (
            _parse_auction_prefix(["N:PASS"]),
            _parse_auction_prefix(["N:PASS", "E:PASS"]),
        )
        settings = replace(
            load_settings(CONFIG), deal_count=4, seed=12345,
            auction_prefix=(), auction_prefix_alternatives=prefixes,
            bidding_workers=1,
        )
        system = load_system(ROOT / "systems/always-pass.toml")
        board = _statistics_board(1)
        auction = AuctionResult(_parse_auction_prefix(
            ["N:PASS", "E:PASS", "S:PASS", "W:PASS"]
        ), None)

        def generate(_provider, _dealer, _vulnerability, _conditions, seed):
            return (replace(board, seed=seed),)

        with (
            patch("bridge_sim.standard_test._standard_rotation", return_value=(Seat.NORTH, Vulnerability.NONE)),
            patch("bridge_sim.standard_test._conditional_dealer_conditions", return_value=()) as conditions,
            patch("bridge_sim.standard_test._generate_conditional_deals", side_effect=generate),
            patch("bridge_sim.standard_test._matches_prefix_without_simulation", return_value=True),
            patch("bridge_sim.standard_test._deal_fingerprint", side_effect=lambda item: item.board_number),
            patch("bridge_sim.standard_test.run_auction", return_value=auction),
        ):
            _run_conditional_auctions(replace(settings, deal_count=1), system, system)
            self.assertEqual(conditions.call_count, 1)
            conditions.reset_mock()
            results, _ = _run_conditional_auctions(settings, system, system)
            self.assertEqual(len(results), 4)
            self.assertEqual(conditions.call_count, 2)

    def test_conditional_teams_prefix_is_required_only_at_first_table(self) -> None:
        settings = replace(
            load_settings(CONFIG), deal_count=1, seed=12345,
            auction_prefix=_parse_auction_prefix(["N:PASS"]),
        )
        system = load_system(ROOT / "systems/always-pass.toml")
        board = _statistics_board(1)
        first = AuctionResult(_parse_auction_prefix(
            ["N:PASS", "E:PASS", "S:PASS", "W:PASS"]
        ), None)
        second = AuctionResult(_parse_auction_prefix(
            ["N:1C", "E:PASS", "S:PASS", "W:PASS"]
        ), Contract(1, Denomination.CLUBS, Seat.NORTH))
        with (
            patch("bridge_sim.standard_test._standard_rotation", return_value=(Seat.NORTH, Vulnerability.NONE)),
            patch("bridge_sim.standard_test._conditional_dealer_conditions", return_value=()),
            patch("bridge_sim.standard_test._generate_conditional_deals",
                  return_value=(replace(board, seed=settings.seed),)),
            patch("bridge_sim.standard_test._matches_prefix_without_simulation", return_value=True),
            patch("bridge_sim.standard_test.run_auction", side_effect=(first, second)),
        ):
            results, _ = _run_conditional_auctions(settings, system, system)
        self.assertEqual(results[0].auction, first)
        self.assertEqual(results[0].second_auction, second)
        _validate_auction_prefix(results, settings.auction_prefix_options)

    def test_conditional_prefix_adds_leading_passes_for_rotated_dealers(self) -> None:
        settings = load_settings(CONDITIONAL_CONFIG)
        prefix = _conditional_prefix_for_dealer(
            settings.auction_prefix,
            Seat.SOUTH,
        )
        self.assertEqual(
            tuple((entry.seat, str(entry.call)) for entry in prefix),
            (
                (Seat.SOUTH, "PASS"),
                (Seat.WEST, "PASS"),
                (Seat.NORTH, "1NT"),
                (Seat.EAST, "PASS"),
                (Seat.SOUTH, "2S"),
            ),
        )

    def test_conditional_rejects_dealer_passing_then_overcalling_1nt(self) -> None:
        dealer = Seat.EAST
        prefix = _conditional_prefix_for_dealer(
            (
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.HEARTS)),
                AuctionEntry(Seat.EAST, Bid(1, Denomination.NOTRUMP)),
            ),
            dealer,
        )
        system = load_system(DUTCH_DOUBLETON)
        conditions = _conditional_dealer_conditions(
            prefix, dealer, Vulnerability.NONE, system, system,
        )
        with self.assertRaisesRegex(InfeasibleConstraintsError, "east"):
            _generate_conditional_deals(
                DealerProvider(), dealer, Vulnerability.NONE, conditions, 1,
            )

    def test_conditional_settings_reject_nonconsecutive_seats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "conditional-test.toml"
            config.write_text(
                CONDITIONAL_CONFIG.read_text(encoding="utf-8").replace(
                    '"E:PASS"',
                    '"W:PASS"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "follow the previous seat"):
                load_settings(config)

    def test_conditional_dealer_script_combines_conditions_and_rotation(self) -> None:
        settings = load_settings(CONDITIONAL_CONFIG)
        prefix = _conditional_prefix_for_dealer(
            settings.auction_prefix,
            Seat.SOUTH,
        )
        conditions = _conditional_dealer_conditions(
            prefix,
            Seat.SOUTH,
            Vulnerability.NORTH_SOUTH,
            load_system(settings.north_south_system),
            load_system(settings.east_west_system),
        )
        script = _conditional_dealer_script(
            Seat.SOUTH,
            Vulnerability.NORTH_SOUTH,
            conditions,
        )
        self.assertIn("generate 100000000", script)
        self.assertIn("dealer south", script)
        self.assertIn("vulnerable ns", script)
        self.assertEqual(
            sum(line.startswith("condition ") for line in script.splitlines()),
            1,
        )
        self.assertIn("conditionalcondition1 =", script)
        self.assertIn(" && ", script)

    def test_conditional_conditions_defer_simulation_selected_calls(self) -> None:
        settings = load_settings(CONDITIONAL_CONFIG)
        prefix = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(3, Denomination.SPADES)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
            AuctionEntry(Seat.NORTH, Bid(3, Denomination.NOTRUMP)),
        )
        conditions = _conditional_dealer_conditions(
            prefix,
            Seat.NORTH,
            Vulnerability.NONE,
            load_system(settings.north_south_system),
            load_system(settings.east_west_system),
        )
        self.assertTrue(conditions)

    def test_conditional_conditions_include_mapped_simulated_transfers(self) -> None:
        system = CompositeBiddingSystem(
            "2nt-integration", "1.0.0", "2NT integration",
            (load_module(ROOT / "systems/modules/standard-openings.toml"),
             *load_system(ROOT / "systems/2nt-system.toml").modules),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for bid, suit in (
            (Bid(3, Denomination.DIAMONDS), "hearts"),
            (Bid(3, Denomination.HEARTS), "spades"),
        ):
            with self.subTest(bid=bid):
                conditions = _conditional_dealer_conditions(
                    (
                        AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),
                        AuctionEntry(Seat.EAST, PassCall.PASS),
                        AuctionEntry(Seat.SOUTH, bid),
                    ),
                    Seat.NORTH, Vulnerability.NONE, system, opponents,
                )
                response = conditions[-1]
                self.assertIn("(hcp(south) <= 3)", response)
                self.assertIn(f"({suit}(south) >= 5)", response)
                self.assertIn("(hcp(south) >= 4)", response)

    def test_conditional_script_deduplicates_shape_expressions(self) -> None:
        script = _conditional_dealer_script(
            Seat.NORTH, Vulnerability.NONE, (" && ".join(
                ["shape(north, any 4432)"] * 32
            ),),
        )
        self.assertEqual(script.count("shape(north, any 4432)"), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "condition.dealer"
            path.write_text(script, encoding="utf-8")
            self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)

    def test_conditional_prefix_defers_partner_declarer_simulation(self) -> None:
        system = load_system(ROOT / "systems/2nt-system.toml")
        board = _statistics_board(1)
        prefix = (AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),)
        with patch.object(
            CompositeBiddingSystem, "choose_call",
            side_effect=RuntimeError(
                "Rule 'weak-hearts' requires a partner-declarer simulation evaluator."
            ),
        ):
            self.assertIsNone(
                _matches_prefix_without_simulation(board, prefix, system, system)
            )

    def test_settings_reject_advanced_out_of_book_logic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "standard-test.toml"
            config.write_text(
                CONFIG.read_text(encoding="utf-8").replace(
                    "advanced_out_of_book = false",
                    "advanced_out_of_book = true",
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be disabled"):
                load_settings(config)

    def test_report_contains_full_hands_auction_and_simulation_settings(self) -> None:
        board, = parse_pbn(
            (
                '[Event "Test seed 20261128"]',
                '[Board "1"]',
                '[Dealer "N"]',
                '[Vulnerable "None"]',
                '[Deal "N:AKQJ.AKQ.AKQ.AKQ T98.JT98.JT9.JT9 '
                '765.765.8765.876 432.432.432.5432"]',
                "",
            )
        )
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.CLUBS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(1, Denomination.NOTRUMP)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
            AuctionEntry(Seat.NORTH, PassCall.PASS),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        result = BoardAuction(
            board,
            AuctionResult(
                auction,
                Contract(1, Denomination.NOTRUMP, Seat.SOUTH),
            ),
        )
        settings = replace(load_settings(CONFIG), scoring_mode="par")
        statistics = (
            _ReportStatistic("Test statistic", 1, "deals", 1),
        )
        trick_table = {
            denomination: {seat: 6 for seat in Seat}
            for denomination in Denomination
        }
        trick_table[Denomination.CLUBS][Seat.NORTH] = 11
        trick_table[Denomination.CLUBS][Seat.SOUTH] = 11
        trick_table[Denomination.NOTRUMP][Seat.NORTH] = 9
        trick_table[Denomination.NOTRUMP][Seat.SOUTH] = 9
        trick_tables = {board.board_number: trick_table}
        html = _report_html(
            settings,
            load_system(settings.north_south_system),
            load_system(settings.east_west_system),
            (result,),
            datetime(2026, 11, 28, 10, 12, 42, tzinfo=timezone.utc),
            statistics=statistics,
            trick_tables=trick_tables,
            opening_statistics=OPENING_STATS,
            score_summary=_ReportScoreSummary(12.5, -4.0, 29.0, 16),
        )

        self.assertIn("Deals:</span> 16", html)
        self.assertIn(f"Dealer seed:</span> {settings.seed}", html)
        self.assertIn(
            f"Decision simulation N:</span> {settings.decision_simulation_n}",
            " ".join(html.split()),
        )
        self.assertIn("Advanced out-of-book logic:</span> Disabled", html)
        self.assertIn("Standard 16-board rotation", html)
        self.assertIn("North-South:</span>", html)
        self.assertIn("East-West:</span>", html)
        self.assertNotIn("North-South (STD)", html)
        self.assertNotIn("East-West (STD)", html)
        self.assertIn("Standard openings, preempts, and overcalls", html)
        self.assertNotIn("Simple overcalls and takeout doubles", html)
        self.assertIn("AKQJ", html)
        self.assertIn("JT98", html)
        self.assertIn("5432", html)
        self.assertIn("1NT", html)
        self.assertIn("Result: 1NT by S", html)
        self.assertIn("Double-dummy tricks", html)
        self.assertIn(
            "<thead><tr><th scope=\"col\">Declarer</th>"
            "<th scope=\"col\">NT</th><th scope=\"col\">♠</th>"
            "<th scope=\"col\">♥</th><th scope=\"col\">♦</th>"
            "<th scope=\"col\">♣</th></tr></thead>",
            html,
        )
        self.assertIn(
            '<tr><th scope="row">N</th><td>9</td><td>6</td><td>6</td>'
            "<td>6</td><td>11</td></tr>",
            html,
        )
        self.assertIn("grid-area: 3 / 1", html)
        self.assertIn("PAR score (NS):</strong>\n    +400", html)
        self.assertIn("3NT by N; 5C by N", html)
        self.assertIn("Outcome statistics", html)
        self.assertIn("First-seat opening estimates", html)
        self.assertIn("16,384 random hands, half vulnerable", html)
        without_opening_statistics = _report_html(
            settings,
            load_system(settings.north_south_system),
            load_system(settings.east_west_system),
            (result,),
            datetime(2026, 11, 28, 10, 12, 42, tzinfo=timezone.utc),
            statistics=statistics,
            trick_tables=trick_tables,
            opening_statistics=None,
        )
        self.assertNotIn("First-seat opening estimates", without_opening_statistics)
        self.assertIn("Outcome statistics", without_opening_statistics)
        self.assertIn("Test statistic", without_opening_statistics)
        self.assertIn("45.0%", html)
        self.assertIn("11.50", html)
        self.assertIn("&gt;15", html)
        self.assertLess(html.index("East-West:</span>"), html.index("First-seat opening estimates"))
        self.assertLess(html.index("50% opening HCP"), html.index("Outcome statistics"))
        self.assertIn("Test statistic", html)
        self.assertIn(
            "Average NS IMPs vs PAR:</strong> +12.5 IMPs per deal; "
            "95% normal-approximation CI: -4.0 to +29.0 IMPs",
            html,
        )
        self.assertIn(
            ".score-summary { background: #edf5f9;",
            html,
        )
        self.assertIn("page-break-after: always", html)
        self.assertLess(html.index("</header>"), html.index("Board 1"))
        deal_layout_start = html.index('<div class="deal-layout">')
        double_dummy_start = html.index('<section class="double-dummy">')
        deal_layout_end = html.index("</div>\n  <p class=\"par-summary\">")
        self.assertLess(deal_layout_start, double_dummy_start)
        self.assertLess(double_dummy_start, deal_layout_end)
        self.assertLess(
            double_dummy_start,
            html.index('<section class="auction">'),
        )

        conditional_settings = replace(load_settings(CONDITIONAL_CONFIG), scoring_mode="par")
        conditional_html = _report_html(
            conditional_settings,
            load_system(conditional_settings.north_south_system),
            load_system(conditional_settings.east_west_system),
            (result,),
            datetime(2026, 11, 28, 10, 12, 42, tzinfo=timezone.utc),
            statistics=statistics,
            trick_tables=trick_tables,
            opening_statistics=OPENING_STATS,
            dealer_seeds=(20261128,),
        )
        self.assertIn("Condition label:</span> SJ-2S", conditional_html)
        self.assertIn(
            "Required auction prefix:</span> N:1NT E:PASS S:2S",
            conditional_html,
        )
        self.assertIn(
            "Conditional test for auction prefix N:1NT E:PASS S:2S",
            conditional_html,
        )
        self.assertIn("Simulation seed:", conditional_html)
        self.assertIn("Dealer seeds (boards 1\u2013N):</span> 20261128", conditional_html)

    def test_full_dutch_system_and_statistics_fit_on_first_page(self) -> None:
        system_path = ROOT / "systems/dutch-doubleton.toml"
        system = load_system(system_path)
        settings = replace(
            load_settings(CONFIG), deal_count=512,
            north_south_system=system_path, east_west_system=system_path,
            scoring_mode="par",
        )
        statistics = tuple(
            replace(statistic, occurrences=512, reference_count=512)
            for statistic in _build_report_statistics((), {})
        )
        html = _report_html(
            settings, system, system, (), datetime.now().astimezone(),
            statistics=statistics, trick_tables={},
            score_summary=_ReportScoreSummary(12.5, -4.0, 29.0, 512),
            opening_statistics=OPENING_STATS,
        )
        self.assertEqual(len(HTML(string=html).render().pages), 1)

    def test_report_score_summary_uses_ns_points_and_includes_passouts(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 4))
        results = (
            BoardAuction(
                boards[0],
                AuctionResult((), Contract(1, Denomination.CLUBS, Seat.NORTH)),
            ),
            BoardAuction(
                boards[1],
                AuctionResult((), Contract(1, Denomination.CLUBS, Seat.EAST)),
            ),
            BoardAuction(boards[2], AuctionResult((), None)),
        )
        trick_tables = {
            board.board_number: {
                denomination: {seat: 7 for seat in Seat}
                for denomination in Denomination
            }
            for board in boards
        }
        trick_tables[2][Denomination.CLUBS][Seat.EAST] = 6
        par_results = (
            SimpleNamespace(score_ns=50),
            SimpleNamespace(score_ns=0),
            SimpleNamespace(score_ns=-100),
        )

        with patch(
            "bridge_sim.standard_test.calculate_par_result",
            side_effect=par_results,
        ):
            summary = _calculate_report_score_summary(results, trick_tables)

        self.assertIsNotNone(summary)
        assert summary is not None
        assert summary.confidence_low is not None
        assert summary.confidence_high is not None
        self.assertEqual(summary.deal_count, 3)
        self.assertAlmostEqual(summary.average_per_deal, 2.0)
        self.assertAlmostEqual(summary.confidence_low, 0.868, places=3)
        self.assertAlmostEqual(summary.confidence_high, 3.132, places=3)

    def test_teams_scoring_compares_both_tables_from_system_one_perspective(self) -> None:
        board = _statistics_board(1)
        first = AuctionResult((), Contract(1, Denomination.CLUBS, Seat.NORTH))
        second = AuctionResult((), Contract(1, Denomination.HEARTS, Seat.EAST))
        table = {denomination: {seat: 7 for seat in Seat} for denomination in Denomination}
        result = BoardAuction(board, first, second_auction=second)
        self.assertEqual(_team_board_imps(result, table), 4)
        self.assertEqual(_team_board_imps(replace(result, auction=second, second_auction=first), table), -4)
        self.assertEqual(_team_board_imps(replace(result, second_auction=first), table), 0)
        self.assertEqual(
            _calculate_report_score_summary((result,), {1: table}, "teams").average_per_deal, 4,
        )
        with self.assertRaisesRegex(ValueError, "missing its second auction"):
            _team_board_imps(BoardAuction(board, first), table)

    def test_scoring_mode_configuration_and_legacy_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "settings.toml"
            original = CONFIG.read_text(encoding="utf-8")
            config.write_text(original.replace("[simulation]", '[simulation]\nscoring_mode = "par"'))
            settings = replace(load_settings(config), deal_count=1)
            self.assertEqual(settings.scoring_mode, "par")
            config.write_text(original.replace("[simulation]", '[simulation]\nscoring_mode = "invalid"'))
            with self.assertRaisesRegex(ValueError, "scoring_mode"):
                load_settings(config)

            board = _statistics_board(1)
            entries = _parse_auction_prefix(["N:PASS", "E:PASS", "S:PASS", "W:PASS"])
            result = BoardAuction(board, AuctionResult(entries, None))
            checkpoint = _AuctionCheckpoint(Path(directory) / "saved.checkpoint", settings)
            checkpoint.create((board,))
            checkpoint.save(1, result)
            _, saved = checkpoint.load()
            self.assertEqual(saved[0].auction, result.auction)
            self.assertEqual(saved[0].board.hands, result.board.hands)
            self.assertIsNone(saved[0].second_auction)
            with self.assertRaisesRegex(ValueError, "settings do not match"):
                _AuctionCheckpoint(checkpoint.path, replace(settings, scoring_mode="teams")).load()

    def test_scoring_cli_override_selects_par(self) -> None:
        with (
            patch("bridge_sim.standard_test._run_standard_test", return_value=Path("/tmp/report.pdf")) as run,
            redirect_stdout(StringIO()),
        ):
            main(["--scoring", "par"])
        self.assertEqual(run.call_args.args[0].scoring_mode, "par")

    def test_teams_hand_types_are_exclusive_and_use_project_opening_rule(self) -> None:
        cases = (
            (HandProfile(12, (4, 3, 3, 3)), ("Minimum opening", "Balanced")),
            (HandProfile(11, (4, 3, 3, 3)), ("Below opening", "Balanced")),
            (HandProfile(11, (5, 4, 2, 2)), ("Minimum opening", "Short two-suiter")),
            (HandProfile(15, (5, 3, 3, 2)), ("15–17 HCP", "Balanced")),
            (HandProfile(18, (5, 4, 4, 0)), ("18–21 HCP", "Three-suited")),
            (HandProfile(22, (4, 4, 4, 1)), ("22+ HCP", "Three-suited")),
            (HandProfile(12, (6, 4, 3, 0)), ("Minimum opening", "Short two-suiter")),
            (HandProfile(12, (6, 3, 2, 2)), ("Minimum opening", "Single-suiter")),
            (HandProfile(12, (5, 5, 2, 1)), ("Minimum opening", "Long two-suiter")),
            (HandProfile(12, (7, 4, 1, 1)), ("Minimum opening", "Short two-suiter")),
            (HandProfile(12, (8, 4, 1, 0)), ("Minimum opening", "Short two-suiter")),
            (HandProfile(12, (9, 4, 0, 0)), ("Minimum opening", "Short two-suiter")),
        )
        for hand, expected in cases:
            with self.subTest(hand=hand):
                self.assertEqual(_hand_type(hand), expected)

    def test_teams_hand_statistics_deduplicate_partners_and_reverse_opponent_score(self) -> None:
        hands = {
            Seat.NORTH: HandProfile(12, (4, 3, 3, 3)),
            Seat.SOUTH: HandProfile(13, (4, 4, 3, 2)),
            Seat.EAST: HandProfile(11, (4, 3, 3, 3)),
            Seat.WEST: HandProfile(11, (4, 3, 3, 3)),
        }
        board = SimpleNamespace(
            board_number=1,
            hand_for=lambda seat: hands[seat],
        )
        result = BoardAuction(board, AuctionResult((), None))
        with patch("bridge_sim.standard_test._team_board_imps", return_value=4):
            statistics = _hand_type_statistics((result,), {1: {}})
        by_type = {(item.strength, item.shape): item for item in statistics}
        self.assertEqual(by_type["Minimum opening", "Balanced"].frequency, 1)
        self.assertEqual(by_type["Minimum opening", "Balanced"].total_imps, 4)
        self.assertEqual(by_type["Below opening", "Balanced"].frequency, 1)
        self.assertEqual(by_type["Below opening", "Balanced"].total_imps, -4)

    def test_teams_report_has_second_statistics_page_and_both_auctions(self) -> None:
        board = _statistics_board(1)
        auction = AuctionResult((), None)
        result = BoardAuction(board, auction, second_auction=auction)
        settings = replace(load_settings(CONFIG), deal_count=1)
        system = load_system(ROOT / "systems/always-pass.toml")
        table = {denomination: {seat: 7 for seat in Seat} for denomination in Denomination}
        document = _report_html(
            settings, system, system, (result,), datetime.now().astimezone(),
            statistics=(), trick_tables={1: table}, opening_statistics=None,
            score_summary=_ReportScoreSummary(0, None, None, 1),
        )
        self.assertIn("Teams results by hand type", document)
        self.assertIn("System 1 gains over System 2", document)
        self.assertIn("Frequency is out of 2 partnership-deals", document)
        self.assertNotIn("System 2 (Always pass): top 10", document)
        self.assertIn("System 1: +0 IMPs", document)
        self.assertIn("Table 1: System 1 NS, System 2 EW", document)
        self.assertIn("Table 2: System 2 NS, System 1 EW", document)
        self.assertEqual(len(HTML(string=document).render().pages), 3)

    def test_teams_hand_type_ranking_uses_top_ten_absolute_totals(self) -> None:
        board = _statistics_board(1)
        result = BoardAuction(board, AuctionResult((), None), second_auction=AuctionResult((), None))
        settings = replace(load_settings(CONFIG), deal_count=1)
        system = load_system(ROOT / "systems/always-pass.toml")
        table = {denomination: {seat: 7 for seat in Seat} for denomination in Denomination}
        statistics = tuple(
            _HandTypeStatistic(f"Category {index:02}", "Shape", 1, -index if index % 2 else index)
            for index in range(1, 13)
        )
        with patch("bridge_sim.standard_test._hand_type_statistics", return_value=statistics):
            document = _report_html(
                settings, system, system, (result,), datetime.now().astimezone(),
                statistics=(), trick_tables={1: table}, opening_statistics=None,
            )
        self.assertIn("Category 12 / Shape", document)
        self.assertIn("Category 11 / Shape", document)
        self.assertNotIn("Category 01 / Shape", document)
        self.assertNotIn("Category 02 / Shape", document)
        self.assertLess(document.index("Category 12 / Shape"), document.index("Category 10 / Shape"))
        self.assertLess(document.index("Category 04 / Shape"), document.index("Category 03 / Shape"))
        self.assertLess(document.index("Category 03 / Shape"), document.index("Category 11 / Shape"))
        self.assertIn('<td class="number gain">+12</td>', document)
        self.assertIn('<td class="number loss">-11</td>', document)
        self.assertIn('<td class="number gain">+12.00</td>', document)
        self.assertIn('<td class="number loss">-11.00</td>', document)
        self.assertEqual(len(HTML(string=document).render().pages), 3)

    def test_report_score_summary_marks_single_deal_interval_unavailable(self) -> None:
        board = _statistics_board(1)
        result = BoardAuction(board, AuctionResult((), None))
        trick_table = {
            denomination: {seat: 7 for seat in Seat}
            for denomination in Denomination
        }
        with patch(
            "bridge_sim.standard_test.calculate_par_result",
            return_value=SimpleNamespace(score_ns=-100),
        ):
            summary = _calculate_report_score_summary(
                (result,),
                {board.board_number: trick_table},
            )

        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary.average_per_deal, 3)
        self.assertIsNone(summary.confidence_low)
        self.assertIsNone(summary.confidence_high)

    def test_long_conditional_seed_list_moves_to_boards(self) -> None:
        settings = replace(load_settings(CONDITIONAL_CONFIG), deal_count=64, scoring_mode="par")
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        result = BoardAuction(_statistics_board(1), AuctionResult((), None))
        trick_table = {
            denomination: {seat: 0 for seat in Seat} for denomination in Denomination
        }
        seeds = tuple(range(1797692000, 1797692064))
        statistics = tuple(
            replace(statistic, occurrences=64, reference_count=64)
            for statistic in _build_report_statistics((), {})
        )
        with patch("bridge_sim.standard_test._board_html", return_value="") as board_html:
            html = _report_html(
                settings, system, system, (result,) * 64, datetime.now().astimezone(),
                statistics=statistics, trick_tables={1: trick_table}, dealer_seeds=seeds,
                opening_statistics=OPENING_STATS,
            )
        self.assertIn("shown on each board and in the deal archive", html)
        self.assertEqual(len(HTML(string=html).render().pages), 1)
        self.assertEqual(board_html.call_count, 64)
        self.assertEqual(board_html.call_args_list[0].kwargs["dealer_seed"], seeds[0])
        self.assertEqual(board_html.call_args_list[-1].kwargs["dealer_seed"], seeds[-1])
        self.assertIn(
            f"Dealer seed: {seeds[0]}",
            _board_html(result, first=True, trick_table=trick_table, dealer_seed=seeds[0]),
        )

    def test_outcome_statistics_cover_dd_contracts_fits_and_passouts(self) -> None:
        boards = tuple(_statistics_board(number) for number in range(1, 5))
        results = (
            BoardAuction(
                boards[0],
                AuctionResult((), Contract(2, Denomination.DIAMONDS, Seat.NORTH)),
            ),
            BoardAuction(
                boards[1],
                AuctionResult((), Contract(4, Denomination.SPADES, Seat.NORTH)),
            ),
            BoardAuction(
                boards[2],
                AuctionResult((), Contract(4, Denomination.HEARTS, Seat.EAST)),
            ),
            BoardAuction(boards[3], AuctionResult((), None)),
        )
        trick_tables = [
            {denomination: {seat: 0 for seat in Seat} for denomination in Denomination}
            for _ in range(3)
        ]
        trick_tables[0][Denomination.DIAMONDS][Seat.NORTH] = 8
        trick_tables[0][Denomination.NOTRUMP][Seat.NORTH] = 9
        trick_tables[0][Denomination.SPADES][Seat.NORTH] = 10
        trick_tables[0][Denomination.HEARTS][Seat.SOUTH] = 10
        trick_tables[1][Denomination.SPADES][Seat.NORTH] = 9
        trick_tables[2][Denomination.HEARTS][Seat.EAST] = 10

        statistics = {
            statistic.label: statistic
            for statistic in _build_report_statistics(
                results,
                {
                    boards[index].board_number: table
                    for index, table in enumerate(trick_tables)
                },
            )
        }

        self.assertEqual(
            (
                statistics["Game or higher bid by declarer"].occurrences,
                statistics["Game or higher bid by declarer"].reference_count,
                statistics["Game or higher bid by declarer"].percentage,
            ),
            (2, 4, 50.0),
        )
        self.assertEqual(
            (
                statistics["Game or higher bid and made double dummy"].occurrences,
                statistics["Game or higher bid and made double dummy"].percentage,
            ),
            (1, 50.0),
        )
        self.assertEqual(
            (
                statistics[
                    "Game available double dummy after stopping in partscore"
                ].occurrences,
                statistics[
                    "Game available double dummy after stopping in partscore"
                ].percentage,
            ),
            (1, 100.0),
        )
        self.assertEqual(
            statistics["Declared outside an available 8+ major fit"].occurrences,
            1,
        )
        self.assertEqual(
            statistics[
                "Played in a trump fit of 6 cards or fewer (Burn's Law)"
            ].occurrences,
            2,
        )
        self.assertEqual(
            (
                statistics[
                    "Declaring side had 26+ HCP but did not bid game"
                ].occurrences,
                statistics[
                    "Declaring side had 26+ HCP but did not bid game"
                ].reference_count,
            ),
            (1, 2),
        )
        self.assertEqual(
            (
                statistics[
                    "Declaring side had 21 or fewer HCP and bid game"
                ].occurrences,
                statistics[
                    "Declaring side had 21 or fewer HCP and bid game"
                ].reference_count,
            ),
            (1, 1),
        )
        self.assertEqual(
            (
                statistics["Bid contract made double dummy"].occurrences,
                statistics["Bid contract made double dummy"].reference_count,
                statistics["Bid contract made double dummy"].percentage,
            ),
            (2, 3, 200 / 3),
        )
        self.assertEqual(
            (
                statistics["Passed out"].occurrences,
                statistics["Passed out"].reference_count,
            ),
            (1, 4),
        )

    def test_auction_classification_and_stronger_declaring_side(self) -> None:
        ranks = "AKQJT98765432"
        tied_hands = {
            Seat.NORTH: CardHand((ranks, "", "", "")),
            Seat.EAST: CardHand(("", ranks, "", "")),
            Seat.SOUTH: CardHand(("", "", ranks, "")),
            Seat.WEST: CardHand(("", "", "", ranks)),
        }
        stronger_ns = {
            **tied_hands,
            Seat.NORTH: CardHand(("AKQJT9876543", "J", "", "")),
            Seat.EAST: CardHand(("2", "AKQT98765432", "", "")),
        }
        stronger_ew = {
            **stronger_ns,
            Seat.NORTH: stronger_ns[Seat.EAST],
            Seat.EAST: stronger_ns[Seat.NORTH],
        }

        def result(
            number: int,
            hands: dict[Seat, CardHand],
            calls: tuple[Call, ...],
            contract: Contract | None,
        ) -> BoardAuction:
            board = PBNBoard(number, Seat.NORTH, Vulnerability.NONE, hands)
            seats = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)
            entries = tuple(
                AuctionEntry(seats[index % 4], call)
                for index, call in enumerate(calls)
            )
            return BoardAuction(board, AuctionResult(entries, contract))

        p = PassCall.PASS
        x = DoubleCall.DOUBLE
        one_club = Bid(1, Denomination.CLUBS)
        one_diamond = Bid(1, Denomination.DIAMONDS)
        one_heart = Bid(1, Denomination.HEARTS)
        results = (
            result(1, stronger_ns, (one_club, one_diamond, one_heart, p, p, p),
                   Contract(1, Denomination.HEARTS, Seat.SOUTH)),
            result(2, stronger_ew, (one_club, x, p, one_diamond, p, p, p),
                   Contract(1, Denomination.DIAMONDS, Seat.WEST)),
            result(3, stronger_ew, (one_club, x, p, p, p),
                   Contract(1, Denomination.CLUBS, Seat.NORTH, 2)),
            result(4, tied_hands, (one_club, p, one_heart, p, p, p),
                   Contract(1, Denomination.HEARTS, Seat.SOUTH)),
            result(5, stronger_ns, (p, p, p, p), None),
        )
        table = {denomination: {seat: 0 for seat in Seat} for denomination in Denomination}
        statistics = _build_report_statistics(
            results, {item.board.board_number: table for item in results},
        )
        by_label = {statistic.label: statistic for statistic in statistics}
        for label, occurrences, reference, percentage in (
            ("Contested auctions", 2, 5, 40.0),
            ("Ambiguous auctions", 1, 5, 20.0),
            ("Uncontested auctions", 1, 5, 20.0),
            ("Passed out", 1, 5, 20.0),
            ("Stronger side declared", 2, 3, 200 / 3),
        ):
            with self.subTest(label=label):
                statistic = by_label[label]
                self.assertEqual(
                    (statistic.occurrences, statistic.reference_count, statistic.percentage),
                    (occurrences, reference, percentage),
                )
        self.assertEqual(
            [statistic.label for statistic in statistics[-5:]],
            ["Contested auctions", "Ambiguous auctions", "Uncontested auctions",
             "Passed out", "Stronger side declared"],
        )

        empty_reference = {
            statistic.label: statistic for statistic in _build_report_statistics(
                (results[3], results[4]), {4: table, 5: table},
            )
        }["Stronger side declared"]
        self.assertEqual(
            (empty_reference.occurrences, empty_reference.reference_count,
             empty_reference.percentage),
            (0, 0, 0.0),
        )

    def test_report_statistics_batch_dds_for_all_deals_and_use_zero_percentages(self) -> None:
        boards = (_statistics_board(1), _statistics_board(2))
        results = (
            BoardAuction(
                boards[0],
                AuctionResult((), Contract(2, Denomination.DIAMONDS, Seat.NORTH)),
            ),
            BoardAuction(boards[1], AuctionResult((), None)),
        )
        trick_table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }

        with patch("bridge_sim.standard_test.TablesPBN4Solver") as solver_class:
            solver_class.return_value.solve_trick_tables.return_value = (
                trick_table,
                trick_table,
            )
            statistics = _calculate_report_statistics(results)

        solver_class.return_value.solve_trick_tables.assert_called_once_with(boards)
        statistics_by_label = {
            statistic.label: statistic for statistic in statistics
        }
        self.assertEqual(
            statistics_by_label["Game or higher bid and made double dummy"].percentage,
            0.0,
        )
        self.assertEqual(
            statistics_by_label[
                "Declaring side had 21 or fewer HCP and bid game"
            ].percentage,
            0.0,
        )
        self.assertEqual(statistics_by_label["Passed out"].occurrences, 1)


if __name__ == "__main__":
    unittest.main()


class SummarizeAuctionPrefixesTests(unittest.TestCase):
    def test_collapses_seats_and_final_calls(self) -> None:
        seats = ("N", "E", "S", "W")
        prefixes = [
            _parse_auction_prefix(
                [f"{seats[(i + k) % 4]}:{call}" for k, call in enumerate(calls)]
            )
            for calls in (("1H", "1S"), ("1H", "2C"))
            for i in range(4)
        ]
        self.assertEqual(
            summarize_auction_prefixes(prefixes), "1H-(1S|2C) (any seat)"
        )

    def test_lists_partial_seats(self) -> None:
        prefixes = [_parse_auction_prefix(["N:1H"]), _parse_auction_prefix(["S:1H"])]
        self.assertEqual(summarize_auction_prefixes(prefixes), "1H (from N/S)")
