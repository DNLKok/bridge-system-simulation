from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
from typing import Callable, Sequence
import unittest
from unittest.mock import Mock, patch

from bridge_sim import (
    AuctionEntry,
    Bid,
    Call,
    Deal,
    DecisionContext,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
    Vulnerability,
    load_system,
)
from bridge_sim.auction import run_auction
from bridge_sim.auction import _legal_calls
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, PBNBoard
from bridge_sim.model_assistant import CallRating, _highest_rated_call, _score_call_ns
from bridge_sim.standard_test import _conditional_dealer_conditions, _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    PublicFitState,
    _context_with_public_signals,
    _parse_condition,
    load_module,
)


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PATH = ROOT / "systems" / "2nt-system.toml"
AUCTION = (
    AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),
    AuctionEntry(Seat.EAST, PassCall.PASS),
)
LEGAL_CALLS: frozenset[Call] = frozenset(
    {
        PassCall.PASS,
        *(
            Bid(level, denomination)
            for level in range(3, 8)
            for denomination in Denomination
        ),
    }
)


def _context(
    hand: HandProfile,
    evaluator: Callable[[Sequence[Call]], Call] | None = None,
) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=AUCTION,
        legal_calls=LEGAL_CALLS,
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
        partner_declarer_simulation_evaluator=evaluator,
    )


def _hcp_capacity(suit_length: int) -> int:
    return (0, 4, 7, 9, 10)[min(suit_length, 4)]


class TwoNTSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(SYSTEM_PATH)
        cls.module = cls.system.modules[0]

    def choose(self, hand: HandProfile) -> Call | None:
        decision = self.module.choose(_context(hand, lambda candidates: candidates[0]))
        return None if decision is None else decision.call

    def test_standalone_system_opens_balanced_20_to_21(self) -> None:
        for hcp, shape, expected in (
            (19, (4, 3, 3, 3), PassCall.PASS),
            (20, (4, 3, 3, 3), Bid(2, Denomination.NOTRUMP)),
            (21, (4, 4, 3, 2), Bid(2, Denomination.NOTRUMP)),
            (20, (5, 3, 3, 2), Bid(2, Denomination.NOTRUMP)),
            (22, (4, 3, 3, 3), PassCall.PASS),
            (20, (5, 4, 3, 1), PassCall.PASS),
        ):
            for auction, seat in (
                ((), Seat.NORTH),
                ((AuctionEntry(Seat.NORTH, PassCall.PASS),), Seat.EAST),
            ):
                with self.subTest(hcp=hcp, shape=shape, auction=auction):
                    context = replace(
                        _context(HandProfile(hcp, shape)),
                        auction=auction,
                        seat=seat,
                        legal_calls=frozenset({PassCall.PASS, Bid(2, Denomination.NOTRUMP)}),
                    )
                    self.assertEqual(self.system.choose_call(context), expected)
                    if expected is not PassCall.PASS:
                        condition = self.module.dealer_call_condition(context, expected)
                        self.assertTrue(condition.selects_call)
                        self.assertTrue(any("hcp(" in item for item in condition.expressions))
                        self.assertTrue(any("shape(" in item for item in condition.expressions))

    def test_imported_conventions_keep_partner_opening_activation(self) -> None:
        for module_id, hand, expected in (
            ("puppet-stayman", HandProfile(5, (4, 3, 2, 4)), Bid(3, Denomination.CLUBS)),
            ("gf-jacoby-3-transfers", HandProfile(5, (5, 3, 3, 2)), Bid(3, Denomination.HEARTS)),
            ("both-minors-3S", HandProfile(5, (3, 1, 5, 4)), Bid(3, Denomination.SPADES)),
            ("lisbon-transfers", HandProfile(5, (6, 3, 2, 2)), Bid(4, Denomination.DIAMONDS)),
        ):
            module = load_module(ROOT / "systems" / "modules" / f"{module_id}.toml")
            with self.subTest(module=module_id):
                decision = module.choose(_context(hand))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, expected)
                self.assertIsNone(module.choose(replace(_context(hand), auction=())))
                self.assertIsNone(module.choose(replace(
                    _context(hand),
                    auction=(AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),
                             AuctionEntry(Seat.EAST, PassCall.PASS),
                             AuctionEntry(Seat.SOUTH, PassCall.PASS)),
                    seat=Seat.WEST,
                )))
                self.assertIsNone(module.choose(replace(
                    _context(hand),
                    auction=(AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),
                             AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)),
                )))

    def test_reusable_responses_after_strong_two_clubs(self) -> None:
        module_path = ROOT / "systems/modules/2nt-responses.toml"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strong-two-club-adapter.toml"
            path.write_text(
                f'''schema_version = 1
kind = "module"
id = "test-adapter"
version = "1.0.0"
name = "Test adapter"
partner_opening_calls = ["2C"]
uncontested_partner_opening = true

[[imports]]
id = "2nt-responses"
version = "1.0.0"
path = "{module_path}"
partner_opening_calls = ["2C"]
after_opening_prefix = ["PASS", "2D", "PASS", "2NT"]
rule_id_prefix = "22-"
strength_ranges = {{ weak = {{ min_hcp = 0, max_hcp = 2 }}, game_forcing = {{ min_hcp = 3, max_hcp = 8 }}, slam_interest = {{ min_hcp = 9 }}, opener = {{ min_hcp = 22, max_hcp = 23 }} }}

[[imports]]
id = "2nt-responses"
version = "1.0.0"
path = "{module_path}"
partner_opening_calls = ["2C"]
after_opening_prefix = ["PASS", "2D", "PASS", "2H", "PASS", "2S", "PASS", "2NT"]
rule_id_prefix = "24-"
strength_ranges = {{ weak = {{ disabled = true }}, game_forcing = {{ min_hcp = 0, max_hcp = 6 }}, slam_interest = {{ min_hcp = 7 }}, opener = {{ min_hcp = 24 }} }}
''',
                encoding="utf-8",
            )
            module = load_module(path)
            system = CompositeBiddingSystem(
                "test-adapter", "1.0.0", "Test adapter",
                (module, load_module(ROOT / "systems/modules/after-partner-limited-the-hand.toml")),
                PassCall.PASS,
            )

            def adapted_context(calls: tuple[str, ...], hand: HandProfile) -> DecisionContext:
                seat = Seat.NORTH
                entries: list[AuctionEntry] = []
                last_bid = None
                last_bidder = None
                for text in calls:
                    call = PassCall.PASS if text == "PASS" else Bid(int(text[0]), Denomination(text[1:]))
                    entries.append(AuctionEntry(seat, call))
                    if isinstance(call, Bid):
                        last_bid, last_bidder = call, seat
                    seat = seat.next
                return DecisionContext(
                    hand=hand, auction=tuple(entries), seat=seat, dealer=Seat.NORTH,
                    legal_calls=_legal_calls(last_bid, last_bidder, 1, seat),
                    vulnerability=Vulnerability.NONE,
                    partner_declarer_simulation_evaluator=lambda candidates: candidates[0],
                )

            prefix_22 = ("2C", "PASS", "2D", "PASS", "2NT", "PASS")
            prefix_24 = ("2C", "PASS", "2D", "PASS", "2H", "PASS", "2S", "PASS", "2NT", "PASS")
            for prefix, cases in (
                (prefix_22, ((2, "PASS"), (3, "3NT"), (8, "3NT"), (9, "4NT"))),
                (prefix_24, ((0, "3NT"), (6, "3NT"), (7, "4NT"))),
            ):
                for hcp, expected in cases:
                    with self.subTest(prefix=prefix, hcp=hcp):
                        context = adapted_context(prefix, HandProfile(hcp, (3, 3, 3, 4)))
                        self.assertEqual(str(system.choose_call(context)), expected)
                        condition = module.dealer_call_condition(
                            context, PassCall.PASS if expected == "PASS" else Bid(int(expected[0]), Denomination(expected[1:])),
                        )
                        self.assertTrue(condition.selects_call)

            for prefix, hcp, expected in ((prefix_22, 3, "3H"), (prefix_24, 0, "3H")):
                context = adapted_context(prefix, HandProfile(hcp, (5, 3, 3, 2)))
                context = replace(context, partner_declarer_simulation_evaluator=None)
                self.assertEqual(str(system.choose_call(context)), expected)

            for prefix, hcp in ((prefix_22, 2), (prefix_22, 3), (prefix_24, 0), (prefix_24, 7)):
                context = adapted_context(prefix, HandProfile(hcp, (2, 2, 2, 7)))
                self.assertEqual(str(system.choose_call(context)), "4H")
                opener = adapted_context(
                    prefix + ("4H", "PASS"), HandProfile(24, (3, 3, 3, 4)),
                )
                opener = replace(opener, simulation_evaluator=lambda candidates: candidates[-1])
                self.assertEqual(str(system.choose_call(opener)), "5C")

            for hcp, expected in ((8, "3NT"), (9, "4C")):
                context = adapted_context(
                    prefix_22 + ("3C", "PASS", "3H", "PASS"),
                    HandProfile(hcp, (4, 2, 2, 5)),
                )
                self.assertEqual(str(system.choose_call(context)), expected)

            for prefix, expected_range in ((prefix_22, (22, 23)), (prefix_24, (24, 37))):
                context = adapted_context(
                    prefix + ("3S", "PASS", "4C", "PASS"), HandProfile(5, (2, 1, 5, 5)),
                )
                state = _context_with_public_signals(context, system.modules, system.fallback)
                self.assertEqual(state.partner_hcp_range, expected_range)
                opener = adapted_context(
                    prefix + ("3S", "PASS"), HandProfile(expected_range[0], (3, 3, 3, 4)),
                )
                dealer = module.dealer_call_condition(opener, Bid(4, Denomination.CLUBS))
                self.assertIn(f"hcp(north) >= {expected_range[0]}", " ".join(dealer.expressions))
                if expected_range[1] != 37:
                    self.assertIn(f"hcp(north) <= {expected_range[1]}", " ".join(dealer.expressions))

            for spades in range(14):
                for hearts in range(14 - spades):
                    for diamonds in range(14 - spades - hearts):
                        shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                        context = adapted_context(prefix_24, HandProfile(0, shape, (0, 0, 0, 0)))
                        context = replace(context, partner_declarer_simulation_evaluator=None)
                        decision = module.choose(context)
                        self.assertIsNotNone(decision, shape)
                        assert decision is not None
                        self.assertNotEqual(decision.call, PassCall.PASS, shape)
                        self.assertFalse(module.dealer_call_condition(context, PassCall.PASS).selects_call, shape)

            unrelated = adapted_context(
                ("2NT", "PASS"), HandProfile(3, (3, 3, 3, 4)),
            )
            self.assertIsNone(module.choose(unrelated))

    def test_weak_major_game_comparisons_and_transfers(self) -> None:
        cases = (
            ((5, 3, 3, 2), (PassCall.PASS, Bid(4, Denomination.SPADES)),
             Bid(4, Denomination.SPADES), Bid(3, Denomination.HEARTS)),
            ((3, 5, 3, 2), (PassCall.PASS, Bid(4, Denomination.HEARTS)),
             Bid(4, Denomination.HEARTS), Bid(3, Denomination.DIAMONDS)),
            ((5, 5, 2, 1),
             (PassCall.PASS, Bid(4, Denomination.SPADES), Bid(4, Denomination.HEARTS)),
             Bid(4, Denomination.HEARTS), Bid(3, Denomination.DIAMONDS)),
            ((5, 5, 2, 1),
             (PassCall.PASS, Bid(4, Denomination.SPADES), Bid(4, Denomination.HEARTS)),
             Bid(4, Denomination.SPADES), Bid(3, Denomination.HEARTS)),
            ((3, 5, 3, 2), (PassCall.PASS, Bid(4, Denomination.HEARTS)),
             PassCall.PASS, PassCall.PASS),
            ((5, 5, 2, 1),
             (PassCall.PASS, Bid(4, Denomination.SPADES), Bid(4, Denomination.HEARTS)),
             PassCall.PASS, PassCall.PASS),
        )
        for shape, expected_candidates, winner, expected_call in cases:
            with self.subTest(shape=shape, winner=winner):
                seen: list[tuple[Call, ...]] = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(candidates))
                    return winner

                decision = self.module.choose(_context(HandProfile(3, shape), evaluate))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, expected_call)
                self.assertEqual(seen, [expected_candidates])

        with self.assertRaisesRegex(RuntimeError, "partner-declarer"):
            self.module.choose(_context(HandProfile(2, (5, 3, 3, 2))))

        candidates = (PassCall.PASS, Bid(4, Denomination.SPADES), Bid(4, Denomination.HEARTS))
        self.assertIs(
            _highest_rated_call(candidates, tuple(CallRating(call, 0.0) for call in candidates)),
            PassCall.PASS,
        )
        self.assertEqual(
            _highest_rated_call(candidates, (
                CallRating(PassCall.PASS, 0.0),
                CallRating(Bid(4, Denomination.SPADES), 1.0),
                CallRating(Bid(4, Denomination.HEARTS), 1.0),
            )),
            Bid(4, Denomination.SPADES),
        )

    def test_public_declarations_unchanged(self) -> None:
        original = replace(
            self.module,
            rules=tuple(
                rule for rule in self.module.rules
                if not rule.simulated_call_map
            ),
        )
        context = _context(HandProfile(1, (5, 3, 3, 2)))
        for call in (
            Bid(3, Denomination.DIAMONDS), Bid(3, Denomination.HEARTS),
            Bid(4, Denomination.HEARTS), Bid(4, Denomination.SPADES),
            PassCall.PASS,
        ):
            with self.subTest(call=call):
                self.assertEqual(
                    self.module.dealer_call_condition(context, call),
                    original.dealer_call_condition(context, call),
                )
                if call is PassCall.PASS:
                    continue
                after = replace(
                    context,
                    auction=(*AUCTION, AuctionEntry(Seat.SOUTH, call),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    seat=Seat.NORTH,
                )
                self.assertEqual(
                    _context_with_public_signals(after, (self.module,)).fit_states,
                    _context_with_public_signals(after, (original,)).fit_states,
                )

    def test_game_simulation_uses_opener_as_declarer(self) -> None:
        table = {
            denomination: {seat: 0 for seat in Seat}
            for denomination in Denomination
        }
        table[Denomination.SPADES][Seat.NORTH] = 10
        table[Denomination.SPADES][Seat.SOUTH] = 7
        self.assertEqual(
            _score_call_ns(
                Bid(4, Denomination.SPADES), table, Vulnerability.NONE,
                Seat.SOUTH, None, AUCTION, Seat.NORTH,
            ),
            420,
        )
        board = PBNBoard(
            5, Seat.NORTH, Vulnerability.NONE,
            {
                Seat.NORTH: CardHand(("KJ5", "AKQJ", "A632", "K5")),
                Seat.EAST: CardHand(("Q", "87542", "Q954", "Q98")),
                Seat.SOUTH: CardHand(("T87642", "3", "J87", "T32")),
                Seat.WEST: CardHand(("A93", "T96", "KT", "AJ764")),
            },
        )
        system = CompositeBiddingSystem(
            "2nt-integration", "1.0.0", "2NT integration",
            (load_module(ROOT / "systems/modules/standard-openings.toml"),
             *self.system.modules),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        with patch(
            "bridge_sim.model_assistant.rate_candidate_calls",
            return_value=(
                CallRating(PassCall.PASS, 0.0),
                CallRating(Bid(4, Denomination.SPADES), 1.0),
            ),
        ) as rate_calls:
            result = run_auction(board, system, opponents, simulation_n=1, simulation_seed=3)
        self.assertIn(AuctionEntry(Seat.SOUTH, Bid(3, Denomination.HEARTS)), result.entries)
        self.assertIn(AuctionEntry(Seat.NORTH, Bid(3, Denomination.SPADES)), result.entries)
        self.assertIn(AuctionEntry(Seat.SOUTH, Bid(4, Denomination.SPADES)), result.entries)
        self.assertIsNotNone(result.contract)
        assert result.contract is not None
        self.assertEqual(result.contract.declarer, Seat.NORTH)
        rate_calls.assert_called_once()
        self.assertEqual(rate_calls.call_args.kwargs["bid_declarer"], Seat.NORTH)
        self.assertEqual(
            rate_calls.call_args.kwargs["candidates"],
            (PassCall.PASS, Bid(4, Denomination.SPADES)),
        )

    def test_priority_and_strength_thresholds(self) -> None:
        expectations = (
            (HandProfile(2, (3, 3, 3, 4)), PassCall.PASS),
            (HandProfile(3, (3, 3, 3, 4)), PassCall.PASS),
            (HandProfile(4, (3, 3, 3, 4)), Bid(3, Denomination.NOTRUMP)),
            (HandProfile(3, (3, 1, 5, 4)), PassCall.PASS),
            (HandProfile(4, (3, 1, 5, 4)), Bid(3, Denomination.SPADES)),
            (HandProfile(9, (3, 3, 4, 3)), Bid(3, Denomination.NOTRUMP)),
            (HandProfile(10, (3, 3, 4, 3)), Bid(4, Denomination.NOTRUMP)),
            (HandProfile(0, (3, 3, 7, 0)), Bid(4, Denomination.SPADES)),
            (HandProfile(0, (3, 3, 0, 7)), Bid(4, Denomination.HEARTS)),
            (HandProfile(3, (3, 3, 7, 0)), Bid(4, Denomination.SPADES)),
            (HandProfile(10, (2, 2, 7, 2)), Bid(4, Denomination.SPADES)),
            (HandProfile(5, (3, 1, 5, 4)), Bid(3, Denomination.SPADES)),
            (HandProfile(3, (6, 3, 2, 2)), PassCall.PASS),
            (HandProfile(4, (6, 3, 2, 2)), Bid(4, Denomination.DIAMONDS)),
            (HandProfile(3, (3, 6, 2, 2)), PassCall.PASS),
            (HandProfile(4, (3, 6, 2, 2)), Bid(4, Denomination.CLUBS)),
            (HandProfile(3, (5, 5, 2, 1)), PassCall.PASS),
            (HandProfile(4, (5, 5, 2, 1)), Bid(3, Denomination.HEARTS)),
            (HandProfile(3, (4, 3, 3, 3)), PassCall.PASS),
            (HandProfile(4, (4, 3, 3, 3)), Bid(3, Denomination.NOTRUMP)),
        )
        for hand, expected in expectations:
            with self.subTest(hand=hand):
                self.assertEqual(self.choose(hand), expected)

    def test_slam_minor_threshold_and_priority(self) -> None:
        cases = (
            (HandProfile(0, (3, 2, 6, 2)), PassCall.PASS),
            (HandProfile(9, (3, 2, 6, 2)), Bid(3, Denomination.NOTRUMP)),
            (HandProfile(10, (3, 2, 6, 2)), Bid(4, Denomination.SPADES)),
            (HandProfile(9, (3, 2, 7, 1)), Bid(4, Denomination.SPADES)),
            (HandProfile(9, (3, 2, 2, 6)), Bid(3, Denomination.NOTRUMP)),
            (HandProfile(10, (3, 2, 2, 6)), Bid(4, Denomination.HEARTS)),
            (HandProfile(9, (3, 2, 1, 7)), Bid(4, Denomination.HEARTS)),
            (HandProfile(10, (4, 1, 6, 2)), Bid(3, Denomination.CLUBS)),
            (HandProfile(10, (1, 0, 6, 6)), Bid(4, Denomination.SPADES)),
        )
        for hand, expected in cases:
            with self.subTest(hand=hand):
                self.assertEqual(self.choose(hand), expected)

    def test_5422_minor_hands_prefer_notrump_to_three_spades(self) -> None:
        for shape in ((2, 2, 5, 4), (2, 2, 4, 5)):
            for hcp, expected in (
                (2, PassCall.PASS),
                (3, PassCall.PASS),
                (4, Bid(3, Denomination.NOTRUMP)),
                (9, Bid(3, Denomination.NOTRUMP)),
                (10, Bid(4, Denomination.NOTRUMP)),
            ):
                with self.subTest(shape=shape, hcp=hcp):
                    self.assertEqual(self.choose(HandProfile(hcp, shape)), expected)

        self.assertEqual(
            self.choose(HandProfile(5, (3, 1, 5, 4))),
            Bid(3, Denomination.SPADES),
        )
        self.assertEqual(
            self.choose(HandProfile(5, (4, 2, 2, 5))),
            Bid(3, Denomination.CLUBS),
        )

    def test_5422_conditional_dealer_constraints(self) -> None:
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for denomination in (Denomination.NOTRUMP, Denomination.SPADES):
            with self.subTest(denomination=denomination), tempfile.TemporaryDirectory() as temp:
                prefix = (
                    *AUCTION, AuctionEntry(Seat.SOUTH, Bid(3, denomination)),
                )
                conditions = _conditional_dealer_conditions(
                    prefix, Seat.NORTH, Vulnerability.NONE, self.system, opponents,
                )
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, conditions,
                ).replace(
                    "generate 100000000", "generate 100000",
                ).replace(
                    "vulnerable none",
                    "vulnerable none\npredeal south ST8, H32, DQJ987, CQT32",
                )
                path = Path(temp) / "condition.dealer"
                path.write_text(script, encoding="utf-8")
                if denomination is Denomination.NOTRUMP:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_response_bids_establish_game_force_and_transfer_fits(self) -> None:
        fits = {
            Bid(4, Denomination.CLUBS): Denomination.HEARTS,
            Bid(4, Denomination.DIAMONDS): Denomination.SPADES,
            Bid(4, Denomination.HEARTS): Denomination.CLUBS,
            Bid(4, Denomination.SPADES): Denomination.DIAMONDS,
        }
        calls: tuple[Call, ...] = (
            PassCall.PASS,
            *(Bid(3, denomination) for denomination in Denomination),
            *(Bid(4, denomination) for denomination in Denomination),
        )
        for call in calls:
            with self.subTest(call=call):
                context = replace(
                    _context(HandProfile(20, (3, 4, 4, 2))),
                    auction=(*AUCTION, AuctionEntry(Seat.SOUTH, call),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    seat=Seat.NORTH,
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
                    if call is PassCall.PASS else AuctionStrength.GAME_FORCING,
                )
                if isinstance(call, Bid) and call in fits:
                    self.assertEqual(
                        state.fit_states[fits[call]].public,
                        PublicFitState.FIT_ESTABLISHED,
                    )

    def test_default_game_force_continues_four_level_transfers(self) -> None:
        cases = (
            (Bid(4, Denomination.CLUBS), Bid(4, Denomination.HEARTS)),
            (Bid(4, Denomination.DIAMONDS), Bid(4, Denomination.SPADES)),
        )
        for transfer, expected in cases:
            with self.subTest(transfer=transfer):
                context = replace(
                    _context(HandProfile(20, (3, 4, 4, 2))),
                    auction=(*AUCTION, AuctionEntry(Seat.SOUTH, transfer),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    seat=Seat.NORTH,
                    legal_calls=frozenset(
                        {PassCall.PASS, *(
                            Bid(level, denomination)
                            for level in range(3, 8)
                            for denomination in Denomination
                            if Bid(level, denomination).order > transfer.order
                        )}
                    ),
                )
                self.assertEqual(self.system.choose_call(context), expected)

    def test_four_level_minor_transfers_simulate_notrump_and_game(self) -> None:
        opponents = load_system(ROOT / "systems/always-pass.toml")
        system = CompositeBiddingSystem(
            "2nt-integration", "1.0.0", "2NT integration",
            (load_module(ROOT / "systems/modules/standard-openings.toml"),
             *self.system.modules),
            PassCall.PASS,
        )
        diamond_hands = {
            Seat.NORTH: CardHand(("KJ5", "AKQJ", "A632", "K5")),
            Seat.EAST: CardHand(("AQ96", "T987", "K4", "AQJ")),
            Seat.SOUTH: CardHand(("T87", "3", "QJT9875", "T9")),
            Seat.WEST: CardHand(("432", "6542", "", "876432")),
        }
        for transfer, minor in (
            (Denomination.HEARTS, Denomination.CLUBS),
            (Denomination.SPADES, Denomination.DIAMONDS),
        ):
            hands = (
                {
                    seat: CardHand((hand.suits[0], hand.suits[1], hand.suits[3], hand.suits[2]))
                    for seat, hand in diamond_hands.items()
                }
                if minor is Denomination.CLUBS else diamond_hands
            )
            board = PBNBoard(1, Seat.NORTH, Vulnerability.NONE, hands)
            candidates = (Bid(4, Denomination.NOTRUMP), Bid(5, minor))
            for winner in candidates:
                with self.subTest(transfer=transfer, winner=winner):
                    ratings = tuple(
                        CallRating(call, 1.0 if call == winner else 0.0)
                        for call in candidates
                    )
                    with patch(
                        "bridge_sim.model_assistant.rate_candidate_calls",
                        return_value=ratings,
                    ) as rate_calls:
                        result = run_auction(
                            board, system, opponents, simulation_n=1, simulation_seed=3,
                        )
                    rate_calls.assert_called_once()
                    self.assertEqual(rate_calls.call_args.kwargs["candidates"], candidates)
                    self.assertEqual(rate_calls.call_args.kwargs["perspective"], Seat.NORTH)
                    self.assertIsNone(rate_calls.call_args.kwargs["bid_declarer"])
                    self.assertEqual(result.entries[2].call, Bid(4, transfer))
                    self.assertEqual(result.entries[4].call, winner)
                    self.assertIsNotNone(result.contract)
                    assert result.contract is not None
                    self.assertEqual(result.contract.declarer, Seat.NORTH)
                    self.assertEqual(result.contract.denomination, winner.denomination)
                    self.assertEqual(result.contract.level, winner.level)
            self.assertEqual(
                _highest_rated_call(
                    candidates, tuple(CallRating(call, 0.0) for call in candidates),
                ),
                candidates[0],
            )

    def test_opener_simulates_minor_suit_games_after_three_spades(self) -> None:
        candidates = (
            Bid(3, Denomination.NOTRUMP),
            Bid(5, Denomination.CLUBS),
            Bid(5, Denomination.DIAMONDS),
        )
        auction = (
            *AUCTION, AuctionEntry(Seat.SOUTH, Bid(3, Denomination.SPADES)),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        context = replace(
            _context(HandProfile(20, (3, 4, 4, 2))),
            auction=auction,
            seat=Seat.NORTH,
        )
        for winner, expected in zip(
            candidates,
            (candidates[0], Bid(4, Denomination.CLUBS), Bid(4, Denomination.DIAMONDS)),
            strict=True,
        ):
            with self.subTest(winner=winner):
                seen: list[tuple[Call, ...]] = []

                def evaluate(calls: Sequence[Call]) -> Call:
                    seen.append(tuple(calls))
                    return winner

                self.assertEqual(
                    self.system.choose_call(replace(context, simulation_evaluator=evaluate)),
                    expected,
                )
                self.assertEqual(seen, [candidates])

        with self.assertRaisesRegex(RuntimeError, "requires a simulation evaluator"):
            self.system.choose_call(context)
        with self.assertRaisesRegex(RuntimeError, "unconfigured call PASS"):
            self.system.choose_call(replace(
                context, simulation_evaluator=Mock(return_value=PassCall.PASS),
            ))
        self.assertEqual(
            _highest_rated_call(candidates, tuple(CallRating(call, 0.0) for call in candidates)),
            candidates[0],
        )
        self.assertEqual(
            _highest_rated_call(candidates, (
                CallRating(candidates[0], 0.0),
                CallRating(candidates[1], 1.0),
                CallRating(candidates[2], 1.0),
            )),
            candidates[1],
        )

    def test_three_spade_rebids_fit_and_auction_integration(self) -> None:
        board = PBNBoard(
            1, Seat.NORTH, Vulnerability.NONE,
            {
                Seat.NORTH: CardHand(("KJ5", "AKQJ", "A632", "K5")),
                Seat.EAST: CardHand(("AQT9", "T987", "KT5", "AJ")),
                Seat.SOUTH: CardHand(("876", "3", "QJ987", "QT32")),
                Seat.WEST: CardHand(("432", "6542", "4", "98764")),
            },
        )
        system = CompositeBiddingSystem(
            "2nt-integration", "1.0.0", "2NT integration",
            (load_module(ROOT / "systems/modules/standard-openings.toml"),
             *self.system.modules),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        candidates = (
            Bid(3, Denomination.NOTRUMP),
            Bid(5, Denomination.CLUBS),
            Bid(5, Denomination.DIAMONDS),
        )
        for winner, rebid, fit in (
            (candidates[0], candidates[0], None),
            (candidates[1], Bid(4, Denomination.CLUBS), Denomination.CLUBS),
            (candidates[2], Bid(4, Denomination.DIAMONDS), Denomination.DIAMONDS),
        ):
            with self.subTest(winner=winner):
                ratings = tuple(
                    CallRating(call, 1.0 if call == winner else 0.0)
                    for call in candidates
                )
                with patch(
                    "bridge_sim.model_assistant.rate_candidate_calls",
                    return_value=ratings,
                ) as rate_calls:
                    result = run_auction(
                        board, system, opponents, simulation_n=1, simulation_seed=3,
                    )
                self.assertEqual(rate_calls.call_count, 1)
                self.assertEqual(rate_calls.call_args.kwargs["candidates"], candidates)
                self.assertEqual(rate_calls.call_args.kwargs["perspective"], Seat.NORTH)
                self.assertIsNone(rate_calls.call_args.kwargs["bid_declarer"])
                self.assertEqual(result.entries[2].call, Bid(3, Denomination.SPADES))
                self.assertEqual(result.entries[4].call, rebid)
                self.assertIsNotNone(result.contract)
                assert result.contract is not None
                self.assertEqual(result.contract.declarer, Seat.NORTH)
                self.assertEqual(result.contract.denomination, winner.denomination)
                self.assertEqual(result.contract.level, winner.level)

                after_rebid = (*result.entries[:5], AuctionEntry(Seat.EAST, PassCall.PASS))
                context = replace(
                    _context(board.hands[Seat.SOUTH].profile),
                    auction=after_rebid,
                )
                state = _context_with_public_signals(context, system.modules)
                for suit in (Denomination.CLUBS, Denomination.DIAMONDS):
                    self.assertEqual(
                        state.fit_states[suit].public is PublicFitState.FIT_ESTABLISHED,
                        suit is fit,
                    )
                if fit is not None:
                    self.assertFalse(state.game_reached)
                script = generate_dealer_script(
                    perspective=Seat.SOUTH, hand=board.hands[Seat.SOUTH],
                    auction=after_rebid, partner_system=system,
                    opponent_system=opponents, dealer=Seat.NORTH,
                    vulnerability=Vulnerability.NONE,
                )
                self.assertIn("north " + str(rebid), script)

    def test_opener_rebids_after_major_transfers(self) -> None:
        cases = (
            ("3H", (3, 4, 3, 3), None, "3S"),
            ("3H", (2, 4, 4, 3), None, "3NT"),
            ("3H", (1, 4, 4, 4), None, "3NT"),
            ("3H", (4, 3, 3, 3), ("K", "A", "A", "K"), "4C"),
            ("3H", (4, 3, 3, 3), ("K", "A", "K", "QJ"), "4D"),
            ("3H", (4, 3, 3, 3), ("K", "K", "QJ", "QJ"), "4H"),
            ("3H", (4, 3, 3, 3), ("A", "QJ", "QJ", "QJ"), "4S"),
            ("3H", (4, 3, 3, 3), ("", "", "", ""), "4S"),
            ("3D", (4, 3, 3, 3), None, "3H"),
            ("3D", (5, 2, 3, 3), None, "3S"),
            ("3D", (4, 2, 4, 3), None, "3NT"),
            ("3D", (4, 1, 4, 4), None, "3NT"),
            ("3D", (3, 4, 3, 3), ("K", "A", "A", "K"), "4C"),
            ("3D", (3, 4, 3, 3), ("K", "A", "K", "QJ"), "4D"),
            ("3D", (3, 4, 3, 3), ("K", "K", "QJ", "QJ"), "4H"),
            ("3D", (3, 4, 3, 3), ("A", "QJ", "QJ", "QJ"), "4H"),
            ("3D", (3, 5, 3, 2), ("A", "QJ", "QJ", "QJ"), "4S"),
            ("3D", (3, 4, 3, 3), ("", "", "", ""), "4H"),
            ("3D", (3, 5, 3, 2), ("", "", "", ""), "4H"),
        )
        for transfer, shape, honors, rebid in cases:
            with self.subTest(transfer=transfer, shape=shape, honors=honors):
                hand = HandProfile(20, shape, suit_honors=honors)
                transfer_bid = Bid(3, Denomination(transfer[1:]))
                auction = (*AUCTION, AuctionEntry(Seat.SOUTH, transfer_bid),
                           AuctionEntry(Seat.WEST, PassCall.PASS))
                context = replace(
                    _context(hand),
                    auction=auction,
                    seat=Seat.NORTH,
                    legal_calls=frozenset(
                        {PassCall.PASS, *(
                            Bid(level, denomination)
                            for level in range(3, 8)
                            for denomination in Denomination
                            if Bid(level, denomination).order > transfer_bid.order
                        )}
                    ),
                )
                expected = Bid(int(rebid[0]), Denomination(rebid[1:]))
                self.assertEqual(self.system.choose_call(context), expected)

        with self.assertRaisesRegex(ValueError, "suit honors"):
            self.module.choose(replace(
                _context(HandProfile(20, (4, 3, 3, 3))),
                auction=(*AUCTION, AuctionEntry(Seat.SOUTH, Bid(3, Denomination.HEARTS)),
                         AuctionEntry(Seat.WEST, PassCall.PASS)),
                seat=Seat.NORTH,
            ))

    def test_three_club_continuations(self) -> None:
        cases = (
            (("3C",), HandProfile(20, (5, 2, 3, 3)), "3S"),
            (("3C",), HandProfile(20, (2, 5, 3, 3)), "3H"),
            (("3C",), HandProfile(20, (4, 3, 4, 2)), "3D"),
            (("3C",), HandProfile(20, (3, 4, 4, 2)), "3D"),
            (("3C",), HandProfile(20, (4, 4, 3, 2)), "3D"),
            (("3C",), HandProfile(20, (3, 3, 4, 3)), "3NT"),
            (("3C", "3D"), HandProfile(7, (4, 3, 4, 2)), "3H"),
            (("3C", "3D"), HandProfile(7, (3, 4, 4, 2)), "3S"),
            (("3C", "3D"), HandProfile(7, (4, 4, 4, 1)), "4D"),
            (("3C", "3D"), HandProfile(7, (3, 3, 5, 2)), "3NT"),
            (("3C", "3D", "4D"), HandProfile(20, (3, 4, 4, 2)), "4H"),
            (("3C", "3D", "4D"), HandProfile(20, (4, 3, 4, 2)), "4S"),
            (("3C", "3D", "4D"), HandProfile(20, (4, 4, 3, 2), (7, 4, 5, 4)), "4S"),
            (("3C", "3D", "4D"), HandProfile(20, (4, 4, 3, 2), (4, 7, 5, 4)), "4H"),
            (("3C", "3D", "4D"), HandProfile(20, (4, 4, 3, 2), (5, 5, 5, 5)), "4H"),
            (("3C", "3H"), HandProfile(10, (4, 3, 4, 2)), "4H"),
            (("3C", "3H"), HandProfile(10, (4, 3, 5, 1)), "4H"),
            (("3C", "3H"), HandProfile(10, (4, 2, 2, 5)), "4C"),
            (("3C", "3H"), HandProfile(10, (4, 2, 5, 2)), "4D"),
            (("3C", "3H"), HandProfile(9, (4, 2, 5, 2)), "3NT"),
            (("3C", "3H"), HandProfile(10, (4, 2, 4, 3)), "3NT"),
            (("3C", "3S"), HandProfile(10, (3, 4, 4, 2)), "4S"),
            (("3C", "3S"), HandProfile(10, (3, 4, 5, 1)), "4S"),
            (("3C", "3S"), HandProfile(10, (2, 4, 2, 5)), "4C"),
            (("3C", "3S"), HandProfile(10, (2, 4, 5, 2)), "4D"),
            (("3C", "3S"), HandProfile(9, (2, 4, 5, 2)), "3NT"),
        )
        for calls, hand, expected in cases:
            with self.subTest(calls=calls, hand=hand):
                auction = list(AUCTION)
                for index, call in enumerate(calls):
                    seat = Seat.SOUTH if index % 2 == 0 else Seat.NORTH
                    auction.extend((
                        AuctionEntry(seat, Bid(int(call[0]), Denomination(call[1:]))),
                        AuctionEntry(seat.next, PassCall.PASS),
                    ))
                context = replace(
                    _context(hand), auction=tuple(auction),
                    seat=Seat.NORTH if len(calls) % 2 else Seat.SOUTH,
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    Bid(int(expected[0]), Denomination(expected[1:])),
                )

        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            self.module.choose(replace(
                _context(HandProfile(20, (4, 4, 3, 2))),
                auction=(
                    *AUCTION, AuctionEntry(Seat.SOUTH, Bid(3, Denomination.CLUBS)),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                    AuctionEntry(Seat.NORTH, Bid(3, Denomination.DIAMONDS)),
                    AuctionEntry(Seat.EAST, PassCall.PASS),
                    AuctionEntry(Seat.SOUTH, Bid(4, Denomination.DIAMONDS)),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                ),
                seat=Seat.NORTH,
            ))

    def test_three_club_major_fits_and_full_auctions(self) -> None:
        system = CompositeBiddingSystem(
            "2nt-integration", "1.0.0", "2NT integration",
            (load_module(ROOT / "systems/modules/standard-openings.toml"),
             *self.system.modules),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for opener, responder, expected_bids, fit in (
            (HandProfile(20, (4, 4, 3, 2), (7, 4, 5, 4)),
             HandProfile(10, (4, 4, 4, 1)), ("2NT", "3C", "3D", "4D", "4S"),
             Denomination.SPADES),
            (HandProfile(20, (4, 4, 3, 2), (4, 7, 5, 4)),
             HandProfile(10, (4, 4, 4, 1)), ("2NT", "3C", "3D", "4D", "4H"),
             Denomination.HEARTS),
            (HandProfile(20, (5, 2, 3, 3)),
             HandProfile(7, (3, 4, 5, 1)), ("2NT", "3C", "3S", "4S"),
             Denomination.SPADES),
            (HandProfile(20, (2, 5, 3, 3)),
             HandProfile(7, (4, 3, 5, 1)), ("2NT", "3C", "3H", "4H"),
             Denomination.HEARTS),
            (HandProfile(20, (4, 3, 4, 2)),
             HandProfile(7, (4, 3, 5, 1)), ("2NT", "3C", "3D", "3H", "3S", "4S"),
             None),
            (HandProfile(20, (3, 4, 4, 2)),
             HandProfile(7, (3, 4, 5, 1)), ("2NT", "3C", "3D", "3S", "4H"),
             None),
            (HandProfile(20, (4, 3, 4, 2)),
             HandProfile(7, (3, 4, 5, 1)), ("2NT", "3C", "3D", "3S", "3NT"),
             None),
            (HandProfile(20, (3, 3, 4, 3)),
             HandProfile(7, (4, 4, 4, 1)), ("2NT", "3C", "3NT"), None),
        ):
            with self.subTest(expected_bids=expected_bids):
                other = HandProfile(3, (3, 3, 3, 4))
                deal = Deal({Seat.NORTH: opener, Seat.SOUTH: responder,
                             Seat.EAST: other, Seat.WEST: other})
                choose = CompositeBiddingSystem._choose_call_from_context

                def choose_with_simulation(owner: CompositeBiddingSystem, context: DecisionContext) -> Call:
                    def simulate(candidates: Sequence[Call]) -> Call:
                        self.assertEqual(tuple(map(str, candidates)), (
                            ("3NT", "4S") if expected_bids[-1] == "4S" else ("3NT", "4H")
                        ))
                        return next(call for call in candidates if str(call) == expected_bids[-1])

                    decision = choose(owner, replace(context, simulation_evaluator=simulate))
                    assert isinstance(decision, (Bid, PassCall, DoubleCall))
                    return decision

                with patch.object(CompositeBiddingSystem, "_choose_call_from_context", choose_with_simulation):
                    result = run_auction(deal, system, opponents)
                bids = tuple(str(entry.call) for entry in result.entries
                             if isinstance(entry.call, Bid))
                self.assertEqual(bids, expected_bids)
                if fit is not None:
                    state = _context_with_public_signals(
                        replace(_context(responder), auction=result.entries, seat=Seat.SOUTH),
                        system.modules,
                    )
                    self.assertEqual(state.fit_states[fit].public, PublicFitState.FIT_ESTABLISHED)

    def test_major_transfer_rebids_confirm_only_actual_fits(self) -> None:
        cases = (
            (Denomination.HEARTS, "3S", Denomination.SPADES, True),
            (Denomination.HEARTS, "3NT", Denomination.SPADES, False),
            (Denomination.HEARTS, "4C", Denomination.SPADES, True),
            (Denomination.HEARTS, "4D", Denomination.SPADES, True),
            (Denomination.HEARTS, "4H", Denomination.SPADES, True),
            (Denomination.HEARTS, "4S", Denomination.SPADES, True),
            (Denomination.DIAMONDS, "3H", Denomination.HEARTS, True),
            (Denomination.DIAMONDS, "3S", Denomination.HEARTS, False),
            (Denomination.DIAMONDS, "3NT", Denomination.HEARTS, False),
            (Denomination.DIAMONDS, "4C", Denomination.HEARTS, True),
            (Denomination.DIAMONDS, "4D", Denomination.HEARTS, True),
            (Denomination.DIAMONDS, "4H", Denomination.HEARTS, True),
            (Denomination.DIAMONDS, "4S", Denomination.HEARTS, True),
        )
        for transfer, rebid, major, fit in cases:
            with self.subTest(transfer=transfer, rebid=rebid):
                context = replace(
                    _context(HandProfile(5, (5, 3, 3, 2))),
                    auction=(
                        *AUCTION, AuctionEntry(Seat.SOUTH, Bid(3, transfer)),
                        AuctionEntry(Seat.WEST, PassCall.PASS),
                        AuctionEntry(Seat.NORTH, Bid(int(rebid[0]), Denomination(rebid[1:]))),
                        AuctionEntry(Seat.EAST, PassCall.PASS),
                    ),
                    seat=Seat.SOUTH,
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(
                    state.fit_states[major].public is PublicFitState.FIT_ESTABLISHED,
                    fit,
                )

    def test_ace_or_king_condition_dealer_and_validation(self) -> None:
        condition = _parse_condition(
            {"suit": "clubs", "has_ace_or_king": True}, 0, {}
        )
        self.assertIn("hascard(south, AC)", condition.dealer_expression(Seat.SOUTH) or "")
        self.assertIn("hascard(south, KC)", condition.dealer_expression(Seat.SOUTH) or "")
        for invalid in (
            {"has_ace_or_king": True},
            {"suit": "clubs", "has_ace_or_king": "yes"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _parse_condition(invalid, 0, {})

    def test_balanced_four_card_major_notrump_and_empty_doubleton(self) -> None:
        expectations = (
            (
                HandProfile(10, (4, 3, 3, 3), (3, 2, 2, 3)),
                Bid(4, Denomination.NOTRUMP),
            ),
            (
                HandProfile(9, (4, 3, 3, 3), (3, 2, 2, 2)),
                Bid(3, Denomination.NOTRUMP),
            ),
            (
                HandProfile(10, (4, 3, 2, 4), (3, 3, 0, 4)),
                Bid(3, Denomination.CLUBS),
            ),
            (
                HandProfile(10, (4, 3, 2, 4), (3, 3, 1, 3)),
                Bid(4, Denomination.NOTRUMP),
            ),
            (
                HandProfile(10, (5, 3, 2, 3), (5, 2, 1, 2)),
                Bid(3, Denomination.HEARTS),
            ),
        )
        for hand, expected in expectations:
            with self.subTest(hand=hand):
                self.assertEqual(self.choose(hand), expected)

    def test_max_suit_hcp_condition_requires_suit_profile(self) -> None:
        condition = _parse_condition(
            {
                "suit": "diamonds",
                "min_suit_length": 2,
                "max_suit_length": 2,
                "max_suit_hcp": 0,
            },
            0,
            {},
        )
        self.assertTrue(condition.matches(_context(HandProfile(0, (3, 4, 2, 4), (0, 0, 0, 0)))))
        self.assertFalse(condition.matches(_context(HandProfile(1, (3, 4, 2, 4), (0, 0, 1, 0)))))
        self.assertIn(
            "(hcp(south, diamonds) <= 0)",
            condition.dealer_expression(Seat.SOUTH) or "",
        )
        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            condition.matches(_context(HandProfile(0, (3, 4, 2, 4))))

    def test_every_shape_strength_and_zero_hcp_class_has_a_bid(self) -> None:
        uncovered: list[
            tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
        ] = []
        for shape in (
            (spades, hearts, diamonds, clubs)
            for spades in range(14)
            for hearts in range(14)
            for diamonds in range(14)
            for clubs in range(14)
            if spades + hearts + diamonds + clubs == 13
        ):
            hcp_classes: dict[
                tuple[str, tuple[bool, ...]], tuple[int, int, int, int]
            ] = {}
            capacities = (
                _hcp_capacity(shape[0]),
                _hcp_capacity(shape[1]),
                _hcp_capacity(shape[2]),
                _hcp_capacity(shape[3]),
            )
            for spades_hcp, hearts_hcp, diamonds_hcp, clubs_hcp in product(
                range(capacities[0] + 1),
                range(capacities[1] + 1),
                range(capacities[2] + 1),
                range(capacities[3] + 1),
            ):
                suit_hcp = (spades_hcp, hearts_hcp, diamonds_hcp, clubs_hcp)
                total_hcp = sum(suit_hcp)
                if total_hcp > 37:
                    continue
                strength = (
                    "weak" if total_hcp <= 3 else "game" if total_hcp <= 9 else "slam"
                )
                zero_suits = tuple(points == 0 for points in suit_hcp)
                hcp_classes.setdefault((strength, zero_suits), suit_hcp)

            for suit_hcp in hcp_classes.values():
                hand = HandProfile(sum(suit_hcp), shape, suit_hcp)
                if self.choose(hand) is None:
                    uncovered.append((shape, suit_hcp))

        self.assertFalse(uncovered, uncovered[:10])


if __name__ == "__main__":
    unittest.main()
