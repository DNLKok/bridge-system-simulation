import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple[Call, ...], hand: HandProfile) -> DecisionContext:
    seat = Seat.NORTH
    auction = []
    current_bid = None
    bidder = None
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid = call
            bidder = seat
        seat = seat.next
    return DecisionContext(
        hand=hand, auction=tuple(auction),
        legal_calls=_legal_calls(current_bid, bidder, 1, seat),
        seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
    )


def sequence(*calls: str, passed: bool = False) -> tuple[Call, ...]:
    earlier = (PassCall.PASS, PassCall.PASS) if passed else ()
    result: tuple[Call, ...] = (*earlier, bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS)
    for call in calls:
        result += (bid(call), PassCall.PASS)
    return result


class DutchOneClubOneDiamondTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/dutch-doubleton.toml")

    def assert_decision(self, calls: tuple[Call, ...], hcp: int, shape: tuple[int, int, int, int], expected: str) -> None:
        decision = self.module.choose(context(calls, HandProfile(hcp, shape)))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), expected)

    def test_game_force_bids_longer_diamonds_before_major(self) -> None:
        opening = (bid("1C"), PassCall.PASS)
        for hcp, shape, expected in (
            (11, (0, 4, 5, 4), "1H"),
            (12, (0, 4, 5, 4), "1D"),
            (12, (4, 0, 5, 4), "1D"),
            (12, (4, 4, 5, 0), "1D"),
            (12, (0, 5, 6, 2), "1D"),
            (12, (0, 5, 5, 3), "1H"),
            (12, (5, 0, 5, 3), "1S"),
            (12, (0, 6, 5, 2), "1H"),
        ):
            with self.subTest(hcp=hcp, shape=shape):
                self.assertEqual(self.module.choose(context(opening, HandProfile(hcp, shape))).call, bid(expected))

    def test_dealer_respects_game_force_diamond_priority(self) -> None:
        turn = context((bid("1C"), PassCall.PASS), HandProfile(12, (1, 4, 5, 3)))
        for response, expected in (("1D", True), ("1H", False)):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as directory:
                condition = self.module.dealer_call_condition(turn, bid(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", "vulnerable none\npredeal south S2, HAKT9, DKQ987, C987",
                )
                path = Path(directory) / "walsh.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_weak_diamond_club_response_and_major_rebids(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for passed in (False, True):
            before = (PassCall.PASS, PassCall.PASS) if passed else ()
            opening = (*before, bid("1C"), PassCall.PASS)
            for hcp, shape, expected in (
                (4, (2, 2, 5, 4), "1D"),
                (0, (1, 2, 5, 5), "1D"),
                (5, (1, 2, 6, 4), "1D"),
                (7, (1, 2, 6, 4), "1D"),
                (5, (1, 1, 5, 6), "2NT"),
                (8, (1, 2, 6, 4), "2D"),
            ):
                with self.subTest(passed=passed, hcp=hcp, shape=shape):
                    self.assertEqual(system.choose_call(context(opening, HandProfile(hcp, shape))), bid(expected))

            for rebid in ("1H", "1S"):
                for hcp, shape in ((0, (2, 2, 5, 4)), (7, (4, 0, 5, 4))):
                    with self.subTest(passed=passed, rebid=rebid, hcp=hcp, shape=shape):
                        self.assertEqual(
                            system.choose_call(context(sequence(rebid, passed=passed), HandProfile(hcp, shape))),
                            bid("2C"),
                        )

    def test_weak_diamond_club_after_one_notrump(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cases = [
            (hcp, shape, "PASS")
            for hcp in range(8)
            for shape in ((2, 2, 5, 4), (3, 1, 5, 4), (1, 2, 5, 5))
        ]
        cases.extend((
            (5, (1, 2, 6, 4), "3C"),
            (6, (1, 2, 6, 4), "3D"),
            (7, (1, 2, 6, 4), "3C"),
        ))
        for hcp, shape, expected in cases:
            for passed in (False, True):
                with self.subTest(hcp=hcp, shape=shape, passed=passed):
                    decision = system.choose_call(context(sequence("1NT", passed=passed), HandProfile(hcp, shape)))
                    self.assertEqual(str(decision), expected)

        for hcp, expected in ((5, "PASS"), (7, "3S")):
            with self.subTest(hcp=hcp, continuation=True):
                decision = system.choose_call(context(sequence("1NT", "3C", "3D"), HandProfile(hcp, (1, 2, 6, 4))))
                self.assertEqual(str(decision), expected)

    def test_generic_invitation_matches_one_notrump_opening(self) -> None:
        standard = load_system(ROOT / "systems/standard-stayman-jacoby.toml")
        dutch = load_system(ROOT / "systems/dutch-doubleton.toml")
        for suffix, shape in (
            (("2NT",), (4, 4, 3, 2)),
            (("3D",), (2, 4, 4, 3)),
            (("2C", "2H", "2S"), (4, 4, 3, 2)),
            (("2C", "2H", "2S"), (2, 4, 4, 3)),
        ):
            expected: list[tuple[str, ...]] = []

            def evaluate(candidates: Sequence[Call]) -> Call:
                expected.append(tuple(str(call) for call in candidates))
                return candidates[-1]

            standard_calls: tuple[Call, ...] = (bid("1NT"), PassCall.PASS)
            for call in suffix:
                standard_calls += (bid(call), PassCall.PASS)
            standard_result = standard.choose_call(replace(
                context(standard_calls, HandProfile(16, shape)),
                simulation_evaluator=evaluate,
                opposite_hcp_simulation_evaluator=lambda calls, _bounds: evaluate(calls),
            ))
            self.assertEqual(len(expected), 1)

            for prefix, hcp in ((("1NT",), 18), (("1H", "1S", "1NT"), 13)):
                for passed in (False, True):
                    with self.subTest(suffix=suffix, shape=shape, prefix=prefix, passed=passed):
                        actual: list[tuple[str, ...]] = []

                        def evaluate_dutch(candidates: Sequence[Call]) -> Call:
                            actual.append(tuple(str(call) for call in candidates))
                            return candidates[-1]

                        result = dutch.choose_call(replace(
                            context(sequence(*prefix, *suffix, passed=passed), HandProfile(hcp, shape)),
                            simulation_evaluator=evaluate_dutch,
                            opposite_hcp_simulation_evaluator=lambda calls, _bounds: evaluate_dutch(calls),
                        ))
                        self.assertEqual(result, standard_result)
                        self.assertEqual(actual, expected)

    def test_invitational_three_major_confirms_fit_after_notrump_rebids(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for prefix, hcp in ((("1NT",), 6), (("1H", "1S", "1NT"), 11)):
            for passed in (False, True):
                for response, rebid, invitation, suit, shape, minimum in (
                    ("2D", "2H", "2NT", Denomination.HEARTS, (2, 5, 1, 5), 3),
                    ("2H", "2S", "2NT", Denomination.SPADES, (5, 2, 1, 5), 3),
                    ("2C", "2H", "2S", Denomination.SPADES, (4, 3, 3, 3), 4),
                ):
                    with self.subTest(prefix=prefix, passed=passed, suit=suit):
                        calls = sequence(*prefix, response, rebid, invitation, f"3{suit.value}", passed=passed)
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(candidates: Sequence[Call]) -> Call:
                            seen.append(tuple(candidates))
                            return bid(f"4{suit.value}")

                        ctx = replace(context(calls, HandProfile(hcp, shape)), simulation_evaluator=evaluate)
                        state = _context_with_public_signals(ctx, system.modules, system.fallback)
                        self.assertEqual(state.fit_states[suit].public, PublicFitState.FIT_ESTABLISHED)
                        self.assertEqual(state.fit_states[suit].partner_length.minimum, minimum)
                        self.assertEqual(system.choose_call(ctx), bid(f"4{suit.value}"))
                        self.assertEqual(seen, [(PassCall.PASS, bid(f"4{suit.value}"))])

    def test_strong_club_rebid_simulates_specified_contracts(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        expected = (PassCall.PASS, bid("3C"), bid("3NT"), bid("5C"))
        for selected in expected:
            with self.subTest(selected=selected):
                seen: list[tuple[Call, ...]] = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(candidates))
                    return selected

                decision = system.choose_call(replace(
                    context(sequence("2NT"), HandProfile(5, (3, 4, 2, 4))),
                    simulation_evaluator=evaluate,
                ))
                self.assertEqual(decision, selected)
                self.assertEqual(seen, [expected])

    def test_two_heart_rebid_uses_invitation_with_actual_fit(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        system = replace(system, modules=tuple(
            module for module in system.modules if module.module_id != "pass-blast-invite"
        ))
        for shape, expected_candidates, expected_call in (
            ((3, 3, 3, 4), ("PASS", "3NT", "4H"), "3H"),
            ((3, 2, 4, 4), ("PASS", "3NT"), "3NT"),
        ):
            with self.subTest(shape=shape):
                seen: list[tuple[str, ...]] = []

                def evaluate(candidates: Sequence[Call], bounds: tuple[int, int]) -> Call:
                    self.assertEqual(bounds, (5, 7))
                    seen.append(tuple(str(call) for call in candidates))
                    return candidates[-1]

                decision = system.choose_call(replace(
                    context(sequence("1H", "2H"), HandProfile(12, shape)),
                    opposite_hcp_simulation_evaluator=evaluate,
                ))
                self.assertEqual(str(decision), expected_call)
                self.assertEqual(seen, [expected_candidates])

    def test_opener_rebids_and_priority(self) -> None:
        cases = (
            (12, (4, 3, 3, 3), "1H"), (14, (2, 3, 3, 5), "1H"),
            (15, (4, 4, 0, 5), "1H"), (18, (4, 4, 1, 4), "1H"),
            (15, (4, 2, 2, 5), "1S"),
            (18, (4, 3, 2, 4), "1NT"), (19, (3, 3, 3, 4), "1NT"),
            (15, (2, 2, 4, 5), "2C"), (16, (2, 2, 4, 5), "2D"),
            (14, (1, 2, 4, 6), "2C"), (15, (1, 2, 4, 6), "3C"),
            (16, (1, 2, 4, 6), "2D"), (18, (1, 2, 4, 6), "2D"),
            (14, (2, 2, 2, 7), "2C"), (15, (2, 2, 2, 7), "3C"),
            (17, (2, 2, 2, 7), "3C"), (18, (2, 2, 2, 7), "2NT"),
        )
        for passed in (False, True):
            for hcp, shape, expected in cases:
                with self.subTest(passed=passed, hcp=hcp, shape=shape):
                    self.assert_decision(sequence(passed=passed), hcp, shape, expected)

    def test_responder_after_one_spade(self) -> None:
        cases = (
            (5, (4, 2, 4, 3), "PASS"), (6, (4, 2, 4, 3), "2S"),
            (9, (4, 2, 6, 1), "2S"), (10, (4, 4, 3, 2), "3S"),
            (11, (4, 4, 3, 2), "3S"), (9, (2, 2, 6, 3), "2D"),
            (10, (2, 2, 6, 3), "2D"), (9, (2, 3, 5, 3), "2C"),
            (5, (2, 3, 6, 2), "PASS"), (6, (2, 3, 6, 2), "1NT"),
            (9, (2, 3, 5, 3), "2C"), (10, (2, 3, 5, 3), "2NT"),
            (12, (2, 3, 5, 3), "2H"),
        )
        for passed in (False, True):
            for hcp, shape, expected in cases:
                with self.subTest(passed=passed, hcp=hcp, shape=shape):
                    self.assert_decision(sequence("1S", passed=passed), hcp, shape, expected)

    def test_responder_after_one_heart(self) -> None:
        cases = (
            (6, (4, 4, 3, 2), "1NT"), (11, (4, 4, 3, 2), "1NT"),
            (5, (2, 5, 4, 2), "2H"), (7, (2, 5, 4, 2), "2H"),
            (9, (1, 2, 6, 4), "2D"), (11, (1, 2, 6, 4), "2D"),
            (8, (1, 2, 6, 4), "2C"), (0, (1, 3, 5, 4), "2C"),
            (7, (2, 4, 4, 3), "PASS"), (8, (2, 4, 4, 3), "1S"),
            (12, (4, 4, 3, 2), "1S"), (3, (2, 3, 4, 4), "1S"),
        )
        for passed in (False, True):
            for hcp, shape, expected in cases:
                with self.subTest(passed=passed, hcp=hcp, shape=shape):
                    self.assert_decision(sequence("1H", passed=passed), hcp, shape, expected)

    def test_opener_after_one_heart_one_spade(self) -> None:
        cases = (
            (12, (4, 3, 3, 3), "1NT"), (14, (2, 3, 3, 5), "1NT"),
            (15, (3, 4, 1, 5), "2C"), (16, (3, 4, 1, 5), "2H"),
            (15, (4, 4, 1, 4), "2D"), (16, (4, 4, 1, 4), "2S"),
            (15, (4, 4, 0, 5), "2D"), (16, (4, 4, 0, 5), "2S"),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                self.assert_decision(sequence("1H", "1S"), hcp, shape, expected)

    def test_one_notrump_rebid_ranges_and_opener_strength(self) -> None:
        balanced = (3, 3, 4, 3)
        for hcp, expected in ((6, "2NT"), (7, "3NT"), (11, "3NT"), (12, "3NT")):
            with self.subTest(hcp=hcp):
                self.assert_decision(sequence("1NT"), hcp, balanced, expected)
        diamonds = (3, 2, 6, 2)
        for hcp, expected in ((5, "PASS"), (7, "3NT"), (11, "3NT"), (12, "4D")):
            with self.subTest(hcp=hcp):
                self.assert_decision(sequence("1NT", "3C", "3D"), hcp, diamonds, expected)
        for hcp, expected in ((18, "3S"), (19, "2NT")):
            self.assert_decision(sequence("1NT", "2H"), hcp, (4, 3, 2, 4), expected)
        for hcp, expected in ((18, "3H"), (19, "2NT")):
            self.assert_decision(sequence("1NT", "2D"), hcp, (3, 4, 2, 4), expected)

    def test_one_notrump_opening_is_unchanged(self) -> None:
        original = load_module(ROOT / "systems/modules/1nt-system.toml")
        for hcp, expected in ((8, "2NT"), (9, "3NT")):
            ctx = context((bid("1NT"), PassCall.PASS), HandProfile(hcp, (3, 3, 4, 3)))
            decision = original.choose(ctx)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(str(decision.call), expected)
            self.assertIsNone(self.module.choose(ctx))
        for hcp in (15, 16):
            ctx = context(
                (bid("1NT"), PassCall.PASS, bid("2NT"), PassCall.PASS),
                HandProfile(hcp, (4, 3, 2, 4)),
            )
            self.assertIsNone(original.choose(ctx))

    def test_invalid_import_adaptations_are_rejected(self) -> None:
        module_path = ROOT / "systems/modules/1nt-system.toml"
        parent = f'''\
schema_version = 1
kind = "module"
id = "test"
version = "1.0.0"
name = "Test"
partner_opening_calls = ["1C"]
uncontested_partner_opening = true
[[imports]]
id = "1nt-system"
version = "1.6.0"
path = "{module_path}"
'''
        cases = (
            ('after_opening_prefix = ["PASS", "1D", "PASS", "1NT"]', "both"),
            ('partner_opening_calls = ["1C"]\nafter_opening_prefix = ["PASS", "1D"]', "cannot adapt"),
            ('strength_ranges = { Unknown = { min_hcp = 1 } }', "lacks overridden"),
            ('rule_hcp_ranges = { unknown = { min_hcp = 1 } }', "unknown rules"),
            ('rule_id_prefix = ""', "non-empty string"),
            ('rule_id_prefix = 42', "non-empty string"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parent.toml"
            for extra, error in cases:
                with self.subTest(error=error):
                    path.write_text(parent + extra + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        load_module(path)
            adapted = parent + 'partner_opening_calls = ["1C"]\nafter_opening_prefix = ["PASS", "1D", "PASS", "1NT"]\n'
            repeated = adapted[adapted.index("[[imports]]"):]
            path.write_text(adapted + repeated, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "more than once"):
                load_module(path)
            path.write_text(
                adapted + 'rule_id_prefix = "same-"\n'
                + repeated + 'rule_id_prefix = "same-"\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "more than once"):
                load_module(path)

    def test_direct_club_raises(self) -> None:
        for passed in (False, True):
            before = (PassCall.PASS, PassCall.PASS) if passed else ()
            for hcp in (12, 19):
                for response, expected, contracts in (
                    ("2NT", "3NT", ("3C", "5C", "3NT")),
                    ("2NT", "5C", ("3C", "5C", "3NT")),
                    ("3C", "5C", ("PASS", "3NT", "5C")),
                ):
                    calls = (*before, bid("1C"), PassCall.PASS, bid(response), PassCall.PASS)
                    ctx = context(calls, HandProfile(hcp, (3, 3, 3, 4)))
                    candidates: list[tuple[str, ...]] = []
                    def evaluate(options: Sequence[Call]) -> Call:
                        choices = tuple(options)
                        candidates.append(tuple(str(call) for call in choices))
                        return bid(expected)
                    decision = self.module.choose(replace(ctx, simulation_evaluator=evaluate))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), expected)
                    self.assertEqual(candidates, [contracts])
            calls = (*before, bid("1C"), PassCall.PASS, bid("2NT"), PassCall.PASS, bid("3C"), PassCall.PASS)
            self.assert_decision(calls, 0, (1, 2, 4, 6), "PASS")

    def test_reused_notrump_boundaries_and_continuations(self) -> None:
        original = load_module(ROOT / "systems/modules/1nt-system.toml")
        for passed in (False, True):
            earlier = (PassCall.PASS, PassCall.PASS) if passed else ()
            opening = (*earlier, bid("1NT"), PassCall.PASS)
            for module, initial, weak, invite, slam, minimum, maximum in (
                (original, opening, 7, 8, 15, 15, 16),
                (self.module, sequence("1NT", passed=passed), 5, 6, 12, 18, 19),
                (self.module, sequence("1H", "1S", "1NT", passed=passed), 10, 11, 18, 12, 13),
            ):
                def check(suffix: tuple[str, ...], hcp: int, shape: tuple[int, int, int, int], expected: str) -> None:
                    calls = initial + tuple(item for call in suffix for item in (bid(call), PassCall.PASS))
                    decision = module.choose(context(calls, HandProfile(hcp, shape)))
                    self.assertIsNotNone(decision, (calls, hcp, shape))
                    assert decision is not None
                    self.assertEqual(str(decision.call), expected, (calls, hcp, shape))

                with self.subTest(passed=passed, initial=initial):
                    check((), 0, (3, 3, 4, 3), "PASS")
                    check((), weak, (3, 3, 4, 3), "PASS")
                    check((), invite, (3, 3, 4, 3), "2NT")
                    check((), invite + 1, (3, 3, 4, 3), "3NT")
                    check(("3C", "3D"), slam - 1, (3, 2, 6, 2), "3NT")
                    check(("3C", "3D"), slam, (3, 2, 6, 2), "4D")
                    for shape in ((4, 1, 6, 2), (1, 4, 6, 2)):
                        check((), weak, shape, "3C")
                        check(("3C", "3D"), weak, shape, "PASS")
                    check((), weak, (5, 1, 6, 1), "2H")
                    check((), weak, (1, 5, 4, 3), "2D")
                    check(("2D", "2H"), weak, (1, 5, 4, 3), "PASS")
                    check(("2H", "2S"), weak, (5, 1, 4, 3), "PASS")
                    check(("2D", "3H"), weak, (1, 5, 4, 3), "PASS")
                    check(("2H", "3S"), weak, (5, 1, 4, 3), "PASS")
                    check(("2D", "2NT", "3D", "3H"), weak, (1, 5, 4, 3), "PASS")
                    check(("2H", "2NT", "3H", "3S"), weak, (5, 1, 4, 3), "PASS")
                    check(("2NT", "3NT"), invite, (3, 3, 4, 3), "PASS")
                    for major in ("2H", "2S"):
                        check(("2C", "2D", major), minimum, (3, 3, 4, 3), "PASS")
                        check(("2C", "2D", major), maximum, (3, 3, 4, 3), "PASS")
                    check(("2H",), minimum, (4, 3, 2, 4), "3S")
                    check(("2H",), maximum, (4, 3, 2, 4), "2NT")
                    check(("2D",), minimum, (3, 4, 2, 4), "3H")
                    check(("2D",), maximum, (3, 4, 2, 4), "2NT")
                    if maximum == 13:
                        check(("2D",), 14, (3, 4, 2, 4), "2NT")
                        check(("2H",), 14, (4, 3, 2, 4), "2NT")
                    opener_calls = ("2NT",) + tuple(
                        f"{level}{denom.value}" for level in range(3, 8) for denom in Denomination
                    )
                    for call in opener_calls:
                        check(("2D", "2H", "2S", call), invite, (4, 5, 2, 2), "PASS")

    def test_weak_rebid_public_signals(self) -> None:
        transfer = _context_with_public_signals(
            context(sequence("1H", "1S", "1NT", "2H", "2NT"), HandProfile(11, (5, 3, 3, 2))),
            (self.module,),
        )
        self.assertEqual(transfer.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)

    def test_composed_auction_with_weak_rebid_notrump(self) -> None:
        system = CompositeBiddingSystem(
            "dutch-test", "1.0.0", "Dutch Doubleton test",
            (load_module(ROOT / "systems/modules/standard-openings.toml"), self.module),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(12, (4, 3, 2, 4)),
            Seat.EAST: HandProfile(8, (3, 4, 3, 3)),
            Seat.SOUTH: HandProfile(10, (3, 3, 4, 3)),
            Seat.WEST: HandProfile(10, (3, 3, 4, 3)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1D", "PASS", "1H", "PASS", "1S", "PASS", "1NT", "PASS", "PASS", "PASS"),
        )

    def test_public_signals_and_scope(self) -> None:
        for call, fit, force in (("2S", True, False), ("3S", True, False), ("2H", False, True)):
            state = _context_with_public_signals(
                context(sequence("1S", call), HandProfile(16, (4, 2, 2, 5))),
                (self.module,),
            )
            with self.subTest(call=call):
                self.assertEqual(state.fit_states[Denomination.SPADES].public is PublicFitState.FIT_ESTABLISHED, fit)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, force)
        transfer = _context_with_public_signals(
            context(sequence("1NT", "2H", "2NT"), HandProfile(6, (5, 3, 3, 2))),
            (self.module,),
        )
        self.assertEqual(transfer.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)

        calls = (bid("1C"), DoubleCall.DOUBLE, bid("1D"), PassCall.PASS)
        self.assertIsNone(self.module.choose(context(calls, HandProfile(13, (3, 3, 3, 4)))))

    def test_dealer_constraints_on_priority_and_imported_ranges(self) -> None:
        cases = (
            ((bid("1C"), PassCall.PASS), "1D", "SQ98, HA, DT9876, CJ987", True),
            (sequence("1S"), "2D", "SK9, H98, DA98765, CQ98", True),
            (sequence("1S"), "2C", "SK9, H98, DA98765, CQ98", False),
            (sequence("1NT"), "PASS", "SQ98, HA, DT9876, CJ987", True),
            (sequence("1NT"), "3H", "SQ98, HA, DT9876, CJ987", False),
            (sequence("1NT"), "2NT", "SQ98, HKJ9, D9876, C987", True),
            (sequence("1NT"), "3NT", "SQ98, HKJ9, D9876, C987", False),
            (sequence("1H", "1S", "1NT"), "PASS", "SQ98, HKJ9, D9876, C987", True),
            (sequence("1H", "1S", "1NT"), "2NT", "SQ98, HKJ9, D9876, C987", False),
        )
        for calls, call, cards, expected in cases:
            observed = PassCall.PASS if call == "PASS" else bid(call)
            ctx = context(calls, HandProfile(0, (3, 3, 3, 4)))
            condition = self.module.dealer_call_condition(ctx, observed)
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    ctx.seat, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal {ctx.seat.name.lower()} {cards}",
                )
                path = Path(directory) / "dutch.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_composed_auction_with_rebid_notrump(self) -> None:
        system = CompositeBiddingSystem(
            "dutch-test", "1.0.0", "Dutch Doubleton test",
            (load_module(ROOT / "systems/modules/standard-openings.toml"), self.module),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(18, (4, 3, 2, 4)),
            Seat.EAST: HandProfile(8, (3, 4, 3, 3)),
            Seat.SOUTH: HandProfile(7, (3, 3, 4, 3)),
            Seat.WEST: HandProfile(7, (3, 3, 4, 3)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1D", "PASS", "1NT", "PASS", "3NT", "PASS", "PASS", "PASS"),
        )


if __name__ == "__main__":
    unittest.main()
