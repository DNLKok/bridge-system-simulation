import tempfile
import unittest
from pathlib import Path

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
        for hcp, expected in ((18, "PASS"), (19, "3NT")):
            self.assert_decision(sequence("1NT", "2NT"), hcp, (4, 3, 2, 4), expected)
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
        for hcp, expected in ((15, "PASS"), (16, "3NT")):
            ctx = context(
                (bid("1NT"), PassCall.PASS, bid("2NT"), PassCall.PASS),
                HandProfile(hcp, (4, 3, 2, 4)),
            )
            decision = original.choose(ctx)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(str(decision.call), expected)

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
version = "1.5.0"
path = "{module_path}"
'''
        cases = (
            ('after_opening_prefix = ["PASS", "1D", "PASS", "1NT"]', "both"),
            ('partner_opening_calls = ["1C"]\nafter_opening_prefix = ["PASS", "1D"]', "cannot adapt"),
            ('strength_ranges = { Unknown = { min_hcp = 1 } }', "lacks overridden"),
            ('rule_hcp_ranges = { unknown = { min_hcp = 1 } }', "unknown rules"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parent.toml"
            for extra, error in cases:
                with self.subTest(error=error):
                    path.write_text(parent + extra + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        load_module(path)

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
            (sequence("1S"), "2D", "SK9, H98, DA98765, CQ98", True),
            (sequence("1S"), "2C", "SK9, H98, DA98765, CQ98", False),
            (sequence("1NT"), "2NT", "SQ98, HKJ9, D9876, C987", True),
            (sequence("1NT"), "3NT", "SQ98, HKJ9, D9876, C987", False),
            (sequence("1NT", "2NT"), "PASS", "SAKQ9, HAKQ, D98, C9876", True),
            (sequence("1NT", "2NT"), "3NT", "SAKQ9, HAKQ, D98, C9876", False),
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
