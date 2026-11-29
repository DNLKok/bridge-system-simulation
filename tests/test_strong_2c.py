from itertools import product
from pathlib import Path
import tempfile
import unittest

from bridge_sim import (
    AuctionEntry, Bid, Deal, DecisionContext, Denomination, HandProfile, PassCall,
    Seat, Vulnerability, load_system,
)
from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import AuctionStrength, _context_with_public_signals


ROOT = Path(__file__).resolve().parents[1]
SUITS = ("S", "H", "D", "C")
BALANCED = {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2), (4, 4, 4, 1)}


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple[str, ...], hand: HandProfile) -> DecisionContext:
    entries = []
    seat = Seat.NORTH
    last_bid = None
    last_bidder = None
    for text in calls:
        call = PassCall.PASS if text == "PASS" else bid(text)
        entries.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            last_bid, last_bidder = call, seat
        seat = seat.next
    return DecisionContext(
        hand=hand, auction=tuple(entries), seat=seat, dealer=Seat.NORTH,
        legal_calls=_legal_calls(last_bid, last_bidder, 1, seat),
        vulnerability=Vulnerability.NONE,
        simulation_evaluator=lambda candidates: candidates[0],
        partner_declarer_simulation_evaluator=lambda candidates: candidates[0],
    )


def shapes():
    for spades in range(14):
        for hearts in range(14 - spades):
            for diamonds in range(14 - spades - hearts):
                yield spades, hearts, diamonds, 13 - spades - hearts - diamonds


class StrongTwoClubsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        cls.module = next(m for m in cls.system.modules if m.module_id == "strong-2c")

    def module_call(self, calls: tuple[str, ...], hand: HandProfile) -> str | None:
        decision = self.module.choose(context(calls, hand))
        return str(decision.call) if decision is not None else None

    def test_positive_responses_and_suit_priority(self) -> None:
        cases = (
            (HandProfile(7, (5, 3, 3, 2), (5, 2, 0, 0)), "2D"),
            (HandProfile(8, (5, 3, 3, 2), (4, 2, 1, 1)), "2D"),
            (HandProfile(8, (5, 3, 3, 2), (5, 1, 1, 1)), "2S"),
            (HandProfile(10, (5, 5, 2, 1), (5, 5, 0, 0)), "2S"),
            (HandProfile(10, (5, 6, 1, 1), (5, 5, 0, 0)), "2H"),
            (HandProfile(9, (5, 6, 1, 1), (5, 4, 0, 0)), "2S"),
            (HandProfile(10, (5, 1, 1, 6), (5, 0, 0, 5)), "2S"),
            (HandProfile(10, (0, 1, 6, 6), (0, 0, 5, 5)), "3D"),
            (HandProfile(10, (0, 0, 6, 7), (0, 0, 5, 5)), "3C"),
            (HandProfile(9, (0, 0, 6, 7), (0, 0, 5, 4)), "3D"),
        )
        for hand, expected in cases:
            with self.subTest(hand=hand):
                self.assertEqual(self.module_call(("2C", "PASS"), hand), expected)
                self.assertEqual(str(self.system.choose_call(context(("2C", "PASS"), hand))), expected)

    def test_waiting_response_rebids_cover_all_shapes(self) -> None:
        calls = ("2C", "PASS", "2D", "PASS")
        for shape, hcp in product(shapes(), (22, 24)):
            spades, hearts, diamonds, clubs = shape
            balanced = tuple(sorted(shape, reverse=True)) in BALANCED
            if balanced:
                expected = "2NT" if hcp == 22 else "2H"
            elif spades >= 5 and spades >= hearts:
                expected = "2S"
            elif hearts >= 5:
                expected = "2H"
            elif clubs >= 5 and clubs > diamonds:
                expected = "3C"
            elif diamonds >= 5 and spades >= 4:
                expected = "3S"
            elif diamonds >= 5 and hearts >= 4:
                expected = "3H"
            elif diamonds >= 5:
                expected = "3D"
            else:
                expected = "3C"
            with self.subTest(shape=shape, hcp=hcp):
                self.assertEqual(self.module_call(calls, HandProfile(hcp, shape)), expected)

    def test_forced_heart_relay_and_rebids(self) -> None:
        relay = ("2C", "PASS", "2D", "PASS", "2H", "PASS")
        self.assertEqual(self.module_call(relay, HandProfile(0, (3, 3, 3, 4))), "2S")
        for shape in shapes():
            spades, hearts, diamonds, clubs = shape
            balanced = tuple(sorted(shape, reverse=True)) in BALANCED
            if balanced:
                expected = "2NT"
            elif hearts >= 5 and hearts > spades:
                if clubs >= 4:
                    expected = "3C"
                elif diamonds >= 4:
                    expected = "3D"
                elif hearts >= 6:
                    expected = "3H"
                else:
                    expected = "3S"
            else:
                continue
            with self.subTest(shape=shape):
                self.assertEqual(self.module_call(relay + ("2S", "PASS"), HandProfile(24, shape)), expected)

    def test_two_step_continuation_exhaustive_shapes(self) -> None:
        cases = (
            (("2H",), {"H": 3}), (("2S",), {"S": 3}),
            (("3C",), {}), (("3D",), {}),
            (("2D", "2S"), {"S": 3}), (("2D", "3C"), {}),
            (("2D", "3D"), {}), (("2D", "3H"), {"H": 4}),
            (("2D", "3S"), {"S": 4}),
            (("2D", "2H", "2S", "3C"), {"H": 3}),
            (("2D", "2H", "2S", "3D"), {"H": 3}),
            (("2D", "2H", "2S", "3H"), {"H": 3}),
            (("2D", "2H", "2S", "3S"), {"H": 3, "S": 4}),
        )
        for sequence, fit_requirements in cases:
            calls = ("2C", "PASS") + tuple(item for call in sequence for item in (call, "PASS"))
            previous = bid(sequence[-1])
            for shape in shapes():
                lengths: dict[str, int] = dict(zip(SUITS, shape))
                fits = [
                    bid(f"{level}{suit}")
                    for suit, minimum in fit_requirements.items()
                    if lengths[suit] >= minimum
                    for level in range(2, 8)
                    if bid(f"{level}{suit}").order > previous.order
                ]
                if fits:
                    expected = str(min(fits, key=lambda call: call.order))
                else:
                    candidates = {
                        suit: min(
                            (bid(f"{level}{suit}") for level in range(2, 8)
                             if bid(f"{level}{suit}").order > previous.order),
                            key=lambda call: call.order,
                        )
                        for suit in SUITS if lengths[suit] >= 5
                    }
                    eligible = {
                        suit: call for suit, call in candidates.items()
                        if call.order < bid("3NT").order
                    }
                    majors = [s for s in ("S", "H") if s in eligible]
                    minors = [s for s in ("D", "C") if s in eligible]
                    major = max(majors, key=lambda s: lengths[s], default=None)
                    minor = max(minors, key=lambda s: lengths[s], default=None)
                    if major and minor:
                        selected = (
                            minor if lengths[minor] > lengths[major]
                            and eligible[minor].order < eligible[major].order
                            else major
                        )
                        expected = str(eligible[selected])
                    elif major:
                        expected = str(eligible[major])
                    elif minor:
                        expected = str(eligible[minor])
                    elif candidates:
                        expected = "3NT"
                    else:
                        expected = None
                with self.subTest(sequence=sequence, shape=shape):
                    self.assertEqual(self.module_call(calls, HandProfile(10, shape)), expected)

    def test_game_force_fit_handoff_and_rebased_notrump(self) -> None:
        initial = ("2C", "PASS", "2H", "PASS")
        opener = context(initial, HandProfile(22, (2, 3, 4, 4)))
        self.assertEqual(str(self.system.choose_call(opener)), "3H")
        responder = context(initial + ("3H", "PASS"), HandProfile(10, (2, 5, 3, 3)))
        state = _context_with_public_signals(responder, self.system.modules, self.system.fallback)
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(str(self.system.choose_call(responder)), "4H")
        no_fit = context(initial, HandProfile(22, (3, 2, 4, 4)))
        self.assertIsNone(self.module.choose(no_fit))
        self.assertEqual(str(self.system.choose_call(no_fit)), "3NT")

        prefix22 = ("2C", "PASS", "2D", "PASS", "2NT", "PASS")
        prefix24 = ("2C", "PASS", "2D", "PASS", "2H", "PASS", "2S", "PASS", "2NT", "PASS")
        state22 = _context_with_public_signals(
            context(prefix22, HandProfile(0, (3, 3, 3, 4))),
            self.system.modules, self.system.fallback,
        )
        state24 = _context_with_public_signals(
            context(prefix24, HandProfile(0, (3, 3, 3, 4))),
            self.system.modules, self.system.fallback,
        )
        self.assertNotEqual(state22.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(state24.auction_strength, AuctionStrength.GAME_FORCING)
        for calls, cases in (
            (prefix22, ((2, "PASS"), (3, "3NT"), (8, "3NT"), (9, "4NT"))),
            (prefix24, ((0, "3NT"), (6, "3NT"), (7, "4NT"))),
        ):
            for hcp, expected in cases:
                with self.subTest(calls=calls, hcp=hcp):
                    self.assertEqual(str(self.system.choose_call(context(calls, HandProfile(hcp, (3, 3, 3, 4))))), expected)

    def test_dealer_conditions_include_qualifiers_and_priorities(self) -> None:
        response = context(
            ("2C", "PASS"), HandProfile(10, (5, 5, 2, 1), (5, 5, 0, 0)),
        )
        result = self.module.dealer_call_condition(response, bid("2S"))
        expression = " ".join(result.expressions)
        self.assertTrue(result.selects_call)
        self.assertIn("hcp(south, spades) >= 5", expression)
        self.assertIn("spades(south) >= hearts(south)", expression)
        rebid = context(("2C", "PASS", "2D", "PASS"), HandProfile(22, (2, 3, 4, 4)))
        self.assertTrue(self.module.dealer_call_condition(rebid, bid("2NT")).selects_call)

    def test_two_step_dealer_conditions_respect_suit_priority(self) -> None:
        cases = (
            (("2C", "PASS", "2H", "PASS"), "SAKQJT, H2, D3, CAKQJT9", "2S", "3C"),
            (("2C", "PASS", "2H", "PASS"), "S32, H2, DAKQJT, CAKQJT", "3D", "3C"),
            (("2C", "PASS", "3C", "PASS"), "SAKQJT, H2, DAKQJT9, C3", "3D", "3S"),
            (("2C", "PASS", "3C", "PASS"), "SAKQJT, H2, DAKQJT, C32", "3S", "3D"),
            (("2C", "PASS", "3C", "PASS"), "SAKQJT, H2, D3, CAKQJT9", "3S", "3NT"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two-step.dealer"
            for calls, cards, selected, rejected in cases:
                decision_context = context(calls, HandProfile(10, (3, 3, 3, 4)))
                for call, accepted in ((selected, True), (rejected, False)):
                    with self.subTest(calls=calls, cards=cards, call=call):
                        condition = self.module.dealer_call_condition(decision_context, bid(call))
                        script = _conditional_dealer_script(
                            Seat.NORTH, Vulnerability.NONE, condition.expressions,
                        ).replace("generate 100000000", "generate 1000").replace(
                            "vulnerable none", f"vulnerable none\npredeal north {cards}",
                        )
                        path.write_text(script, encoding="utf-8")
                        if accepted:
                            self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                        else:
                            with self.assertRaises(NoDealsGeneratedError):
                                tuple(DealerProvider().generate(path, seed=3))

    def test_complete_uncontested_auctions(self) -> None:
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for opener, responder, expected in (
            (HandProfile(22, (2, 3, 4, 4)),
             HandProfile(10, (2, 5, 3, 3), (2, 5, 1, 2)),
             ("2C", "2H", "3H", "4H")),
            (HandProfile(22, (4, 3, 3, 3)),
             HandProfile(0, (3, 3, 3, 4)), ("2C", "2D", "2NT")),
            (HandProfile(24, (4, 4, 4, 1)),
             HandProfile(0, (3, 3, 3, 4)), ("2C", "2D", "2H", "2S", "2NT", "3NT")),
            (HandProfile(22, (5, 1, 4, 3)),
             HandProfile(0, (3, 3, 3, 4)), ("2C", "2D", "2S", "3S", "4S")),
        ):
            other = HandProfile(0, (3, 3, 3, 4))
            deal = Deal({Seat.NORTH: opener, Seat.SOUTH: responder,
                         Seat.EAST: other, Seat.WEST: other})
            with self.subTest(opener=opener, responder=responder):
                result = run_auction(deal, self.system, opponents)
                self.assertEqual(
                    tuple(str(entry.call) for entry in result.entries if isinstance(entry.call, Bid)),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
