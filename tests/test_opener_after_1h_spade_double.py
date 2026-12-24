import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
)


ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "systems/modules"
START = ("1H", "1S", "X", "PASS")
CUE = (*START, "2S", "PASS")


def call(text: str) -> Call:
    if text == "PASS":
        return PassCall.PASS
    if text == "X":
        return DoubleCall.DOUBLE
    return Bid(int(text[0]), Denomination(text[1:]))


def context(hand: HandProfile, calls: Sequence[str] = START, dealer: Seat = Seat.NORTH) -> DecisionContext:
    seat = dealer
    auction = []
    for text in calls:
        auction.append(AuctionEntry(seat, call(text)))
        seat = seat.next
    standing = next(entry for entry in reversed(auction) if isinstance(entry.call, Bid))
    assert isinstance(standing.call, Bid)
    multiplier = 2 if any(entry.call is DoubleCall.DOUBLE for entry in auction[auction.index(standing) + 1:]) else 1
    return DecisionContext(
        hand=hand, auction=tuple(auction), legal_calls=_legal_calls(standing.call, standing.seat, multiplier, seat),
        seat=seat, dealer=dealer, vulnerability=Vulnerability.NONE,
    )


class OpenerAfterOneHeartSpadeDoubleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULES / "opener-after-1h-spade-double.toml")
        cls.system = CompositeBiddingSystem(
            "test", "1.0.0", "test",
            (cls.module, load_module(MODULES / "jump-to-game-in-GF.toml")), PassCall.PASS,
        )

    def test_opener_rebid_boundaries_and_minor_priority(self) -> None:
        for hcp, shape, expected in (
            (14, (0, 5, 4, 4), "2C"),
            (15, (0, 5, 4, 4), "3C"),
            (17, (4, 5, 4, 0), "3D"),
            (18, (4, 5, 4, 0), "2S"),
            (18, (0, 5, 3, 5), "2S"),
            (13, (1, 5, 5, 2), "2D"),
            (14, (1, 7, 1, 4), "2C"),
            (12, (3, 5, 3, 2), "1NT"),
            (14, (2, 5, 3, 3), "1NT"),
            (18, (2, 5, 3, 3), "2NT"),
            (19, (3, 5, 2, 3), "2NT"),
            (15, (4, 5, 1, 3), "1NT"),
            (16, (4, 5, 3, 1), "PASS"),
            (19, (4, 5, 2, 2), "PASS"),
            (14, (4, 6, 2, 1), "2H"),
            (15, (2, 6, 2, 3), "3H"),
            (17, (2, 7, 2, 2), "3H"),
        ):
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(context(HandProfile(hcp, shape)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, call(expected))

    def test_strong_long_hearts_compare_games_with_notrump_first(self) -> None:
        for expected in ("3NT", "4H"):
            with self.subTest(expected=expected):
                def evaluate(candidates: Sequence[Call]) -> Call:
                    self.assertEqual(tuple(candidates), (call("3NT"), call("4H")))
                    return call(expected)

                opener = context(HandProfile(18, (4, 6, 1, 2)))
                self.assertEqual(self.system.choose_call(replace(opener, simulation_evaluator=evaluate)), call(expected))

    def test_public_state_for_double_and_limited_or_forcing_rebids(self) -> None:
        opener = context(HandProfile(16, (4, 5, 2, 2)))
        state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
        self.assertFalse(state.one_round_forcing)
        self.assertEqual(state.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_REJECTED)
        self.assertEqual(self.system.choose_call(opener), PassCall.PASS)

        for rebid in ("1NT", "2C", "2D", "2H", "3C", "3D", "3H", "2NT", "2S"):
            with self.subTest(rebid=rebid):
                responder = context(HandProfile(8, (3, 2, 4, 4)), (*START, rebid, "PASS"))
                state = _context_with_public_signals(responder, self.system.modules, self.system.fallback)
                forcing = rebid in ("2NT", "2S")
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, forcing)
                self.assertEqual(state.has_tag(Seat.NORTH, "limited_hand"), not forcing)
                if rebid[-1] in "CD":
                    self.assertEqual(state.fit_states[Denomination(rebid[-1])].public, PublicFitState.FIT_ESTABLISHED)
                if rebid == "2S":
                    self.assertIsNot(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)

    def test_cue_preference_fit_confirmation_correction_and_handoff(self) -> None:
        for shape, expected in (((3, 2, 4, 4), "3C"), ((1, 2, 4, 6), "3C"), ((2, 2, 5, 4), "3D")):
            with self.subTest(shape=shape):
                self.assertEqual(self.system.choose_call(context(HandProfile(8, shape), CUE)), call(expected))

        for preference, shape, honors, expected in (
            ("3C", (1, 5, 3, 4), ("", "AKQJ", "A", "KJ"), "4C"),
            ("3C", (1, 5, 4, 3), ("", "AKQJ", "KJ", "A"), "3D"),
            ("3D", (1, 5, 4, 3), ("", "AKQJ", "KJ", "A"), "4D"),
            ("3D", (0, 5, 4, 4), ("", "AKQJ", "A", "KJ"), "4C"),
            ("3D", (1, 5, 4, 3), ("A", "AKQJ", "KJ", ""), "3NT"),
        ):
            with self.subTest(preference=preference, expected=expected):
                opener = context(
                    HandProfile(18, shape, suit_honors=honors), (*CUE, preference, "PASS"),
                )
                state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                for suit in (Denomination.CLUBS, Denomination.DIAMONDS):
                    self.assertIsNot(state.fit_states[suit].public, PublicFitState.FIT_ESTABLISHED)
                self.assertEqual(self.system.choose_call(opener), call(expected))
                responder_shape = (2, 2, 5, 4) if preference == "3D" else (3, 2, 4, 4)
                responder = context(HandProfile(10, responder_shape), (*CUE, preference, "PASS", expected, "PASS"))
                state = _context_with_public_signals(responder, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertIsNone(self.module.choose(state))
                if expected != "3NT":
                    self.assertEqual(state.fit_states[Denomination(expected[-1])].public, PublicFitState.FIT_ESTABLISHED)
                    if expected == "4D":
                        self.assertEqual(self.system.choose_call(responder), call("5D"))
                else:
                    self.assertEqual(self.system.choose_call(responder), PassCall.PASS)

    def test_module_is_scoped_to_the_exact_auction_in_any_seat(self) -> None:
        hand = HandProfile(14, (0, 5, 4, 4))
        self.assertEqual(self.system.choose_call(context(hand, ("PASS", *START), Seat.SOUTH)), call("2C"))
        for calls in (
            ("1S", "2H", "X", "PASS"),
            ("1H", "2C", "X", "PASS"),
            ("1H", "1S", "X", "2S"),
            ("1H", "1S", "2C", "PASS"),
        ):
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(context(hand, calls)))

    def test_dealer_replay_filters_preferences_shapes_and_simulation(self) -> None:
        for calls, observed, cards, match in (
            (START[:2], "X", "SQJ9, H98, D9876, CA987", True),
            (START[:2], "X", "SQJ, H987, D9876, CA987", False),
            (START[:2], "X", "SQJ98, H98, D987, CA987", False),
            (START, "2C", "S, HAK987, DQJ98, CK987", True),
            (START, "2D", "S, HAK987, DQJ98, CK987", False),
            (START, "PASS", "SAKQ9, HAK987, D98, C98", True),
            (START, "PASS", "SAKQ9, HAK9876, D98, C9", False),
            (START, "1NT", "SAKJ9, HKQ987, D98, C98", True),
            (START, "1NT", "SAKQ9, HAK987, D98, C98", False),
            (START, "2NT", "SAK9, HAKJ98, DQJ9, C98", True),
            (START, "2S", "SAK9, HAKJ98, DQJ9, C98", False),
            (START, "2S", "SAK, HAKQJ9, DKQ98, C98", True),
            (START, "4H", "SAKQ9, HAKQ987, D98, C9", True),
            (START, "4H", "SAK, HAQ9876, DKQ98, C9", False),
            (CUE, "3C", "SQJ9, H98, D9876, CA987", True),
            (CUE, "3D", "SQJ9, H98, D9876, CA987", False),
            ((*CUE, "3C", "PASS"), "3D", "S9, HAKQJ9, DKJ98, CA98", True),
            ((*CUE, "3C", "PASS"), "3D", "SA, HAKQJ9, DKJ98, C987", False),
        ):
            with self.subTest(calls=calls, observed=observed, cards=cards), TemporaryDirectory(dir=ROOT) as directory:
                decision = context(HandProfile(0, (0, 0, 0, 13)), calls)
                condition = self.system.dealer_call_condition(decision, call(observed))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    decision.dealer, decision.vulnerability, condition.expressions, generate=100,
                ).replace("vulnerable none", f"vulnerable none\npredeal {decision.seat.name.lower()} {cards}")
                path = Path(directory) / "replay.dealer"
                path.write_text(script, encoding="utf-8")
                if match:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))
