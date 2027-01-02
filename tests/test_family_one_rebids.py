import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim import (
    AuctionEntry,
    Bid,
    DecisionContext,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
    Vulnerability,
)
from bridge_sim.auction import _legal_calls, _simulation_unconstrained_entries
from bridge_sim.systems import (
    CompositeBiddingSystem,
    _context_with_public_signals,
    _infer_public_hcp_range,
    _infer_public_suit_lengths,
    load_module,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE = load_module(ROOT / "systems/modules/family-one-rebids.toml")
SYSTEM = CompositeBiddingSystem(
    "family-one-test",
    "1.0.0",
    "Family 1 test composition",
    (MODULE,),
    PassCall.PASS,
)

_SUITS = {
    "C": Denomination.CLUBS,
    "D": Denomination.DIAMONDS,
    "H": Denomination.HEARTS,
    "S": Denomination.SPADES,
    "NT": Denomination.NOTRUMP,
}


def _bid(value: str) -> Bid:
    return Bid(int(value[0]), _SUITS[value[1:]])


def _context(
    hand: HandProfile,
    calls: tuple[str, ...],
    seat: Seat = Seat.NORTH,
) -> DecisionContext:
    seats = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)
    auction = tuple(
        AuctionEntry(seats[index % 4], _bid(call) if call not in ("PASS", "X") else (
            DoubleCall.DOUBLE if call == "X" else PassCall.PASS
        ))
        for index, call in enumerate(calls)
    )
    last_bid = next(entry.call for entry in reversed(auction) if isinstance(entry.call, Bid))
    last_bidder = next(entry.seat for entry in reversed(auction) if isinstance(entry.call, Bid))
    last_action = next(entry.call for entry in reversed(auction) if entry.call is not PassCall.PASS)
    multiplier = 2 if last_action is DoubleCall.DOUBLE else 1
    return DecisionContext(
        hand=hand,
        auction=auction,
        legal_calls=_legal_calls(last_bid, last_bidder, multiplier, seat),
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def test_family_one_rule_is_editable_in_toml(tmp_path):
    source = (ROOT / "systems/modules/family-one-rebids.toml").read_text()
    start = source.index('id = "1C-1H-1S-weak-balanced-pass"')
    threshold = source.index("max_hcp = 14", start)
    edited = source[:threshold] + source[threshold:].replace("max_hcp = 14", "max_hcp = 12", 1)
    path = tmp_path / "family-one.toml"
    path.write_text(edited)
    turn = _context(HandProfile(13, (4, 3, 3, 3)), ("1C", "1H", "PASS", "1S"))
    decision = MODULE.choose(turn)
    assert decision is not None
    assert decision.call is PassCall.PASS
    assert load_module(path).choose(turn) is None


def test_family_one_legacy_flag_loads_toml(tmp_path):
    path = tmp_path / "legacy.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "legacy"\n'
        'version = "1.0.0"\nname = "Legacy"\n'
        'partner_opening_calls = ["1C", "1D", "1H", "1S"]\n'
        'family_one_rebids = true\n'
    )
    legacy = load_module(path)
    assert legacy.rules == MODULE.rules
    assert legacy.public_signals == MODULE.public_signals
    assert legacy.activation_prefixes == MODULE.activation_prefixes
    assert set(legacy.simulation_preserve_opponents) == set(MODULE.simulation_preserve_opponents)


class FamilyOneRebidsTests(unittest.TestCase):
    def test_module_covers_natural_new_suit_entries_but_not_raises(self) -> None:
        expected = set()
        suits = tuple(_SUITS[suit] for suit in ("C", "D", "H", "S"))
        for opening_suit in suits:
            opening = Bid(1, opening_suit)
            for overcall_suit in suits:
                if overcall_suit is opening_suit:
                    continue
                for level in range(1, 4):
                    overcall = Bid(level, overcall_suit)
                    if overcall.order <= opening.order:
                        continue
                    for fourth_suit in suits:
                        if fourth_suit in (opening_suit, overcall_suit):
                            continue
                        fourth = next(
                            (
                                Bid(candidate_level, fourth_suit)
                                for candidate_level in range(1, 4)
                                if Bid(candidate_level, fourth_suit).order > overcall.order
                            ),
                            None,
                        )
                        if fourth is not None:
                            expected.add((opening, (overcall, PassCall.PASS, fourth)))

        actual = {
            (rule.condition.opening_call, rule.condition.after_opening_calls)
            for rule in MODULE.rules
            if rule.condition.opening_call is not None
            and rule.condition.after_opening_calls is not None
            and len(rule.condition.after_opening_calls) == 3
        }
        self.assertEqual(len(expected), 48)
        self.assertTrue(expected <= actual)
        self.assertTrue(all(
            isinstance(prefix[2], Bid)
            and prefix[2].denomination is not opening.denomination
            and (not isinstance(prefix[0], Bid)
                 or prefix[2].denomination is not prefix[0].denomination)
            for opening, prefix in actual
        ))

    def test_agreed_example_doubles_with_spade_shortness_without_heart_support(self) -> None:
        hand = HandProfile(12, (2, 4, 3, 4))
        context = _context(hand, ("1C", "1H", "PASS", "1S"))

        self.assertIs(SYSTEM.choose_call(context), DoubleCall.DOUBLE)

        signal = next(
            signal
            for signal in MODULE.public_signals
            if signal.opening_call == _bid("1C")
            and signal.after_opening_calls == (_bid("1H"), PassCall.PASS, _bid("1S"))
            and signal.call is DoubleCall.DOUBLE
        )
        shown = {suit: (minimum, maximum) for suit, minimum, maximum in signal.suit_lengths}
        self.assertEqual(shown, {
            Denomination.CLUBS: (3, None),
            Denomination.DIAMONDS: (3, None),
            Denomination.SPADES: (None, 2),
        })
        self.assertNotIn(Denomination.HEARTS, shown)

    def test_weak_balanced_hand_passes_when_double_conditions_fail(self) -> None:
        context = _context(HandProfile(13, (4, 3, 3, 3)), ("1C", "1H", "PASS", "1S"))
        self.assertIs(SYSTEM.choose_call(context), PassCall.PASS)

    def test_strong_fallback_pass_remains_sampleable_after_public_replay(self) -> None:
        for opening, hand, fallback in (
            (("1C", "1H", "PASS", "1S"), HandProfile(13, (4, 3, 3, 3)), False),
            (("1C", "1H", "PASS", "1S"), HandProfile(16, (4, 3, 3, 3)), True),
            (("1C", "1H", "PASS", "1S"), HandProfile(16, (4, 3, 1, 5)), True),
            (("1C", "4H", "PASS", "5S"), HandProfile(16, (4, 3, 3, 3)), True),
        ):
            with self.subTest(opening=opening, hand=hand):
                turn = _context(hand, opening)
                self.assertEqual(MODULE.choose(turn) is None, fallback)
                self.assertIs(SYSTEM.choose_call(turn), PassCall.PASS)

                continuation = _context(
                    HandProfile(5, (3, 4, 3, 3)), (*opening, "PASS", "PASS"), Seat.SOUTH,
                )
                public = _context_with_public_signals(
                    continuation, SYSTEM.modules, SYSTEM.fallback,
                )
                self.assertLessEqual(public.partner_hcp_range[0], hand.hcp)
                self.assertGreaterEqual(public.partner_hcp_range[1], hand.hcp)

                dealer = SYSTEM.dealer_call_condition(turn, PassCall.PASS)
                self.assertTrue(dealer.selects_call)
                self.assertEqual(dealer.expressions, ("(hcp(north) >= 0)",))

    def test_continuation_fallback_pass_has_no_false_hand_constraints(self) -> None:
        cases = (
            (("1C", "1H", "PASS", "1S", "X", "PASS"),
             Seat.SOUTH, HandProfile(8, (3, 6, 2, 2))),
            (("1C", "1H", "PASS", "1S", "2D", "PASS"),
             Seat.SOUTH, HandProfile(8, (3, 4, 2, 4))),
            (("1C", "1H", "PASS", "1S", "3C", "PASS"),
             Seat.SOUTH, HandProfile(8, (3, 4, 3, 3))),
            (("1C", "1H", "PASS", "1S", "X", "PASS", "2D", "PASS"),
             Seat.NORTH, HandProfile(16, (4, 3, 1, 5))),
        )
        for auction, seat, hand in cases:
            with self.subTest(auction=auction):
                turn = _context(hand, auction, seat)
                self.assertIsNone(MODULE.choose(turn))
                self.assertIs(SYSTEM.choose_call(turn), PassCall.PASS)
                minimum, maximum = _infer_public_hcp_range(
                    turn, SYSTEM.modules, PassCall.PASS, SYSTEM.fallback,
                )
                self.assertLessEqual(minimum, hand.hcp)
                self.assertGreaterEqual(maximum, hand.hcp)
                dealer = SYSTEM.dealer_call_condition(turn, PassCall.PASS)
                self.assertTrue(dealer.selects_call)
                self.assertEqual(dealer.expressions, (f"(hcp({seat.name.lower()}) >= 0)",))

    def test_natural_suit_rebid_precedes_double_and_strong_jump_is_natural(self) -> None:
        ordinary = _context(HandProfile(14, (2, 5, 4, 2)), ("1H", "1S", "PASS", "2C"))
        self.assertEqual(SYSTEM.choose_call(ordinary), _bid("2H"))

        weak_balanced = _context(HandProfile(13, (2, 5, 3, 3)), ("1H", "1S", "PASS", "2C"))
        self.assertIs(SYSTEM.choose_call(weak_balanced), PassCall.PASS)

        jump = _context(HandProfile(17, (2, 3, 2, 6)), ("1C", "1D", "PASS", "1H"))
        self.assertEqual(SYSTEM.choose_call(jump), _bid("3C"))

    def test_remaining_suit_and_longest_suit_priority(self) -> None:
        auction = ("1C", "1H", "PASS", "1S")
        self.assertEqual(
            SYSTEM.choose_call(_context(HandProfile(14, (3, 1, 4, 5)), auction)),
            _bid("2D"),
        )
        self.assertEqual(
            SYSTEM.choose_call(_context(HandProfile(14, (1, 1, 5, 6)), auction)),
            _bid("2C"),
        )

    def test_takeout_double_and_jump_fourth_seat_suit_are_covered(self) -> None:
        cases = (
            (("1C", "X", "PASS", "1H"), HandProfile(14, (4, 3, 1, 5)), "1S"),
            (("1C", "1H", "PASS", "2S"), HandProfile(14, (3, 1, 4, 5)), "3D"),
            (("1D", "1S", "PASS", "3C"), HandProfile(14, (1, 4, 5, 3)), "3H"),
        )
        for auction, hand, expected in cases:
            with self.subTest(auction=auction):
                context = _context(hand, auction)
                self.assertEqual(SYSTEM.choose_call(context), _bid(expected))
                self.assertEqual(_simulation_unconstrained_entries(context.auction, Seat.NORTH, SYSTEM), ())

    def test_new_suit_public_meaning_and_responder_continuation(self) -> None:
        auction = ("1C", "1H", "PASS", "1S")
        context = _context(HandProfile(14, (3, 1, 4, 5)), auction)
        lengths = _infer_public_suit_lengths(context, (MODULE,), _bid("2D"))
        self.assertEqual(lengths[Denomination.DIAMONDS].minimum, 4)
        condition = SYSTEM.dealer_call_condition(context, _bid("2D"))
        self.assertTrue(condition.selects_call)
        self.assertTrue(any("diamonds(north) >= 4" in part for part in condition.expressions))

        responder = _context(
            HandProfile(7, (2, 4, 4, 3)),
            (*auction, "2D", "PASS"),
            Seat.SOUTH,
        )
        self.assertEqual(SYSTEM.choose_call(responder), _bid("3D"))
        signal = next(
            signal for signal in MODULE.public_signals
            if signal.opening_call == _bid("1C")
            and signal.after_opening_calls == (_bid("1H"), PassCall.PASS, _bid("1S"),
                                               _bid("2D"), PassCall.PASS)
            and signal.call == _bid("3D")
        )
        self.assertIs(signal.establishes_fit, Denomination.DIAMONDS)

    def test_double_after_takeout_double_and_weak_three_card_reply(self) -> None:
        context = _context(HandProfile(12, (4, 2, 3, 4)), ("1C", "X", "PASS", "1H"))
        self.assertIs(SYSTEM.choose_call(context), DoubleCall.DOUBLE)
        response = _context(
            HandProfile(3, (3, 4, 3, 3)),
            ("1C", "X", "PASS", "1H", "X", "PASS"),
            Seat.SOUTH,
        )
        self.assertEqual(SYSTEM.choose_call(response), _bid("1S"))

    def test_existing_responder_action_treatment_is_not_overridden(self) -> None:
        independent = load_module(ROOT / "systems/modules/opener-after-double-jump.toml")
        system = replace(SYSTEM, modules=(independent, MODULE))
        context = replace(
            _context(HandProfile(13, (2, 4, 4, 3)), ("1C", "X", "1H", "2S")),
            simulation_evaluator=lambda calls: calls[0],
        )
        self.assertIsNone(MODULE.choose(context))
        self.assertEqual(system.choose_call(context), _bid("3H"))

    def test_takeout_double_continuations_are_natural_and_fit_showing(self) -> None:
        auction = ("1C", "1H", "PASS", "1S", "X", "PASS")
        clubs = _context(HandProfile(6, (3, 2, 4, 4)), auction, Seat.SOUTH)
        diamonds = _context(HandProfile(6, (4, 3, 4, 2)), auction, Seat.SOUTH)

        self.assertEqual(SYSTEM.choose_call(clubs), _bid("2C"))
        self.assertEqual(SYSTEM.choose_call(diamonds), _bid("2D"))

    def test_four_level_rebids_require_shape_and_suit_quality(self) -> None:
        auction = ("1C", "1H", "PASS", "3S")
        for hand in (HandProfile(12, (3, 1, 4, 5)), HandProfile(16, (3, 3, 4, 3))):
            with self.subTest(hand=hand):
                self.assertIs(SYSTEM.choose_call(_context(hand, auction)), PassCall.PASS)
        self.assertEqual(
            SYSTEM.choose_call(_context(HandProfile(12, (2, 1, 5, 5)), auction)),
            _bid("4D"),
        )
        good = HandProfile(12, (2, 1, 4, 6), suit_honors=("", "", "AK", ""))
        bad = HandProfile(12, (2, 1, 4, 6), suit_honors=("", "", "Q", ""))
        self.assertEqual(SYSTEM.choose_call(_context(good, auction)), _bid("4D"))
        self.assertIs(SYSTEM.choose_call(_context(bad, auction)), PassCall.PASS)
        dealer = SYSTEM.dealer_call_condition(_context(good, auction), _bid("4D"))
        self.assertTrue(dealer.selects_call)
        self.assertIn("hascard(north, AD)", " ".join(dealer.expressions))
        self.assertIn("hascard(north, KD)", " ".join(dealer.expressions))

    def test_five_level_competition_and_double_reply_use_simulation(self) -> None:
        auction = ("1C", "1H", "PASS", "4S")
        hand = HandProfile(13, (3, 1, 6, 3))
        turn = _context(hand, auction)
        for choice in (PassCall.PASS, _bid("5D")):
            with self.subTest(choice=choice):
                self.assertEqual(
                    SYSTEM.choose_call(replace(turn, simulation_evaluator=lambda calls: choice)),
                    choice,
                )
        two_suited = _context(HandProfile(13, (3, 0, 5, 5)), auction)
        candidates = []

        def choose(calls):
            candidates.append(calls)
            return _bid("5C")

        self.assertEqual(SYSTEM.choose_call(replace(two_suited, simulation_evaluator=choose)),
                         _bid("5C"))
        self.assertEqual(set(candidates[0]), {PassCall.PASS, _bid("5C"), _bid("5D")})
        reply = _context(
            HandProfile(4, (3, 3, 4, 3)), (*auction, "X", "PASS"), Seat.SOUTH,
        )
        self.assertIs(SYSTEM.choose_call(reply), PassCall.PASS)
        length = _context(
            HandProfile(4, (2, 3, 5, 3)), (*auction, "X", "PASS"), Seat.SOUTH,
        )
        self.assertIs(
            SYSTEM.choose_call(replace(length, simulation_evaluator=lambda calls: PassCall.PASS)),
            PassCall.PASS,
        )
        self.assertEqual(
            SYSTEM.choose_call(replace(length, simulation_evaluator=lambda calls: _bid("5D"))),
            _bid("5D"),
        )
        inferred = _infer_public_suit_lengths(length, (MODULE,), _bid("5D"))
        self.assertEqual(inferred[Denomination.DIAMONDS].minimum, 5)
        three_level = _context(
            HandProfile(4, (3, 4, 3, 3)),
            ("1C", "1H", "PASS", "3S", "X", "PASS"), Seat.SOUTH,
        )
        self.assertIs(SYSTEM.choose_call(three_level), PassCall.PASS)

    def test_four_level_direct_and_five_level_new_suits_use_high_level_simulation(self) -> None:
        cases = (
            (("1D", "4C", "PASS", "4H"), HandProfile(13, (3, 3, 6, 1)), "5D"),
            (("1C", "4H", "PASS", "4S"), HandProfile(13, (3, 1, 6, 3)), "5D"),
            (("1D", "4H", "PASS", "5C"), HandProfile(13, (6, 1, 3, 3)), "5S"),
            (("1C", "4H", "PASS", "5D"), HandProfile(13, (6, 1, 3, 3)), "5S"),
            (("1C", "4D", "PASS", "5H"), HandProfile(13, (6, 3, 1, 3)), "5S"),
            (("1C", "4H", "PASS", "5S"), HandProfile(13, (3, 1, 6, 3)), "6D"),
            (("1C", "4S", "PASS", "5D"), HandProfile(13, (1, 6, 3, 3)), "5H"),
        )
        for auction, hand, suit_bid in cases:
            with self.subTest(auction=auction):
                turn = _context(hand, auction)
                self.assertEqual(_simulation_unconstrained_entries(turn.auction, Seat.NORTH, SYSTEM), ())
                for choice in (PassCall.PASS, _bid(suit_bid)):
                    self.assertEqual(
                        SYSTEM.choose_call(replace(turn, simulation_evaluator=lambda calls: choice)),
                        choice,
                    )

        auction = ("1C", "4H", "PASS", "5S")
        turn = _context(HandProfile(15, (2, 1, 5, 5)), auction)
        self.assertIs(SYSTEM.choose_call(turn), DoubleCall.DOUBLE)
        reply = _context(
            HandProfile(4, (2, 3, 5, 3)), (*auction, "X", "PASS"), Seat.SOUTH,
        )
        self.assertEqual(
            SYSTEM.choose_call(replace(reply, simulation_evaluator=lambda calls: _bid("6D"))),
            _bid("6D"),
        )
        inferred = _infer_public_suit_lengths(reply, (MODULE,), _bid("6D"))
        self.assertEqual(inferred[Denomination.DIAMONDS].minimum, 5)
        after_six = _context(
            HandProfile(10, (2, 3, 5, 3)), (*auction, "6D", "PASS"), Seat.SOUTH,
        )
        self.assertIs(SYSTEM.choose_call(after_six), PassCall.PASS)
        for excluded in (("1C", "4H", "PASS", "5H"), ("1C", "4H", "PASS", "5C")):
            self.assertIsNone(MODULE.choose(_context(HandProfile(15, (2, 1, 5, 5)), excluded)))

    def test_high_level_takeout_double_describes_only_actual_support(self) -> None:
        auction = ("1C", "1H", "PASS", "4S")
        turn = _context(HandProfile(15, (2, 1, 5, 5)), auction)
        self.assertIs(SYSTEM.choose_call(turn), DoubleCall.DOUBLE)
        balanced = _context(HandProfile(16, (2, 4, 3, 4)), auction)
        self.assertIs(SYSTEM.choose_call(balanced), DoubleCall.DOUBLE)
        signal = next(
            signal for signal in MODULE.public_signals
            if signal.opening_call == _bid("1C")
            and signal.after_opening_calls == (_bid("1H"), PassCall.PASS, _bid("4S"))
            and signal.call is DoubleCall.DOUBLE
        )
        self.assertEqual(dict((suit, (minimum, maximum))
                              for suit, minimum, maximum in signal.suit_lengths), {
            Denomination.SPADES: (None, 2),
            Denomination.CLUBS: (3, None),
            Denomination.DIAMONDS: (3, None),
        })
        condition = SYSTEM.dealer_call_condition(turn, DoubleCall.DOUBLE)
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("spades(north) <= 2", expression)
        self.assertIn("diamonds(north) >= 3", expression)
        self.assertNotIn("hearts(north)", expression)

    def test_responder_does_not_raise_with_weak_values_or_above_game(self) -> None:
        weak = _context(
            HandProfile(4, (2, 4, 4, 3)),
            ("1C", "1H", "PASS", "1S", "2D", "PASS"), Seat.SOUTH,
        )
        self.assertIs(SYSTEM.choose_call(weak), PassCall.PASS)
        for hcp in (4, 10):
            response = _context(
                HandProfile(hcp, (3, 4, 3, 3)),
                ("1H", "1S", "PASS", "3C", "4H", "PASS"), Seat.SOUTH,
            )
            self.assertIs(SYSTEM.choose_call(response), PassCall.PASS)
            minor_game = _context(
                HandProfile(hcp, (3, 3, 3, 4)),
                ("1C", "1H", "PASS", "4S", "5C", "PASS"), Seat.SOUTH,
            )
            self.assertIs(SYSTEM.choose_call(minor_game), PassCall.PASS)

    def test_fourth_seat_raises_and_notrump_calls_are_out_of_scope(self) -> None:
        hand = HandProfile(13, (4, 3, 3, 3))
        raised = _context(hand, ("1C", "1H", "PASS", "2H"))
        notrump = _context(hand, ("1C", "1H", "PASS", "1NT"))

        self.assertIsNone(MODULE.choose(raised))
        self.assertIsNone(MODULE.choose(notrump))


if __name__ == "__main__":
    unittest.main()
