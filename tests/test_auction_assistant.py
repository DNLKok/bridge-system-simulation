import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    BiddingModule,
    BiddingRule,
    CompositeBiddingSystem,
    DecisionContext,
    OutOfBookDecision,
    PublicAuctionObservation,
    PublicAuctionSignal,
    RuleCondition,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
ONE_NT_SYSTEM = ROOT / "systems" / "one-no-trump-15-17.toml"
PASSOUT_SYSTEM = ROOT / "systems" / "passout-cheapest-call.toml"
PREEMPT_SYSTEM = ROOT / "systems" / "traditional-preempts.toml"
SIMPLE_OVERCALL_SYSTEM = ROOT / "systems" / "simple-overcalls.toml"
STANDARD_OPENINGS_SYSTEM = ROOT / "systems" / "standard-openings.toml"
STANDARD_STAYMAN_JACOBY_SYSTEM = (
    ROOT / "systems" / "standard-stayman-jacoby.toml"
)
HAND = CardHand(("AKQ", "JT9", "876", "5432"))


class AuctionAssistantTests(unittest.TestCase):
    def test_dealer_replay_keeps_target_legal_calls_for_historical_signals(self) -> None:
        two_hearts, three_hearts, four_hearts = (
            Bid(level, Denomination.HEARTS) for level in (2, 3, 4)
        )
        passed = PassCall.PASS
        rule = BiddingRule(
            "forcing-raise",
            RuleCondition(
                auction_strength=AuctionStrength.GAME_FORCING,
                after_opening_calls=(passed, three_hearts, passed),
                min_hcp=9,
            ),
            (four_hearts,),
        )
        signal = PublicAuctionSignal(
            after_opening_calls=(passed,),
            call=three_hearts,
            call_above=None,
            establishes_fit=None,
            rejects_fit=None,
            sets_auction_strength=AuctionStrength.GAME_FORCING,
            establishes_invitation=False,
            opening_call=two_hearts,
            preempt_response_stage="blocked_initial",
        )
        module = BiddingModule("example", "1", "Example", (rule,), public_signals=(signal,))
        policy = CompositeBiddingSystem(
            "example", "1", "Example", (module,), OutOfBookDecision.OUT_OF_BOOK,
        )
        script = generate_dealer_script(
            perspective=Seat.EAST,
            hand=None,
            auction=(
                AuctionEntry(Seat.NORTH, two_hearts),
                AuctionEntry(Seat.EAST, passed),
                AuctionEntry(Seat.SOUTH, three_hearts),
                AuctionEntry(Seat.WEST, passed),
                AuctionEntry(Seat.NORTH, four_hearts),
            ),
            partner_system=policy,
            opponent_system=policy,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

        # The historical 3H is replayed with 2NT blocked for the 4H target.
        self.assertIn("// north 4H: (hcp(north) >= 9)", script)

    def test_legacy_dealer_context_keeps_hand_dependent_candidate_selection(self) -> None:
        bid = Bid(2, Denomination.HEARTS)
        rule = BiddingRule(
            "compare-hearts", RuleCondition(), (bid,), evaluate_calls=True,
            evaluate_suit_lengths=((Denomination.HEARTS, 4, None),),
        )
        module = BiddingModule("example", "1.0", "Example", (rule,))
        policy = CompositeBiddingSystem("example", "1.0", "Example", (module,), PassCall.PASS)

        def context(hearts: int) -> DecisionContext:
            return DecisionContext(
                HandProfile(10, (7 - hearts, hearts, 3, 3)), (),
                frozenset((PassCall.PASS, bid)), Seat.NORTH, Seat.NORTH, Vulnerability.NONE,
            )

        self.assertTrue(policy.dealer_call_condition(context(4), bid).selects_call)
        with self.assertRaisesRegex(ValueError, "Call 2H is inconsistent"):
            policy.dealer_call_condition(context(3), bid)

    def test_public_dealer_simulation_uses_candidate_bounds_for_each_suit(self) -> None:
        spades, hearts = (Bid(2, suit) for suit in (Denomination.SPADES, Denomination.HEARTS))
        passed = PassCall.PASS
        rule = BiddingRule(
            "compare-majors", RuleCondition(), (passed, spades, hearts), evaluate_calls=True,
            evaluate_suit_lengths=((Denomination.SPADES, 4, 5), (Denomination.HEARTS, 4, 5)),
        )
        module = BiddingModule("example", "1", "Example", (rule,))
        policy = CompositeBiddingSystem("example", "1", "Example", (module,), passed)
        observation = PublicAuctionObservation(
            (), frozenset((passed, spades, hearts)), Seat.EAST, Seat.EAST, Vulnerability.NONE,
        )

        for bid, suit in ((spades, "spades"), (hearts, "hearts")):
            with self.subTest(bid=bid):
                condition = policy.dealer_call_condition(observation, bid)
                self.assertTrue(condition.selects_call)
                self.assertEqual(condition.expressions, (f"({suit}(east) >= 4)", f"({suit}(east) <= 5)"))
        self.assertEqual(policy.dealer_call_condition(observation, passed).expressions, ())

    def test_public_dealer_simulation_opt_in_uses_source_bounds_for_mapped_calls(self) -> None:
        spades, hearts = (Bid(4, suit) for suit in (Denomination.SPADES, Denomination.HEARTS))
        notrump, clubs = Bid(2, Denomination.NOTRUMP), Bid(3, Denomination.CLUBS)
        rule = BiddingRule(
            "show-major", RuleCondition(min_hcp=10), (spades, hearts), evaluate_calls=True,
            evaluate_suit_lengths=((Denomination.SPADES, 5, None), (Denomination.HEARTS, 5, None)),
            simulated_call_map=((spades, notrump), (hearts, notrump)),
            simulate_hypothetical_contracts=True, dealer_constraint_from_when=True,
        )
        module = BiddingModule("example", "1", "Example", (rule, BiddingRule("clubs", RuleCondition(), (clubs,))))
        policy = CompositeBiddingSystem("example", "1", "Example", (module,), PassCall.PASS)
        observation = PublicAuctionObservation(
            (), frozenset((notrump, clubs)), Seat.NORTH, Seat.NORTH, Vulnerability.NONE,
        )

        either_major = "((spades(north) >= 5) || (hearts(north) >= 5))"
        condition = policy.dealer_call_condition(observation, notrump)
        self.assertTrue(condition.selects_call)
        self.assertEqual(condition.expressions, ("(hcp(north) >= 10)", either_major))
        self.assertEqual(
            policy.dealer_call_condition(observation, clubs).expressions,
            (f"!((hcp(north) >= 10) && {either_major})",),
        )

    def test_public_dealer_simulation_opt_in_checks_availability_before_later_rules(self) -> None:
        bid = Bid(2, Denomination.HEARTS)
        passed = PassCall.PASS
        rule = BiddingRule(
            "compare-hearts", RuleCondition(), (bid, passed), evaluate_calls=True,
            evaluate_suit_lengths=((Denomination.HEARTS, 5, None),),
            dealer_constraint_from_when=True,
        )
        module = BiddingModule("example", "1", "Example", (rule, BiddingRule("hearts", RuleCondition(), (bid,))))
        policy = CompositeBiddingSystem("example", "1", "Example", (module,), passed)
        observation = PublicAuctionObservation(
            (), frozenset((passed, bid)), Seat.NORTH, Seat.NORTH, Vulnerability.NONE,
        )

        # A short-heart hand still activates the higher rule via its PASS candidate.
        self.assertEqual(policy.dealer_call_condition(observation, bid).expressions, ("(hearts(north) >= 5)",))

    def test_public_dealer_simulation_implicit_pass_requires_an_eligible_candidate(self) -> None:
        bid = Bid(2, Denomination.HEARTS)
        passed = PassCall.PASS
        rule = BiddingRule(
            "compare-hearts", RuleCondition(), (bid,), evaluate_calls=True,
            evaluate_suit_lengths=((Denomination.HEARTS, 5, None),),
            dealer_constraint_from_when=True,
        )
        observation = PublicAuctionObservation(
            (), frozenset((passed, bid)), Seat.NORTH, Seat.NORTH, Vulnerability.NONE,
        )
        for require_configured, expected, selects_call in (
            (False, "(hearts(north) >= 5)", True),
            (True, "!((hearts(north) >= 5))", False),
        ):
            with self.subTest(require_configured=require_configured):
                module = BiddingModule("example", "1", "Example", (
                    replace(rule, require_configured_simulation=require_configured),
                ))
                policy = CompositeBiddingSystem("example", "1", "Example", (module,), passed)
                condition = policy.dealer_call_condition(observation, passed)
                self.assertEqual(condition.expressions, (expected,))
                self.assertEqual(condition.selects_call, selects_call)

    def test_standard_opening_dealer_constraints_enforce_rule_of_20_and_suit_choice(
        self,
    ) -> None:
        script = generate_dealer_script(
            perspective=Seat.EAST,
            hand=HAND,
            auction=(AuctionEntry(Seat.NORTH, Bid(1, Denomination.SPADES)),),
            partner_system=STANDARD_OPENINGS_SYSTEM,
            opponent_system=STANDARD_OPENINGS_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            generate=1_000_000,
        )

        self.assertIn(
            "((hcp(north) + spades(north) + hearts(north)) >= 20)",
            script,
        )
        self.assertIn("(hcp(north) >= 12)", script)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "standard-opening.dealer"
            path.write_text(script, encoding="utf-8")
            board = next(DealerProvider().generate(path))

        hand = board.hands[Seat.NORTH]
        spades, hearts, diamonds, clubs = hand.shape
        rule_of_20 = hand.hcp + sum(sorted(hand.shape, reverse=True)[:2])
        self.assertTrue(hand.hcp >= 12 or rule_of_20 >= 20)
        self.assertGreaterEqual(spades, 5)
        self.assertFalse(
            (hearts >= 5 and hearts > spades)
            or (diamonds >= 4 and diamonds > spades)
            or (clubs >= 2 and clubs > spades)
        )

    def test_opening_and_pass_dealer_constraints_include_twelve_hcp_exception(self) -> None:
        system = load_system(STANDARD_OPENINGS_SYSTEM)
        context = DecisionContext(
            hand=CardHand(("A72", "764", "AT3", "A864")).profile,
            auction=(),
            legal_calls=frozenset({
                PassCall.PASS,
                *(Bid(1, denomination) for denomination in Denomination),
                Bid(2, Denomination.CLUBS),
                Bid(2, Denomination.NOTRUMP),
            }),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        for call, cards, accepted in (
            (Bid(1, Denomination.CLUBS), "SA72, H764, DAT3, CA864", True),
            (PassCall.PASS, "SA72, H764, DAT3, CA864", False),
            (Bid(1, Denomination.CLUBS), "SK72, H764, DAT3, CA864", False),
            (PassCall.PASS, "SK72, H764, DAT3, CA864", True),
        ):
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                condition = system.dealer_call_condition(context, call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opening.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_generates_predeal_and_positive_rule_constraint_for_prior_bid(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.EAST,
            hand=HAND,
            auction=(
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),
            ),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=ONE_NT_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NORTH_SOUTH,
            produce=2,
        )

        self.assertIn("generate 100000000", script)
        self.assertIn("produce 2", script)
        self.assertIn("vulnerable ns", script)
        self.assertIn("predeal east SAKQ, HJT9, D876, C5432", script)
        self.assertIn("(hcp(north) >= 15)", script)
        self.assertIn(
            "shape(north, any 4333 + any 4432 + any 5332)",
            script,
        )
        self.assertIn("action printpbn", script)

    def test_constrains_pass_by_negating_the_available_one_nt_rule(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.EAST,
            hand=HAND,
            auction=(AuctionEntry(Seat.NORTH, PassCall.PASS),),
            partner_system=ONE_NT_SYSTEM,
            opponent_system=ONE_NT_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

        self.assertIn(
            "condition (!((hcp(north) >= 15)",
            script,
        )

    def test_gf_club_rebid_constraints_allow_strong_stayman_two_clubs(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.WEST,
            hand=CardHand(("AQ7", "QT86", "KJT", "QJ8")),
            auction=(
                AuctionEntry(Seat.WEST, Bid(1, Denomination.NOTRUMP)),
                AuctionEntry(Seat.NORTH, PassCall.PASS),
                AuctionEntry(Seat.EAST, Bid(2, Denomination.CLUBS)),
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, Bid(2, Denomination.DIAMONDS)),
                AuctionEntry(Seat.NORTH, PassCall.PASS),
                AuctionEntry(Seat.EAST, Bid(3, Denomination.CLUBS)),
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
            ),
            partner_system=STANDARD_STAYMAN_JACOBY_SYSTEM,
            opponent_system=STANDARD_STAYMAN_JACOBY_SYSTEM,
            dealer=Seat.WEST,
            vulnerability=Vulnerability.NONE,
            generate=1_000_000,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gf-stayman-clubs.dealer"
            path.write_text(script, encoding="utf-8")
            board = next(DealerProvider().generate(path))

        east = board.hands[Seat.EAST]
        self.assertGreaterEqual(east.hcp, 9)
        self.assertGreaterEqual(east.shape[3], 5)
        self.assertTrue(east.shape[0] == 4 or east.shape[1] == 4)

    def test_translates_suit_preempt_constraints_to_dealer_syntax(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.EAST,
            hand=HAND,
            auction=(AuctionEntry(Seat.NORTH, Bid(2, Denomination.DIAMONDS)),),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=PREEMPT_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

        self.assertIn("(hcp(north) >= 4)", script)
        self.assertIn("(hcp(north) <= 10)", script)
        self.assertIn("(diamonds(north) >= 6)", script)
        self.assertIn("(diamonds(north) <= 6)", script)
        self.assertIn("(hcp(north, diamonds) >= 4)", script)
        self.assertIn("(spades(north) <= 3)", script)
        self.assertIn("(hearts(north) <= 3)", script)
        self.assertIn("(clubs(north) > diamonds(north))", script)

    def test_translates_and_executes_major_overcall_stopper_constraints(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=HAND,
            auction=(
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.HEARTS)),
                AuctionEntry(Seat.EAST, Bid(1, Denomination.NOTRUMP)),
            ),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=SIMPLE_OVERCALL_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            unconstrained_entries=(0,),
            generate=1_000_000,
        )

        self.assertIn("hascard(east, AH)", script)
        self.assertIn("hascard(east, KH)", script)
        self.assertIn("(hearts(east) >= 3)", script)
        self.assertIn("(hearts(east) >= 4)", script)
        self.assertIn("(hearts(east) >= 5)", script)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "simple-overcall.dealer"
            path.write_text(script, encoding="utf-8")
            board = next(DealerProvider().generate(path))

        hand = board.hands[Seat.EAST]
        hearts = hand.suits[1]
        stopped = (
            "A" in hearts
            or "K" in hearts
            or ("Q" in hearts and len(hearts) >= 3)
            or ("J" in hearts and len(hearts) >= 4)
            or len(hearts) >= 5
        )
        self.assertIn(hand.hcp, range(15, 19))
        self.assertIn(
            hand.profile.canonical_shape,
            {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)},
        )
        self.assertTrue(stopped)

    def test_dealer_constraints_preserve_longest_qualifying_suit_overcall(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=HAND,
            auction=(
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.HEARTS)),
                AuctionEntry(Seat.EAST, Bid(2, Denomination.CLUBS)),
            ),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=SIMPLE_OVERCALL_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            unconstrained_entries=(0,),
            generate=1_000_000,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "simple-suit-overcall.dealer"
            path.write_text(script, encoding="utf-8")
            board = next(DealerProvider().generate(path))

        hand = board.hands[Seat.EAST]
        spades, _, diamonds, clubs = hand.shape
        hcp = hand.hcp
        club_qualifies = (
            (hcp >= 12 and clubs >= 5)
            or (hcp >= 10 and clubs >= 6)
        )
        spade_qualifies = hcp >= 9 and spades >= 5
        diamond_qualifies = (
            (hcp >= 12 and diamonds >= 5)
            or (hcp >= 10 and diamonds >= 6)
        )
        self.assertTrue(club_qualifies)
        self.assertLessEqual(hcp, 17)
        self.assertFalse(spade_qualifies and spades >= clubs)
        self.assertFalse(diamond_qualifies and diamonds > clubs)

    def test_rejects_a_call_inconsistent_with_a_system(self) -> None:
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            generate_dealer_script(
                perspective=Seat.EAST,
                hand=HAND,
                auction=(
                    AuctionEntry(
                        Seat.NORTH,
                        Bid(1, Denomination.NOTRUMP),
                    ),
                ),
                partner_system=PASSOUT_SYSTEM,
                opponent_system=PASSOUT_SYSTEM,
                dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE,
            )

    def test_requires_the_perspective_to_be_next_to_call(self) -> None:
        with self.assertRaisesRegex(ValueError, "currently awaiting"):
            generate_dealer_script(
                perspective=Seat.NORTH,
                hand=HAND,
                auction=(),
                partner_system=ONE_NT_SYSTEM,
                opponent_system=ONE_NT_SYSTEM,
                dealer=Seat.EAST,
                vulnerability=Vulnerability.NONE,
            )

    def test_skips_policy_constraints_for_hypothetical_auction_entries(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=HAND,
            auction=(
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.CLUBS)),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            partner_system=PASSOUT_SYSTEM,
            opponent_system=PASSOUT_SYSTEM,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            unconstrained_entries=(0, 1),
        )

        self.assertIn("action printpbn", script)
        self.assertNotIn("condition ", script)

    def test_generated_script_runs_with_dealer_and_predeals_known_hand(self) -> None:
        auctions = (
            (
                Seat.EAST,
                (AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),),
                True,
            ),
            (
                Seat.EAST,
                (AuctionEntry(Seat.NORTH, PassCall.PASS),),
                False,
            ),
            (
                Seat.WEST,
                (
                    AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),
                    AuctionEntry(Seat.EAST, PassCall.PASS),
                    AuctionEntry(Seat.SOUTH, PassCall.PASS),
                ),
                True,
            ),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            for index, (perspective, auction, expected_one_nt) in enumerate(auctions):
                with self.subTest(expected_one_nt=expected_one_nt):
                    script_path = Path(temporary_directory) / f"assistant-{index}.txt"
                    script_path.write_text(
                        generate_dealer_script(
                            perspective=perspective,
                            hand=HAND,
                            auction=auction,
                            partner_system=PASSOUT_SYSTEM,
                            opponent_system=ONE_NT_SYSTEM,
                            dealer=Seat.NORTH,
                            vulnerability=Vulnerability.NONE,
                        ),
                        encoding="utf-8",
                    )
                    boards = tuple(
                        DealerProvider().generate(script_path)
                    )

                self.assertEqual(len(boards), 1)
                self.assertEqual(boards[0].hands[perspective], HAND)
                north = boards[0].hand_for(Seat.NORTH)
                matches_one_nt = (
                    15 <= north.hcp <= 17
                    and north.canonical_shape
                    in {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)}
                )
                self.assertEqual(matches_one_nt, expected_one_nt)


if __name__ == "__main__":
    unittest.main()
