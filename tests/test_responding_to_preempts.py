import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import _auction_state
from bridge_sim.systems import (
    AuctionStateGenerator,
    AuctionStrength,
    DecisionContext,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(opening: str, interference: str = "PASS") -> DecisionContext:
    overcall = (
        PassCall.PASS if interference == "PASS"
        else DoubleCall.DOUBLE if interference == "X"
        else bid(interference)
    )
    standing = bid(interference) if isinstance(overcall, Bid) else bid(opening)
    bidder = Seat.EAST if isinstance(overcall, Bid) else Seat.NORTH
    return DecisionContext(
        hand=HandProfile(6, (5, 5, 2, 1)),
        auction=(AuctionEntry(Seat.NORTH, bid(opening)), AuctionEntry(Seat.EAST, overcall)),
        legal_calls=_legal_calls(standing, bidder, 2 if interference == "X" else 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def two_level_context(*calls: str, shape=(3, 3, 3, 4)) -> DecisionContext:
    auction = tuple(
        AuctionEntry(
            tuple(Seat)[index % 4],
            PassCall.PASS if call == "PASS" else DoubleCall.DOUBLE if call == "X" else bid(call),
        )
        for index, call in enumerate(calls)
    )
    seat = tuple(Seat)[len(calls) % 4]
    legal_calls, _ = _auction_state(auction, Seat.NORTH, seat)
    return DecisionContext(
        HandProfile(7, shape), auction, legal_calls, seat, Seat.NORTH, Vulnerability.NONE,
    )


class RespondingToPreemptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/responding-to-preempts.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_three_level_candidates_and_all_selected_strains(self) -> None:
        for opening, own_game, expected in (
            ("3C", "5C", {"PASS", "3NT", "5C", "4H", "4S"}),
            ("3D", "5D", {"PASS", "3NT", "5D", "4H", "4S"}),
            ("3H", "4H", {"PASS", "3NT", "4H", "4S"}),
            ("3S", "4S", {"PASS", "3NT", "4S", "4H"}),
        ):
            for winner in expected:
                with self.subTest(opening=opening, winner=winner):
                    seen = []

                    def evaluate(candidates):
                        seen.append({str(call) for call in candidates})
                        return PassCall.PASS if winner == "PASS" else bid(winner)

                    context = replace(response_context(opening), simulation_evaluator=evaluate)
                    result = self.module.choose(context)
                    self.assertIsNotNone(result)
                    assert result is not None
                    if winner in ("PASS", "3NT", own_game):
                        self.assertEqual(str(result.call), winner)
                    else:
                        level = 3 if bid("3" + winner[1:]).order > bid(opening).order else 4
                        self.assertEqual(str(result.call), f"{level}{winner[1:]}")
                    self.assertEqual(seen, [expected])

    def test_minor_game_maps_to_cheapest_level_and_allows_weak_actual_hand(self) -> None:
        for opening, game, response in (
            ("3C", "5D", "3D"),
            ("3D", "5C", "4C"),
            ("3H", "5D", "4D"),
            ("3S", "5C", "4C"),
        ):
            with self.subTest(opening=opening):
                def evaluate(candidates):
                    self.assertIn(bid(game), candidates)
                    return bid(game)

                context = replace(
                    response_context(opening), hand=HandProfile(6, (1, 1, 5, 6)),
                    simulation_evaluator=evaluate,
                )
                self.assertEqual(str(self.system.choose_call(context)), response)

    def test_interference_filters_illegal_games_and_maps_to_cheapest_legal_bid(self) -> None:
        for interference, winner, expected_response, expected_candidates in (
            ("3S", "4H", "4H", {"PASS", "3NT", "5C", "4H", "4S"}),
            ("4H", "4S", "4S", {"PASS", "5C", "4S"}),
            ("X", "4S", "3S", {"PASS", "3NT", "5C", "4H", "4S"}),
        ):
            with self.subTest(interference=interference):
                def evaluate(candidates):
                    self.assertEqual({str(call) for call in candidates}, expected_candidates)
                    return bid(winner)

                result = self.module.choose(replace(
                    response_context("3C", interference), simulation_evaluator=evaluate,
                ))
                assert result is not None
                self.assertEqual(str(result.call), expected_response)

    def test_four_minor_candidates_and_high_opening_passes(self) -> None:
        for opening in ("4C", "4D"):
            def evaluate(candidates):
                self.assertEqual({str(call) for call in candidates}, {"PASS", f"5{opening[1]}", "4S"})
                return bid("4S")

            context = replace(
                response_context(opening), hand=HandProfile(20, (5, 4, 2, 2)),
                simulation_evaluator=evaluate,
            )
            result = self.module.choose(context)
            assert result is not None
            self.assertEqual(str(result.call), "4S")
        for opening in ("4H", "4S", "5C", "5D"):
            for interference in ("PASS", "X"):
                with self.subTest(opening=opening, interference=interference):
                    result = self.module.choose(response_context(opening, interference))
                    assert result is not None
                    self.assertIs(result.call, PassCall.PASS)

    def test_jump_overcall_uses_weak_two_inquiry_and_shortness_reply(self) -> None:
        for prefix, opponent in (
            ((), "PASS"),
            (("1C",), "PASS"),
            (("1C", "PASS", "PASS"), "X"),
        ):
            with self.subTest(prefix=prefix, opponent=opponent):
                start = (*prefix, "2S", opponent)
                advance = replace(
                    two_level_context(*start),
                    preempt_response_evaluator=lambda parts, games, preferred, hcp: (
                        False, False, preferred[0], parts[0],
                    ),
                )
                self.assertEqual(self.system.choose_call(advance), bid("2NT"))
                rebid = two_level_context(*start, "2NT", "PASS", shape=(6, 3, 3, 1))
                public = _context_with_public_signals(rebid, self.system.modules)
                self.assertTrue(public.one_round_forcing)
                self.assertEqual(
                    self.system.choose_call(replace(rebid, preempt_maximum_evaluator=lambda: True)),
                    bid("3C"),
                )

    def test_high_jump_overcall_reuses_preempt_response_and_public_meaning(self) -> None:
        for prefix in ((), ("1D",), ("1D", "PASS", "PASS")):
            with self.subTest(prefix=prefix):
                context = replace(
                    two_level_context(*prefix, "3C", "3H", shape=(5, 2, 3, 3)),
                    simulation_evaluator=lambda calls: bid("4S"),
                )
                self.assertEqual(self.system.choose_call(context), bid("3S"))
                rebid = two_level_context(*prefix, "3C", "3H", "3S", "PASS")
                public = _context_with_public_signals(rebid, self.system.modules)
                self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)

    def test_public_promises_and_generic_game_forcing_continuation(self) -> None:
        for interference, response, suit in (
            ("PASS", "3S", Denomination.SPADES),
            ("X", "3S", Denomination.SPADES),
            ("3H", "3S", Denomination.SPADES),
            ("3S", "4D", Denomination.DIAMONDS),
            ("PASS", "3NT", None),
        ):
            with self.subTest(interference=interference, response=response):
                context = response_context("3C", interference)
                auction = (
                    *context.auction,
                    AuctionEntry(Seat.SOUTH, bid(response)),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                )
                opener = replace(
                    context, hand=HandProfile(8, (3, 2, 1, 7)),
                    auction=auction, seat=Seat.NORTH,
                    legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
                )
                replayed = _context_with_public_signals(opener, self.system.modules)
                self.assertIs(replayed.auction_strength, AuctionStrength.GAME_FORCING)
                assert replayed.partner_hcp_range is not None
                self.assertGreaterEqual(replayed.partner_hcp_range[0], 14)
                if suit is not None:
                    self.assertGreaterEqual(replayed.fit_states[suit].partner_length.minimum, 5)
                generator = AuctionStateGenerator(self.system.modules, fallback=self.system.fallback)
                for index, entry in enumerate(auction):
                    generator.advance(entry, replace(opener, auction=auction[:index], seat=entry.seat))
                incremental = generator.context_for(opener)
                self.assertEqual(incremental.partner_hcp_range, replayed.partner_hcp_range)
                self.assertEqual(incremental.auction_strength, replayed.auction_strength)
                if response == "3S":
                    def evaluate(candidates):
                        self.assertIn(bid("4S"), candidates)
                        return bid("4S")

                    for system in (
                        self.system,
                        load_system(ROOT / "systems/six-card-preempts.toml"),
                        load_system(ROOT / "systems/traditional-preempts.toml"),
                    ):
                        chosen = system.choose_call(replace(opener, simulation_evaluator=evaluate))
                        self.assertEqual(chosen, bid("4S"))

    def test_four_minor_major_game_shows_length_without_fourteen_hcp(self) -> None:
        for opening, response in (("4C", "4H"), ("4D", "4S")):
            with self.subTest(opening=opening):
                initial = response_context(opening)
                continuation = replace(
                    initial,
                    auction=(
                        *initial.auction,
                        AuctionEntry(Seat.SOUTH, bid(response)),
                        AuctionEntry(Seat.WEST, PassCall.PASS),
                    ),
                    seat=Seat.NORTH,
                )
                public = _context_with_public_signals(continuation, self.system.modules)
                self.assertEqual(
                    public.fit_states[bid(response).denomination].partner_length.minimum,
                    5,
                )
                self.assertIsNotNone(public.partner_hcp_range)
                assert public.partner_hcp_range is not None
                self.assertEqual(public.partner_hcp_range[0], 0)

    def test_module_does_not_repeat_the_initial_response_on_later_rounds(self) -> None:
        context = response_context("3C")
        later = replace(
            context,
            auction=(
                *context.auction,
                AuctionEntry(Seat.SOUTH, bid("3S")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            seat=Seat.NORTH,
        )
        self.assertIsNone(self.module.choose(later))

    def test_both_preempt_modules_import_high_and_two_level_responses(self) -> None:
        def evaluate(parts, games, preferred, hcp):
            self.assertTrue(set(preferred) <= set(games))
            self.assertIsNone(hcp)
            return False, True, preferred[0], parts[0]

        for name in ("six-card-preempts", "traditional-preempts"):
            module = load_module(ROOT / f"systems/modules/{name}.toml")
            result = module.choose(response_context("4H"))
            assert result is not None
            self.assertIs(result.call, PassCall.PASS)
            result = module.choose(replace(
                response_context("2H"), preempt_response_evaluator=evaluate,
            ))
            assert result is not None
            self.assertIs(result.call, PassCall.PASS)

    def test_two_level_initial_minimum_maximum_branches(self) -> None:
        cases = (
            ((1, 2, 5, 5), True, False, "PASS", "4H"),
            ((3, 1, 4, 5), True, False, "PASS", "3NT"),
            ((5, 1, 4, 3), True, False, "PASS", "2NT"),
            ((5, 1, 4, 3), False, True, "2S", "2S"),
            ((5, 1, 4, 3), False, True, "PASS", "PASS"),
            ((5, 1, 4, 3), False, False, "PASS", "2NT"),
        )
        for shape, minimum_game, maximum_partscore, best_partscore, expected in cases:
            with self.subTest(shape=shape, expected=expected, minimum_game=minimum_game):
                def evaluate(partscores, games, preferred, hcp_range):
                    self.assertIn(PassCall.PASS, partscores)
                    self.assertIn(bid("4H"), games)
                    self.assertIn(bid("3NT"), games)
                    self.assertEqual(hcp_range, (0, 11))
                    return minimum_game, maximum_partscore, preferred[0], (
                        PassCall.PASS if best_partscore == "PASS" else bid(best_partscore)
                    )

                selected = self.system.choose_call(replace(
                    two_level_context("2H", "PASS", shape=shape),
                    preempt_response_evaluator=evaluate,
                ))
                self.assertEqual(str(selected), expected)

    def test_initial_partscore_change_of_suit_is_nonforcing_and_opener_passes(self) -> None:
        for interference in ("PASS", "X", "2H"):
            with self.subTest(interference=interference):
                context = two_level_context("2D", interference, "2S", "PASS")
                public = _context_with_public_signals(context, self.system.modules)
                self.assertIsNot(public.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(public.fit_states[Denomination.SPADES].partner_length.minimum, 5)
                self.assertIs(self.system.choose_call(context), PassCall.PASS)

    def test_blocked_two_notrump_uses_direct_simulation_and_new_suit_game_force(self) -> None:
        context = two_level_context("2D", "3C", shape=(5, 1, 3, 4))

        def evaluate(candidates):
            self.assertEqual(set(map(str, candidates)), {"PASS", "3NT", "5D", "4S"})
            return bid("4S")

        self.assertEqual(
            self.system.choose_call(replace(context, simulation_evaluator=evaluate)), bid("3S"),
        )
        public = _context_with_public_signals(
            two_level_context("2D", "3C", "3S", "PASS"), self.system.modules,
        )
        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(public.fit_states[Denomination.SPADES].partner_length.minimum, 5)
        continuation = two_level_context(
            "2D", "PASS", "2NT", "PASS", "3C", "PASS", "3S", "PASS",
            shape=(3, 2, 6, 2),
        )
        self.assertEqual(self.system.choose_call(replace(
            continuation, simulation_evaluator=lambda candidates: candidates[0],
        )), bid("4S"))
        assert public.partner_hcp_range is not None
        self.assertEqual(public.partner_hcp_range[0], 0)

    def test_opener_shortness_minimum_ceiling_and_maximum(self) -> None:
        for opening, shape, maximum, expected in (
            ("2S", (6, 1, 3, 3), False, "3H"),
            ("2D", (3, 1, 6, 3), False, "3D"),
            ("2D", (3, 1, 6, 3), True, "3H"),
            ("2S", (6, 3, 2, 2), False, "3S"),
            ("2S", (6, 3, 2, 2), True, "3NT"),
            ("2S", (6, 1, 5, 1), True, "3C"),
        ):
            with self.subTest(opening=opening, maximum=maximum, expected=expected):
                self.assertEqual(str(self.system.choose_call(replace(
                    two_level_context(opening, "PASS", "2NT", "PASS", shape=shape),
                    preempt_maximum_evaluator=lambda: maximum,
                ))), expected)

    def test_inquiry_public_shortness_and_game_force(self) -> None:
        for opening, answer, forcing in (
            ("2S", "3C", False), ("2D", "3D", False),
            ("2D", "3H", True), ("2S", "3NT", True),
        ):
            with self.subTest(opening=opening, answer=answer):
                context = two_level_context(opening, "PASS", "2NT", "PASS", answer, "PASS")
                public = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(public.auction_strength is AuctionStrength.GAME_FORCING, forcing)
                if answer == "3C":
                    self.assertEqual(public.fit_states[Denomination.CLUBS].partner_length.maximum, 1)
                if answer == "3NT":
                    self.assertTrue(all(
                        fit.partner_length.minimum >= 2 for fit in public.fit_states.values()
                    ))

    def test_inquiry_replies_deny_only_cheaper_legal_shortages(self) -> None:
        for opening, interference, answer, denied, shown in (
            ("2D", "PASS", "3D", ("C",), None),
            ("2H", "PASS", "3H", ("C", "D"), None),
            ("2S", "PASS", "3S", ("C", "D", "H"), None),
            ("2S", "PASS", "3D", ("C",), "D"),
            ("2S", "PASS", "3H", ("C", "D"), "H"),
            ("2D", "PASS", "3S", ("C", "H"), "S"),
            ("2H", "3C", "3H", ("D",), None),
        ):
            with self.subTest(opening=opening, interference=interference, answer=answer):
                context = two_level_context(opening, "PASS", "2NT", interference, answer, "PASS")
                public = _context_with_public_signals(context, self.system.modules)
                script = generate_dealer_script(
                    perspective=context.seat, hand=None, auction=context.auction,
                    partner_system=self.system, opponent_system=self.system,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    unconstrained_entries=(3,) if interference == "3C" else (),
                )
                for suit in denied:
                    self.assertGreaterEqual(
                        public.fit_states[Denomination(suit)].partner_length.minimum, 2,
                    )
                    name = {"C": "clubs", "D": "diamonds", "H": "hearts"}[suit]
                    self.assertIn(f"{name}(north) >= 2", script)
                if shown is not None:
                    self.assertEqual(public.fit_states[Denomination(shown)].partner_length.maximum, 1)
                if interference == "3C":
                    self.assertEqual(public.fit_states[Denomination.CLUBS].partner_length.minimum, 0)

    def test_responder_after_inquiry_maps_new_games_and_preserves_legal_choices(self) -> None:
        for answer, winner, expected in (
            ("3C", "4S", "3S"), ("3C", "3D", "3D"),
            ("3C", "3NT", "3NT"), ("3C", "5D", "5D"),
            ("3H", "4S", "3S"), ("3NT", "PASS", "PASS"),
        ):
            with self.subTest(answer=answer, winner=winner):
                def evaluate(candidates):
                    self.assertTrue(set(candidates) <= context.legal_calls)
                    if answer == "3H":
                        self.assertNotIn(PassCall.PASS, candidates)
                        self.assertNotIn(bid("3D"), candidates)
                    return PassCall.PASS if winner == "PASS" else bid(winner)

                context = two_level_context(
                    "2D", "PASS", "2NT", "PASS", answer, "PASS", shape=(5, 3, 2, 3),
                )
                chosen = self.system.choose_call(replace(context, simulation_evaluator=evaluate))
                self.assertEqual(str(chosen), expected)
        public = _context_with_public_signals(
            two_level_context("2D", "PASS", "2NT", "PASS", "3C", "PASS", "3S", "PASS"),
            self.system.modules,
        )
        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(public.fit_states[Denomination.SPADES].partner_length.minimum, 5)


if __name__ == "__main__":
    unittest.main()
