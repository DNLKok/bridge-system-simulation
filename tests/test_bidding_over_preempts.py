import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStateGenerator, DecisionContext, PrivateFitState, _context_with_public_signals,
    load_module, load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/bidding-over-preempts.toml"
STOPPER = ("K", "K", "K", "K")


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def act(
    opening: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    stopper: bool = False,
    balancing: bool = False,
) -> DecisionContext:
    honors = STOPPER if stopper else ("", "", "", "")
    if balancing:
        auction = (
            AuctionEntry(Seat.WEST, bid(opening)),
            AuctionEntry(Seat.NORTH, PassCall.PASS),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        seat = Seat.SOUTH
    else:
        auction = (AuctionEntry(Seat.WEST, bid(opening)),)
        seat = Seat.NORTH
    return DecisionContext(
        hand=HandProfile(
            hcp, shape, suit_honors=honors, suit_intermediates=("", "", "", ""),
        ),
        auction=auction,
        legal_calls=_legal_calls(bid(opening), Seat.WEST, 1, seat),
        seat=seat,
        dealer=Seat.WEST,
        vulnerability=Vulnerability.NONE,
    )


class BiddingOverPreemptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def call(self, *args, **kwargs) -> str:
        choice = self.module.choose(act(*args, **kwargs))
        return str(choice.call) if choice else "NONE"

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        ids = [module.module_id for module in system.modules]
        self.assertLess(ids.index("bidding-over-preempts"), ids.index("simple-overcalls"))

    def test_calls(self) -> None:
        # Shapes are (spades, hearts, diamonds, clubs).
        cases = (
            ("2D", 11, (2, 5, 2, 4), False, "2H"),
            ("2D", 11, (5, 2, 2, 4), False, "2S"),
            ("2D", 10, (5, 2, 2, 4), False, "PASS"),
            ("2D", 17, (3, 3, 4, 3), True, "2NT"),
            ("2D", 17, (3, 3, 4, 3), False, "X"),
            ("2D", 19, (3, 3, 4, 3), True, "2NT"),
            ("2D", 20, (3, 2, 5, 3), False, "X"),
            ("2S", 12, (2, 5, 3, 3), False, "3H"),
            ("2S", 11, (2, 5, 3, 3), False, "PASS"),
            ("2S", 11, (2, 6, 3, 2), False, "3H"),
            ("2H", 13, (3, 2, 3, 5), False, "3C"),
            ("2H", 12, (3, 2, 3, 5), False, "PASS"),
            ("2H", 12, (4, 2, 2, 5), False, "X"),
            ("2H", 11, (4, 4, 1, 4), False, "PASS"),
            ("2H", 11, (4, 1, 4, 4), False, "X"),
            ("3S", 13, (3, 3, 1, 6), False, "4C"),
            ("3D", 13, (3, 3, 6, 1), False, "PASS"),
            ("3C", 17, (3, 3, 4, 3), True, "3NT"),
            ("4C", 17, (3, 3, 4, 3), False, "X"),
            ("4C", 17, (3, 4, 3, 3), False, "X"),
            ("4D", 17, (3, 3, 4, 3), False, "PASS"),
            ("4D", 12, (5, 4, 2, 2), False, "4S"),
            ("4D", 12, (5, 3, 3, 2), False, "PASS"),
            ("4D", 12, (6, 3, 2, 2), False, "4S"),
            ("5C", 12, (4, 3, 5, 1), False, "X"),
            ("5C", 12, (4, 4, 5, 0), False, "X"),
            ("5C", 16, (3, 3, 5, 2), False, "X"),
            ("5C", 15, (3, 3, 5, 2), False, "PASS"),
            ("5C", 12, (6, 3, 3, 1), False, "5S"),
            ("5D", 12, (2, 2, 2, 7), False, "6C"),
            ("5D", 17, (2, 2, 3, 6), False, "PASS"),
            ("5D", 18, (2, 2, 3, 6), False, "6C"),
        )
        for opening, hcp, shape, stopper, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape, stopper=stopper):
                self.assertEqual(self.call(opening, hcp, shape, stopper), expected)

    def test_balancing_seat_uses_same_rules(self) -> None:
        self.assertEqual(self.call("2H", 12, (5, 2, 3, 3), balancing=True), "2S")
        self.assertEqual(self.call("2H", 8, (5, 2, 3, 3), balancing=True), "PASS")

    def test_three_four_major_takeout_double_allows_5431_with_three_other_major(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for major, shapes in (
            ("H", ((3, 1, 5, 4), (3, 1, 4, 5))),
            ("S", ((1, 3, 5, 4), (1, 3, 4, 5))),
        ):
            for level in (3, 4):
                for shape in shapes:
                    for balancing in (False, True):
                        for hcp, expected in ((12, "PASS"), (13, "X"), (15, "X")):
                            with self.subTest(major=major, level=level, shape=shape, balancing=balancing, hcp=hcp):
                                initial = act(f"{level}{major}", hcp, shape, balancing=balancing)
                                decision = self.module.choose(initial)
                                self.assertIsNotNone(decision)
                                assert decision is not None
                                self.assertEqual(str(decision.call), expected)
                                self.assertEqual(str(system.choose_call(initial)), expected)

    def test_new_5431_double_keeps_other_shapes_and_two_level_rules_unchanged(self) -> None:
        for opening, hcp, shape, expected in (
            ("2H", 13, (3, 1, 5, 4), "3D"),
            ("2S", 13, (1, 3, 5, 4), "3D"),
            ("3H", 13, (1, 3, 5, 4), "PASS"),
            ("3S", 13, (3, 1, 5, 4), "PASS"),
            ("3H", 13, (2, 1, 5, 5), "PASS"),
            ("3S", 13, (1, 2, 5, 5), "PASS"),
            ("3H", 11, (4, 1, 4, 4), "X"),
            ("4S", 11, (1, 4, 4, 4), "X"),
        ):
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                self.assertEqual(self.call(opening, hcp, shape), expected)

    def test_nonjump_major_overcall_advertises_fit_to_advancer(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for opening, overcall, shape in (
            ("2H", "2S", (3, 3, 5, 2)),
            ("2D", "2H", (3, 3, 2, 5)),
            ("2D", "2S", (3, 3, 2, 5)),
            ("1C", "1S", (3, 3, 2, 5)),
            ("1D", "1H", (3, 3, 2, 5)),
        ):
            auction = (
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, bid(opening)),
                AuctionEntry(Seat.EAST, bid(overcall)),
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
            )
            major = bid(overcall).denomination
            seen = []

            def evaluate(candidates, suit, hcp_range):
                seen.append((tuple(candidates), suit, hcp_range))
                return bid(f"4{major.value}"), bid(f"4{major.value}")

            decision = DecisionContext(
                hand=HandProfile(8, shape), auction=auction, seat=Seat.WEST,
                dealer=Seat.SOUTH, vulnerability=Vulnerability.NONE,
                legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.WEST),
                pass_blast_invite_evaluator=evaluate,
            )
            with self.subTest(opening=opening, overcall=overcall):
                state = _context_with_public_signals(decision, system.modules, system.fallback)
                self.assertGreaterEqual(state.fit_states[major].partner_length.minimum, 5)
                self.assertIs(state.fit_states[major].private, PrivateFitState.FIT)
                self.assertLessEqual(state.partner_hcp_range[1], 18 if opening.startswith("2") else 17)
                self.assertEqual(system.choose_call(decision), bid(f"4{major.value}"))
                partscore = PassCall.PASS if overcall.startswith("2") else bid(f"2{major.value}")
                self.assertEqual(seen[0][:2], ((partscore, bid(f"4{major.value}")), major))

                generator = AuctionStateGenerator(system.modules, fallback=system.fallback)
                for index, entry in enumerate(auction):
                    previous_bid = next(
                        (item for item in reversed(auction[:index]) if isinstance(item.call, Bid)),
                        None,
                    )
                    generator.advance(entry, replace(
                        decision, auction=auction[:index], seat=entry.seat,
                        legal_calls=_legal_calls(
                            previous_bid.call if previous_bid else None,
                            previous_bid.seat if previous_bid else None,
                            1, entry.seat,
                        ),
                    ))
                live = generator.context_for(decision)
                self.assertEqual(live.fit_states[major], state.fit_states[major])
                self.assertEqual(live.partner_hcp_range, state.partner_hcp_range)

    def test_all_direct_nonjump_suit_overcalls_show_five_cards(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        suits = (
            Denomination.CLUBS, Denomination.DIAMONDS,
            Denomination.HEARTS, Denomination.SPADES,
        )
        for level in (1, 2):
            for opening_suit in suits:
                opening = Bid(level, opening_suit)
                for suit in suits:
                    if suit is opening_suit:
                        continue
                    overcall = next(
                        Bid(bid_level, suit) for bid_level in range(level, 4)
                        if Bid(bid_level, suit).order > opening.order
                    )
                    auction = (
                        AuctionEntry(Seat.NORTH, opening),
                        AuctionEntry(Seat.EAST, overcall),
                        AuctionEntry(Seat.SOUTH, PassCall.PASS),
                    )
                    decision = DecisionContext(
                        hand=HandProfile(8, (4, 3, 3, 3)), auction=auction,
                        seat=Seat.WEST, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                        legal_calls=_legal_calls(overcall, Seat.EAST, 1, Seat.WEST),
                    )
                    with self.subTest(opening=opening, overcall=overcall):
                        state = _context_with_public_signals(decision, system.modules, system.fallback)
                        self.assertGreaterEqual(state.fit_states[suit].partner_length.minimum, 5)

    def test_genuine_jump_overcall_remains_a_possible_preempt(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        auctions = (
            (
                (AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, bid("2S")),
                 AuctionEntry(Seat.SOUTH, PassCall.PASS)),
                Seat.WEST, Seat.EAST,
            ),
            (
                (AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, PassCall.PASS),
                 AuctionEntry(Seat.SOUTH, bid("1H")), AuctionEntry(Seat.WEST, bid("2S")),
                 AuctionEntry(Seat.NORTH, PassCall.PASS)),
                Seat.EAST, Seat.WEST,
            ),
        )
        for auction, seat, overcaller in auctions:
            with self.subTest(seat=seat):
                decision = DecisionContext(
                    hand=HandProfile(8, (3, 3, 5, 2)), auction=auction, seat=seat,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    legal_calls=_legal_calls(bid("2S"), overcaller, 1, seat),
                )
                state = _context_with_public_signals(decision, system.modules, system.fallback)
                self.assertEqual(state.fit_states[Denomination.SPADES].partner_length.minimum, 6)
                self.assertLessEqual(state.partner_hcp_range[1], 11)

    def test_other_openings_do_not_activate(self) -> None:
        self.assertEqual(self.call("1H", 12, (5, 2, 3, 3)), "NONE")
        self.assertEqual(self.call("2C", 12, (5, 2, 3, 3)), "NONE")


if __name__ == "__main__":
    unittest.main()
