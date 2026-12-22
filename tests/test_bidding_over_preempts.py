import unittest
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, HandProfile, PassCall, Seat
from bridge_sim.systems import DecisionContext, load_module, load_system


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
        legal_calls=_legal_calls(bid(opening), Seat.WEST, len(auction), seat),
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

    def test_other_openings_do_not_activate(self) -> None:
        self.assertEqual(self.call("1H", 12, (5, 2, 3, 3)), "NONE")
        self.assertEqual(self.call("2C", 12, (5, 2, 3, 3)), "NONE")


if __name__ == "__main__":
    unittest.main()
