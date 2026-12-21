import unittest
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Denomination,
    HandProfile,
    Seat,
)
from bridge_sim.systems import DecisionContext, load_module, load_system


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1m-NT-overcall.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(
    opening: str, hcp: int, shape: tuple[int, int, int, int], overcall: str = "1NT"
) -> DecisionContext:
    return DecisionContext(
        hand=HandProfile(hcp, shape),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, bid(overcall)),
        ),
        legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterMinor1NTOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(
            module_ids.index("responding-after-1m-NT-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_minor_opening_and_direct_one_notrump_overcall_activate(self) -> None:
        for opening, overcall in (("1H", "1NT"), ("1C", "1S"), ("1D", "2C")):
            with self.subTest(opening=opening, overcall=overcall):
                context = response_context(opening, 10, (3, 3, 4, 3), overcall)
                self.assertIsNone(self.module.choose(context))

    def test_calls_and_priorities(self) -> None:
        cases = (
            ("1D", 9, (3, 3, 5, 2), "X"),
            ("1C", 9, (6, 2, 3, 2), "X"),
            ("1D", 8, (6, 2, 3, 2), "2S"),
            ("1C", 8, (2, 6, 3, 2), "2H"),
            ("1D", 7, (3, 2, 2, 6), "2C"),
            ("1C", 7, (2, 2, 6, 3), "2D"),
            ("1D", 6, (3, 3, 3, 4), "2D"),
            ("1D", 5, (3, 3, 3, 4), "PASS"),
            ("1D", 5, (3, 3, 4, 3), "3D"),
            ("1D", 7, (3, 3, 2, 5), "PASS"),
            ("1C", 6, (3, 3, 2, 5), "2C"),
            ("1C", 6, (3, 3, 3, 4), "PASS"),
            ("1C", 5, (3, 2, 2, 6), "3C"),
            ("1C", 5, (3, 3, 2, 5), "PASS"),
            ("1D", 5, (2, 6, 3, 2), "2H"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(
                    str(decision.call),
                    expected,
                )
