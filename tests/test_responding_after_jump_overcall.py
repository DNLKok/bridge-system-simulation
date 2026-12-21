import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.model import HandProfile
from bridge_sim.systems import _has_stopper, load_module, load_system
from tests.test_responding_after_overcall import bid, response_context


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1M-jump-overcall.toml"

# (opening, overcall, hcp, shape as S/H/D/C, honors, expected call)
CASES = (
    ("1H", "2S", 8, (1, 4, 4, 4), None, "3S"),
    ("1H", "2S", 4, (2, 4, 4, 3), None, "4H"),
    ("1H", "2S", 10, (3, 3, 4, 3), None, "2NT"),
    ("1H", "2S", 7, (3, 3, 4, 3), None, "3H"),
    ("1H", "2S", 11, (2, 2, 4, 5), None, "3C"),
    ("1H", "2S", 12, (4, 2, 4, 3), ("K", "", "", ""), "3NT"),
    ("1H", "2S", 10, (2, 2, 5, 4), None, "X"),
    ("1H", "2S", 11, (2, 2, 5, 4), None, "3D"),
    ("1H", "3C", 12, (3, 3, 4, 3), None, "4H"),
    ("1H", "3C", 15, (3, 3, 3, 4), None, "4C"),
    ("1H", "3C", 8, (3, 3, 3, 4), None, "3H"),
    ("1H", "3C", 9, (3, 3, 3, 4), None, "3H"),
    ("1H", "3C", 10, (3, 3, 3, 4), None, "4H"),
    ("1S", "3H", 9, (3, 3, 3, 4), None, "3S"),
    ("1S", "3H", 10, (3, 3, 3, 4), None, "4S"),
    ("1H", "3C", 3, (2, 4, 4, 3), None, "4H"),
    ("1H", "3C", 11, (5, 2, 3, 3), None, "3S"),
    ("1H", "3D", 12, (5, 2, 3, 3), ("K", "", "K", ""), "3S"),
    ("1H", "3D", 12, (4, 2, 3, 4), ("", "", "K", ""), "3NT"),
    ("1H", "3S", 9, (2, 3, 4, 4), None, "4H"),
    ("1H", "3S", 7, (2, 4, 4, 3), None, "4H"),
    ("1H", "3S", 7, (2, 3, 4, 4), None, "PASS"),
    ("1H", "3S", 15, (2, 3, 4, 4), None, "4H"),
    ("1H", "3S", 11, (2, 2, 3, 6), None, "4C"),
    ("1H", "3S", 11, (2, 2, 3, 6), ("Q", "", "", ""), "3NT"),
    ("1H", "3S", 11, (3, 2, 2, 6), None, "4C"),
    ("1H", "3S", 11, (3, 2, 4, 4), None, "X"),
    ("1H", "3D", 11, (2, 2, 3, 6), None, "4C"),
    ("1H", "4C", 11, (2, 2, 6, 3), None, "4D"),
    ("1S", "3H", 11, (2, 3, 2, 6), None, "4C"),
    ("1S", "4C", 11, (2, 2, 6, 3), None, "4D"),
    ("1H", "4C", 11, (5, 2, 3, 3), None, "4S"),
    ("1S", "3H", 8, (3, 3, 3, 4), None, "3S"),
    ("1S", "3H", 12, (3, 3, 3, 4), None, "4S"),
    ("1S", "3H", 15, (3, 3, 3, 4), None, "4H"),
    ("1S", "3C", 11, (2, 5, 3, 3), None, "3H"),
    ("1S", "3C", 12, (2, 4, 3, 4), ("", "", "", "K"), "3NT"),
    ("1S", "3D", 10, (2, 3, 2, 6), None, "X"),
    ("1S", "3D", 9, (2, 3, 2, 6), None, "PASS"),
    ("1S", "3D", 9, (2, 4, 1, 6), None, "X"),
    ("1S", "3D", 10, (2, 3, 3, 5), None, "PASS"),
    ("1S", "3D", 11, (2, 3, 3, 5), None, "X"),
    ("1H", "2S", 9, (1, 2, 5, 5), None, "X"),
    ("1H", "2S", 9, (2, 2, 5, 4), None, "PASS"),
    ("1S", "3D", 11, (2, 4, 2, 5), None, "X"),
    ("1S", "4H", 9, (3, 3, 3, 4), None, "4S"),
    ("1S", "4H", 7, (4, 3, 3, 3), None, "4S"),
    ("1S", "4C", 11, (2, 5, 3, 3), None, "4H"),
    ("1S", "4D", 11, (2, 4, 2, 5), None, "X"),
)


class RespondingAfterJumpOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_dutch_system_includes_module(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        self.assertIn(
            "responding-after-1M-jump-overcall",
            [module.module_id for module in system.modules],
        )

    def test_responder_actions(self) -> None:
        for opening, overcall, hcp, shape, honors, expected in CASES:
            with self.subTest(opening=opening, overcall=overcall, hcp=hcp, shape=shape):
                context = response_context(opening, overcall, hcp, shape, honors)
                context = replace(
                    context,
                    hand=replace(
                        context.hand, suit_intermediates=("", "", "", "")
                    ),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                if expected == "X":
                    self.assertEqual(str(decision.call), "X")
                elif expected == "PASS":
                    self.assertEqual(str(decision.call), "PASS")
                else:
                    self.assertEqual(decision.call, bid(expected))

    def test_simple_overcalls_do_not_activate(self) -> None:
        self.assertIsNone(
            self.module.choose(response_context("1H", "1S", 12, (3, 3, 4, 3)))
        )

    def test_half_stopper_accepts_k_qx_jxx_txxx(self) -> None:
        self.assertTrue(_has_stopper("K", 1, half=True))
        self.assertTrue(_has_stopper("Q", 2, half=True))
        self.assertFalse(_has_stopper("Q", 1, half=True))
        self.assertTrue(_has_stopper("J", 3, half=True))
        self.assertFalse(_has_stopper("J", 2, half=True))
        self.assertTrue(_has_stopper("", 4, half=True, intermediates="T"))
        self.assertFalse(_has_stopper("", 3, half=True, intermediates="T"))
        self.assertFalse(_has_stopper("K", 1))


if __name__ == "__main__":
    unittest.main()
