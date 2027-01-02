import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls
from bridge_sim import (
    AuctionEntry,
    Bid,
    BiddingRule,
    Call,
    DecisionContext,
    Denomination,
    DoubleCall,
    HandProfile,
    OutOfBookDecision,
    PassCall,
    RuleCondition,
    Seat,
    Vulnerability,
    load_system,
)
from bridge_sim.systems import (
    AuctionStateGenerator,
    AuctionStrength,
    _context_with_public_signals,
    _infer_public_suit_lengths,
    _parse_condition,
    _parse_public_signals,
    _parse_strength_ranges,
    load_module,
)


ROOT = Path(__file__).resolve().parents[1]
ONE_NT_MODULE = ROOT / "systems" / "modules" / "open-1nt-balanced-15-17.toml"
PASSOUT_SYSTEM = ROOT / "systems" / "passout-cheapest-call.toml"
PREEMPT_SYSTEM = ROOT / "systems" / "traditional-preempts.toml"
SIX_CARD_PREEMPT_SYSTEM = ROOT / "systems" / "six-card-preempts.toml"
SIMPLE_OVERCALL_SYSTEM = ROOT / "systems" / "simple-overcalls.toml"
STANDARD_OPENINGS_SYSTEM = ROOT / "systems" / "standard-openings.toml"


def _standard_opening_legal_calls() -> frozenset[Call]:
    return frozenset(
        {
            PassCall.PASS,
            *(Bid(1, suit) for suit in Denomination),
            Bid(2, Denomination.CLUBS),
            Bid(2, Denomination.NOTRUMP),
        }
    )


def context(
    hand: HandProfile,
    auction: tuple[AuctionEntry, ...],
    legal_calls: frozenset[Call],
    seat: Seat,
) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=auction,
        legal_calls=legal_calls,
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def _write_test_system(directory: Path) -> Path:
    module_templates = (
        (
            "strong.toml",
            "strong-openings",
            "strong-opening",
            "1C",
            20,
            37,
        ),
        (
            "medium.toml",
            "medium-openings",
            "medium-opening",
            "1D",
            10,
            19,
        ),
    )
    for filename, module_id, rule_id, call, minimum, maximum in module_templates:
        module = f"""\
schema_version = 1
kind = "module"
id = "{module_id}"
version = "1.0.0"
name = "{module_id}"

[[rules]]
id = "{rule_id}"
call = "{call}"

[rules.when]
min_hcp = {minimum}
max_hcp = {maximum}
"""
        (directory / filename).write_text(module, encoding="utf-8")

    manifest = """\
schema_version = 1
kind = "system"
id = "test-system"
version = "1.0.0"
name = "Module composition test"
on_no_match = "PASS"

[[modules]]
id = "strong-openings"
version = "1.0.0"
path = "strong.toml"

[[modules]]
id = "medium-openings"
version = "1.0.0"
path = "medium.toml"
"""
    system_path = directory / "system.toml"
    system_path.write_text(manifest, encoding="utf-8")
    return system_path


def _preempt_legal_calls() -> frozenset[Call]:
    calls: set[Call] = {PassCall.PASS}
    for level, denominations in (
        (2, (Denomination.DIAMONDS, Denomination.HEARTS, Denomination.SPADES)),
        (
            3,
            (
                Denomination.CLUBS,
                Denomination.DIAMONDS,
                Denomination.HEARTS,
                Denomination.SPADES,
            ),
        ),
        (
            4,
            (
                Denomination.CLUBS,
                Denomination.DIAMONDS,
                Denomination.HEARTS,
                Denomination.SPADES,
            ),
        ),
        (5, (Denomination.CLUBS, Denomination.DIAMONDS)),
    ):
        calls.update(Bid(level, denomination) for denomination in denominations)
    return frozenset(calls)


def _profile_from_suits(
    suits: tuple[str, str, str, str],
) -> HandProfile:
    points = {"A": 4, "K": 3, "Q": 2, "J": 1}
    suit_hcp = tuple(
        sum(points.get(rank, 0) for rank in cards)
        for cards in suits
    )
    shape = tuple(len(cards) for cards in suits)
    honors = (
        "".join(rank for rank in "AKQJ" if rank in suits[0]),
        "".join(rank for rank in "AKQJ" if rank in suits[1]),
        "".join(rank for rank in "AKQJ" if rank in suits[2]),
        "".join(rank for rank in "AKQJ" if rank in suits[3]),
    )
    intermediates = (
        "".join(rank for rank in "T9" if rank in suits[0]),
        "".join(rank for rank in "T9" if rank in suits[1]),
        "".join(rank for rank in "T9" if rank in suits[2]),
        "".join(rank for rank in "T9" if rank in suits[3]),
    )
    return HandProfile(
        sum(suit_hcp),
        shape,
        suit_hcp,
        honors,
        intermediates,
    )


def _long_suit_profile(suit_name: str, length: int) -> HandProfile:
    suit_order = ("spades", "hearts", "diamonds", "clubs")
    target_index = suit_order.index(suit_name)
    other_indices = [index for index in range(4) if index != target_index]
    remainder = 13 - length
    shape = [0] * 4
    shape[target_index] = length
    for offset, index in enumerate(other_indices):
        shape[index] = remainder // 3 + (offset < remainder % 3)

    rank_order = "AKJ98765432QT"
    low_cards = "T98765432"
    suits = ["" for _ in range(4)]
    suits[target_index] = rank_order[:length]
    for index in other_indices:
        suits[index] = low_cards[:shape[index]]
    return _profile_from_suits(tuple(suits))


def _simple_overcall_context(
    hand: HandProfile,
    opening: Bid,
    *,
    balancing: bool = False,
) -> DecisionContext:
    auction = (AuctionEntry(Seat.NORTH, opening),)
    seat = Seat.EAST
    if balancing:
        auction += (
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, PassCall.PASS),
        )
        seat = Seat.WEST
    legal_calls = {
        PassCall.PASS,
        DoubleCall.DOUBLE,
        *(
            Bid(level, denomination)
            for level in range(1, 8)
            for denomination in Denomination
            if Bid(level, denomination).order > opening.order
        ),
    }
    return context(hand, auction, frozenset(legal_calls), seat)


class BiddingModuleTests(unittest.TestCase):
    def test_replacing_a_simulation_rule_uses_the_new_candidate_mapping(self) -> None:
        hearts = Bid(2, Denomination.HEARTS)
        spades = Bid(2, Denomination.SPADES)
        rule = BiddingRule(
            "compare-major", RuleCondition(), (hearts,), evaluate_calls=True,
            simulated_call_map=((hearts, spades),),
        )
        turn = replace(
            context(HandProfile(10, (4, 3, 3, 3)), (), frozenset({hearts, spades}), Seat.NORTH),
            simulation_evaluator=lambda candidates: candidates[0],
        )
        decision = rule.decide(turn, "example")
        assert decision is not None
        self.assertEqual(decision.call, spades)
        revised_decision = replace(rule, simulated_call_map=()).decide(turn, "example")
        assert revised_decision is not None
        self.assertEqual(revised_decision.call, hearts)

    def test_responding_after_double_minor_scaffolds_are_inactive(self) -> None:
        module = load_module(ROOT / "systems/modules/responding-after-double.toml")
        for suit in (Denomination.CLUBS, Denomination.DIAMONDS):
            auction = (
                AuctionEntry(Seat.NORTH, Bid(1, suit)),
                AuctionEntry(Seat.EAST, DoubleCall.DOUBLE),
            )
            decision = context(
                HandProfile(8, (4, 3, 3, 3)), auction,
                frozenset({PassCall.PASS}), Seat.SOUTH,
            )
            with self.subTest(opening=suit):
                self.assertIsNone(module.choose(decision))

    def test_explicit_empty_module_and_reverse_auction_rules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.toml"
            path.write_text(
                'schema_version = 1\nkind = "module"\nid = "empty"\n'
                'version = "1.0.0"\nname = "Empty"\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "at least one rule or public signal"):
                load_module(path)
            path.write_text(path.read_text(encoding="utf-8") + "rules = []\n", encoding="utf-8")
            self.assertEqual(load_module(path).rules, ())

        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        reverse = next(item for item in system.modules if item.module_id == "reverses")

        def auction(*bids: str) -> tuple[AuctionEntry, ...]:
            seat = Seat.NORTH
            entries = []
            for text in bids:
                entries.append(AuctionEntry(seat, Bid(int(text[0]), Denomination(text[1:]))))
                seat = seat.next
                entries.append(AuctionEntry(seat, PassCall.PASS))
                seat = seat.next
            return tuple(entries)

        for calls, matches in (
            (auction("1D", "1S", "2H"), True),
            (auction("1C", "1D", "2D"), True),
            (auction("1C", "1D", "1H", "1S", "2H"), True),
            (auction("1C", "1D", "1H", "1S", "2S"), True),
            (auction("1D", "1S", "2C"), False),
            (auction("1C", "1D", "1H", "1S", "2D"), False),
        ):
            decision = context(HandProfile(7, (4, 3, 3, 3)), calls, frozenset({PassCall.PASS}), Seat.SOUTH)
            with self.subTest(calls=calls):
                self.assertEqual(
                    any(rule.condition.matches_public_context(decision) for rule in reverse.rules),
                    matches,
                )

    def test_disabled_strength_ranges_and_public_signals(self) -> None:
        ranges = _parse_strength_ranges({
            "weak": {"disabled": True},
            "game": {"min_hcp": 3, "max_hcp": 8},
        })
        decision_context = context(
            HandProfile(5, (4, 3, 3, 3)), (),
            frozenset({Bid(1, Denomination.CLUBS)}), Seat.NORTH,
        )
        disabled = _parse_condition({"strengths": ["weak"]}, 0, ranges)
        mixed = _parse_condition({"strengths": ["weak", "game"]}, 0, ranges)
        self.assertFalse(disabled.matches_public_context(decision_context))
        self.assertFalse(disabled.matches(decision_context))
        self.assertTrue(mixed.matches(decision_context))
        self.assertFalse(mixed.matches(context(
            HandProfile(2, (4, 3, 3, 3)), (),
            frozenset({Bid(1, Denomination.CLUBS)}), Seat.NORTH,
        )))
        for invalid in (
            {"disabled": False}, {"disabled": True, "min_hcp": 0},
            {"disabled": "true"}, {},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _parse_strength_ranges({"weak": invalid})
        for signal in (
            {"strength": "weak"},
            {"strength": "unknown"},
            {"strength": "game", "min_hcp": 3},
            {"strength": ["game"]},
        ):
            with self.subTest(signal=signal), self.assertRaises(ValueError):
                _parse_public_signals(
                    [{"after_opening_calls": [], "call": "1C", **signal}],
                    ranges,
                )
        signals = _parse_public_signals(
            [{"after_opening_calls": [], "call": "1C", "strength": "game"}],
            ranges,
        )
        self.assertEqual((signals[0].min_hcp, signals[0].max_hcp), (3, 8))

    def test_disabled_rules_are_excluded_from_dealer_and_inference(self) -> None:
        module_text = """\
schema_version = 1
kind = "module"
id = "test-strengths"
version = "1.0.0"
name = "Test strengths"
partner_opening_calls = ["1NT"]
uncontested_partner_opening = true
strength_ranges = { weak = { disabled = true }, game = { min_hcp = 3 } }
[[rules]]
id = "disabled"
call = "2C"
when = { after_opening_calls = ["PASS"], strengths = ["weak"], suit_lengths = { clubs = { min = 4 } } }
[[rules]]
id = "enabled"
call = "2C"
when = { after_opening_calls = ["PASS"], strengths = ["game"], suit_lengths = { clubs = { min = 6 } } }
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strengths.toml"
            path.write_text(module_text, encoding="utf-8")
            module = load_module(path)
        decision_context = context(
            HandProfile(5, (2, 2, 3, 6)),
            (AuctionEntry(Seat.NORTH, Bid(1, Denomination.NOTRUMP)),
             AuctionEntry(Seat.EAST, PassCall.PASS)),
            frozenset({Bid(2, Denomination.CLUBS)}), Seat.SOUTH,
        )
        call = Bid(2, Denomination.CLUBS)
        decision = module.choose(decision_context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.rule_id, "enabled")
        dealer = module.dealer_call_condition(decision_context, call)
        self.assertTrue(dealer.selects_call)
        self.assertIn("clubs(south) >= 6", " ".join(dealer.expressions))
        self.assertNotIn("clubs(south) >= 4", " ".join(dealer.expressions))
        inferred = _infer_public_suit_lengths(decision_context, (module,), call)
        self.assertEqual(inferred[Denomination.CLUBS].minimum, 6)

    def test_imported_rules_follow_explicit_order(self) -> None:
        child = """\
schema_version = 1
kind = "module"
id = "child"
version = "1.0.0"
name = "Child"
[[rules]]
id = "child-rule"
call = "1D"
when = { min_hcp = 10 }
"""
        parent = """\
schema_version = 1
kind = "module"
id = "parent"
version = "1.0.0"
name = "Parent"
rule_order = ["child-rule", "parent-rule"]
[[imports]]
id = "child"
version = "1.0.0"
path = "child.toml"
[[rules]]
id = "parent-rule"
call = "1C"
when = { min_hcp = 5 }
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "child.toml").write_text(child, encoding="utf-8")
            parent_path = path / "parent.toml"
            parent_path.write_text(parent, encoding="utf-8")
            module = load_module(parent_path)
            decision_context = context(
                HandProfile(12, (4, 3, 3, 3)), (),
                frozenset({Bid(1, Denomination.CLUBS), Bid(1, Denomination.DIAMONDS)}),
                Seat.NORTH,
            )
            decision = module.choose(decision_context)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(decision.call, Bid(1, Denomination.DIAMONDS))
            self.assertTrue(module.dealer_call_condition(
                decision_context, Bid(1, Denomination.DIAMONDS),
            ).selects_call)

            for order in (
                '["child-rule"]',
                '["child-rule", "child-rule"]',
                '["child-rule", "unknown"]',
            ):
                with self.subTest(order=order):
                    parent_path.write_text(
                        parent.replace('["child-rule", "parent-rule"]', order),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "rule_order"):
                        load_module(parent_path)

    def test_invalid_module_imports_are_rejected(self) -> None:
        child = """\
schema_version = 1
kind = "module"
id = "child"
version = "1.0.0"
name = "Child"
[[rules]]
id = "child-rule"
call = "1D"
when = { min_hcp = 10 }
"""
        parent = """\
schema_version = 1
kind = "module"
id = "parent"
version = "1.0.0"
name = "Parent"
[[imports]]
id = "child"
version = "1.0.0"
path = "child.toml"
[[rules]]
id = "parent-rule"
call = "1C"
when = { min_hcp = 5 }
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            child_path = path / "child.toml"
            parent_path = path / "parent.toml"
            parent_path.write_text(parent, encoding="utf-8")
            for child_text, error in (
                (child.replace('version = "1.0.0"', 'version = "2.0.0"'), "pins"),
                (child.replace('id = "child"', 'id = "other"'), "expected module"),
                (child.replace('name = "Child"', 'name = "Child"\npartner_opening_calls = ["2NT"]'), "incompatible activation"),
                (child.replace('id = "child-rule"', 'id = "parent-rule"'), "duplicate rule"),
                (child + '\n[[imports]]\nid = "parent"\nversion = "1.0.0"\npath = "parent.toml"\n', "Cyclic module import"),
            ):
                with self.subTest(error=error):
                    child_path.write_text(child_text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        load_module(parent_path)
            child_path.write_text(child, encoding="utf-8")
            for override, error in (
                ("{ disabled = true }", "cannot disable"),
                ("{ min_hcp = 12, max_hcp = 14 }", None),
            ):
                parent_path.write_text(
                    parent.replace(
                        'path = "child.toml"',
                        f'path = "child.toml"\nrule_hcp_ranges = {{ child-rule = {override} }}',
                    ),
                    encoding="utf-8",
                )
                if error is not None:
                    with self.assertRaisesRegex(ValueError, error):
                        load_module(parent_path)
                else:
                    module = load_module(parent_path)
                    child_rule = next(rule for rule in module.rules if rule.rule_id == "child-rule")
                    self.assertEqual((child_rule.condition.min_hcp, child_rule.condition.max_hcp), (12, 14))

    def test_opponent_opening_remap_rejects_misaligned_auction(self) -> None:
        child = """\
schema_version = 1
kind = "module"
id = "child"
version = "1.0.0"
name = "Child"
[[rules]]
id = "advance"
call = "4C"
when = { opening_call = "3H", after_opening_calls = ["DOUBLE", "PASS"] }
"""
        parent = """\
schema_version = 1
kind = "module"
id = "parent"
version = "1.0.0"
name = "Parent"
partner_opening_calls = ["1C"]
[[imports]]
id = "child"
version = "1.0.0"
path = "child.toml"
auction_remap = { opening_call = "3H", target_opening_call = "1C", from = ["DOUBLE", "PASS"], to = TARGET, partner_opening_calls = ["1C"] }
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "child.toml").write_text(child, encoding="utf-8")
            parent_path = path / "parent.toml"
            for target in ('["PASS", "1D", "3S", "DOUBLE", "PASS"]',
                           '["PASS", "1D", "3H", "DOUBLE"]'):
                with self.subTest(target=target):
                    parent_path.write_text(parent.replace("TARGET", target), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "matching seats"):
                        load_module(parent_path)

    def test_alternative_after_opening_calls(self) -> None:
        condition = _parse_condition(
            {"after_opening_calls_any": [["PASS", "2C"], ["PASS", "2D"]]},
            0,
            {},
        )
        for response, expected in (("2C", True), ("2D", True), ("2H", False)):
            auction = (
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.SPADES)),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, Bid(2, Denomination(response[1:]))),
            )
            with self.subTest(response=response):
                self.assertEqual(
                    condition.matches_public_context(
                        context(HandProfile(12, (4, 3, 3, 3)), auction,
                                frozenset({PassCall.PASS}), Seat.WEST)
                    ),
                    expected,
                )
        wildcard_condition = _parse_condition(
            {
                "opening_call": "1S",
                "after_opening_calls_any": [["PASS", "2C", "ANY_BID"]],
            },
            0,
            {},
        )
        for final_call, expected in (
            (Bid(2, Denomination.DIAMONDS), True),
            (PassCall.PASS, False),
            (DoubleCall.DOUBLE, False),
        ):
            auction = (
                AuctionEntry(Seat.NORTH, Bid(1, Denomination.SPADES)),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, Bid(2, Denomination.CLUBS)),
                AuctionEntry(Seat.WEST, final_call),
            )
            with self.subTest(final_call=final_call):
                self.assertEqual(
                    wildcard_condition.matches_public_context(
                        context(
                            HandProfile(12, (4, 3, 3, 3)),
                            auction,
                            frozenset({PassCall.PASS}),
                            Seat.NORTH,
                        )
                    ),
                    expected,
                )
        for value in ([], ["PASS"], [1], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _parse_condition({"after_opening_calls_any": value}, 0, {})
        with self.assertRaises(ValueError):
            _parse_condition(
                {"after_opening_calls": [], "after_opening_calls_any": [[]]},
                0,
                {},
            )

    def test_standard_openings_apply_rule_of_20_and_call_priorities(self) -> None:
        system = load_system(STANDARD_OPENINGS_SYSTEM)
        legal_calls = _standard_opening_legal_calls()
        cases = (
            (HandProfile(12, (4, 3, 3, 3)), Bid(1, Denomination.CLUBS)),
            (HandProfile(12, (3, 4, 3, 3)), Bid(1, Denomination.CLUBS)),
            (HandProfile(12, (3, 3, 4, 3)), Bid(1, Denomination.CLUBS)),
            (HandProfile(12, (3, 3, 3, 4)), Bid(1, Denomination.CLUBS)),
            (HandProfile(11, (4, 3, 3, 3)), PassCall.PASS),
            (HandProfile(11, (5, 4, 2, 2)), Bid(1, Denomination.SPADES)),
            (HandProfile(10, (5, 4, 2, 2)), PassCall.PASS),
            (HandProfile(12, (4, 4, 3, 2)), Bid(1, Denomination.CLUBS)),
            (HandProfile(12, (5, 3, 3, 2)), Bid(1, Denomination.SPADES)),
            (HandProfile(14, (3, 5, 2, 3)), Bid(1, Denomination.HEARTS)),
            (HandProfile(12, (3, 3, 5, 2)), Bid(1, Denomination.DIAMONDS)),
            (HandProfile(14, (3, 3, 2, 5)), Bid(1, Denomination.CLUBS)),
            (HandProfile(15, (4, 3, 3, 3)), Bid(1, Denomination.NOTRUMP)),
            (HandProfile(17, (5, 3, 3, 2)), Bid(1, Denomination.NOTRUMP)),
            (HandProfile(16, (3, 3, 5, 2)), Bid(1, Denomination.NOTRUMP)),
            (HandProfile(18, (4, 4, 3, 2)), Bid(1, Denomination.CLUBS)),
            (HandProfile(18, (5, 3, 3, 2)), Bid(1, Denomination.SPADES)),
            (HandProfile(19, (3, 5, 2, 3)), Bid(1, Denomination.HEARTS)),
            (HandProfile(18, (3, 3, 5, 2)), Bid(1, Denomination.DIAMONDS)),
            (HandProfile(19, (3, 3, 2, 5)), Bid(1, Denomination.CLUBS)),
            (HandProfile(20, (4, 4, 3, 2)), Bid(2, Denomination.NOTRUMP)),
            (HandProfile(22, (4, 3, 3, 3)), Bid(2, Denomination.CLUBS)),
            (HandProfile(9, (5, 6, 1, 1)), Bid(1, Denomination.HEARTS)),
            (HandProfile(10, (5, 5, 2, 1)), Bid(1, Denomination.SPADES)),
            (HandProfile(12, (1, 4, 4, 4)), Bid(1, Denomination.DIAMONDS)),
            (HandProfile(12, (4, 4, 4, 1)), Bid(1, Denomination.DIAMONDS)),
            (HandProfile(12, (4, 1, 4, 4)), Bid(1, Denomination.CLUBS)),
            (HandProfile(12, (4, 4, 1, 4)), Bid(1, Denomination.CLUBS)),
            (HandProfile(11, (1, 4, 4, 4)), PassCall.PASS),
            (HandProfile(22, (1, 4, 4, 4)), Bid(2, Denomination.CLUBS)),
            (HandProfile(18, (2, 1, 3, 7)), Bid(1, Denomination.CLUBS)),
        )
        for hand, expected in cases:
            with self.subTest(hand=hand):
                self.assertEqual(
                    system.choose_call(
                        context(hand, (), legal_calls, Seat.NORTH)
                    ),
                    expected,
                )

    def test_standard_openings_do_not_reopen_after_a_contract_bid(self) -> None:
        system = load_system(STANDARD_OPENINGS_SYSTEM)
        auction = (AuctionEntry(Seat.NORTH, Bid(1, Denomination.DIAMONDS)),)
        self.assertIs(
            system.choose_call(
                context(
                    HandProfile(22, (4, 3, 3, 3)),
                    auction,
                    _standard_opening_legal_calls(),
                    Seat.EAST,
                )
            ),
            PassCall.PASS,
        )

    def test_balanced_five_card_suits_follow_notrump_strength_ranges(self) -> None:
        system = load_system(STANDARD_OPENINGS_SYSTEM)
        shapes = (
            ((5, 3, 3, 2), Denomination.SPADES),
            ((3, 5, 2, 3), Denomination.HEARTS),
            ((2, 3, 5, 3), Denomination.DIAMONDS),
            ((3, 2, 3, 5), Denomination.CLUBS),
        )
        for shape, suit in shapes:
            for hcp in (12, 13, 14, 15, 16, 17, 18, 19, 20, 21):
                expected = (
                    Bid(1, Denomination.NOTRUMP) if 15 <= hcp <= 17
                    else Bid(2, Denomination.NOTRUMP) if hcp >= 20
                    else Bid(1, suit)
                )
                with self.subTest(shape=shape, hcp=hcp):
                    self.assertEqual(
                        system.choose_call(context(
                            HandProfile(hcp, shape), (),
                            _standard_opening_legal_calls(), Seat.NORTH,
                        )),
                        expected,
                    )

    def test_composed_system_uses_ordered_modules_then_explicit_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            system_path = _write_test_system(Path(directory))
            system = load_system(system_path)

            self.assertEqual(
                tuple(module.module_id for module in system.modules),
                ("strong-openings", "medium-openings"),
            )
            legal_calls = frozenset(
                {
                    PassCall.PASS,
                    Bid(1, Denomination.CLUBS),
                    Bid(1, Denomination.DIAMONDS),
                }
            )
            self.assertEqual(
                system.choose_call(
                    context(
                        HandProfile(22, (4, 3, 3, 3)),
                        (),
                        legal_calls,
                        Seat.NORTH,
                    )
                ),
                Bid(1, Denomination.CLUBS),
            )
            self.assertEqual(
                system.choose_call(
                    context(
                        HandProfile(14, (4, 3, 3, 3)),
                        (),
                        legal_calls,
                        Seat.NORTH,
                    )
                ),
                Bid(1, Denomination.DIAMONDS),
            )
            self.assertEqual(
                system.choose_call(
                    context(
                        HandProfile(5, (4, 3, 3, 3)),
                        (),
                        legal_calls,
                        Seat.NORTH,
                    )
                ),
                PassCall.PASS,
            )

    def test_passout_module_fires_after_three_passes(self) -> None:
        system = load_system(PASSOUT_SYSTEM)
        auction = tuple(
            AuctionEntry(seat, PassCall.PASS)
            for seat in (Seat.NORTH, Seat.EAST, Seat.SOUTH)
        )

        call = system.choose_call(
            context(
                HandProfile(10, (4, 3, 3, 3)),
                auction,
                frozenset(
                    {
                        PassCall.PASS,
                        Bid(1, Denomination.CLUBS),
                        Bid(1, Denomination.DIAMONDS),
                    }
                ),
                Seat.WEST,
            )
        )

        self.assertEqual(call, Bid(1, Denomination.CLUBS))

    def test_try_calls_follow_the_module_file_order(self) -> None:
        module = """\
schema_version = 1
kind = "module"
id = "test-preference"
version = "1.0.0"
name = "Preference order test"

[[rules]]
id = "prefer-diamonds"
try_calls = ["1D", "1C", "PASS"]

[rules.when]
passout_seat = true
"""
        manifest = """\
schema_version = 1
kind = "system"
id = "test-preference-system"
version = "1.0.0"
name = "Preference order test"
on_no_match = "PASS"

[[modules]]
id = "test-preference"
version = "1.0.0"
path = "module.toml"
"""
        auction = tuple(
            AuctionEntry(seat, PassCall.PASS)
            for seat in (Seat.NORTH, Seat.EAST, Seat.SOUTH)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "module.toml").write_text(module, encoding="utf-8")
            system_path = path / "system.toml"
            system_path.write_text(manifest, encoding="utf-8")
            system = load_system(system_path)

            call = system.choose_call(
                context(
                    HandProfile(10, (4, 3, 3, 3)),
                    auction,
                    frozenset(
                        {
                            PassCall.PASS,
                            Bid(1, Denomination.CLUBS),
                            Bid(1, Denomination.DIAMONDS),
                        }
                    ),
                    Seat.WEST,
                )
            )

        self.assertEqual(call, Bid(1, Denomination.DIAMONDS))

    def test_system_rejects_a_pinned_module_version_mismatch(self) -> None:
        module_text = ONE_NT_MODULE.read_text(encoding="utf-8")
        manifest = """\
schema_version = 1
kind = "system"
id = "test-system"
version = "1.0.0"
name = "Version pin test"
on_no_match = "PASS"

[[modules]]
id = "opening-1nt-balanced-15-17"
version = "9.0.0"
path = "module.toml"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "module.toml").write_text(module_text, encoding="utf-8")
            system_path = path / "system.toml"
            system_path.write_text(manifest, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "pins .* at 9.0.0"):
                load_system(system_path)

    def test_modular_manifest_can_explicitly_return_out_of_book(self) -> None:
        manifest = """\
schema_version = 1
kind = "system"
id = "out-of-book-test"
version = "1.0.0"
name = "Out-of-book test"
on_no_match = "OUT_OF_BOOK"
modules = []
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.toml"
            path.write_text(manifest, encoding="utf-8")
            system = load_system(path)

        self.assertIs(
            system.choose_call(
                context(
                    HandProfile(10, (4, 3, 3, 3)),
                    (),
                    frozenset({PassCall.PASS}),
                    Seat.NORTH,
                )
            ),
            OutOfBookDecision.OUT_OF_BOOK,
        )

    def test_traditional_preempts_apply_hcp_suit_hcp_and_length_boundaries(self) -> None:
        system = load_system(PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()

        for points, suit_hcp, expected in (
            (4, (4, 0, 0, 0), Bid(2, Denomination.SPADES)),
            (10, (4, 3, 2, 1), Bid(2, Denomination.SPADES)),
            (3, (3, 0, 0, 0), PassCall.PASS),
            (11, (4, 4, 2, 1), PassCall.PASS),
            (4, (3, 1, 0, 0), PassCall.PASS),
        ):
            with self.subTest(points=points, suit_hcp=suit_hcp):
                shape = (6, 3, 2, 2)
                profile = HandProfile(points, shape, suit_hcp)
                self.assertEqual(
                    system.choose_call(context(profile, (), legal_calls, Seat.NORTH)),
                    expected,
                )

    def test_preempt_length_maps_to_supported_levels(self) -> None:
        system = load_system(PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        cases = (
            ((6, 3, 2, 2), (4, 0, 0, 0), Bid(2, Denomination.SPADES)),
            ((7, 3, 2, 1), (4, 0, 0, 0), Bid(3, Denomination.SPADES)),
            ((8, 3, 1, 1), (4, 0, 0, 0), Bid(4, Denomination.SPADES)),
            ((1, 1, 2, 9), (0, 0, 0, 4), Bid(5, Denomination.CLUBS)),
        )
        for shape, suit_hcp, expected in cases:
            with self.subTest(shape=shape):
                profile = HandProfile(sum(suit_hcp), shape, suit_hcp)
                self.assertEqual(
                    system.choose_call(context(profile, (), legal_calls, Seat.NORTH)),
                    expected,
                )

    def test_preempts_choose_longest_qualifying_suit_then_suit_tie_order(self) -> None:
        system = load_system(PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        cases = (
            ((0, 0, 6, 7), (0, 0, 4, 0), Bid(2, Denomination.DIAMONDS)),
            ((0, 0, 7, 6), (0, 0, 4, 4), Bid(3, Denomination.DIAMONDS)),
            ((0, 1, 6, 6), (0, 0, 4, 4), Bid(2, Denomination.DIAMONDS)),
        )
        for shape, suit_hcp, expected in cases:
            with self.subTest(shape=shape):
                profile = HandProfile(sum(suit_hcp), shape, suit_hcp)
                self.assertEqual(
                    system.choose_call(context(profile, (), legal_calls, Seat.NORTH)),
                    expected,
                )

    def test_six_card_preempts_use_each_quality_rule_and_allow_zero_hcp(self) -> None:
        system = load_system(SIX_CARD_PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        cases = (
            (("T98765", "432", "76", "54"), Bid(2, Denomination.SPADES)),
            (("A98765", "KJ8", "32", "54"), Bid(2, Denomination.SPADES)),
            (("KQ9876", "KQJ", "32", "54"), Bid(2, Denomination.SPADES)),
            (("QJT987", "AKJ", "32", "54"), Bid(2, Denomination.SPADES)),
            (("A98765", "AK8", "32", "54"), PassCall.PASS),
            (("AKQJ98", "Q98", "76", "54"), PassCall.PASS),
        )
        for suits, expected in cases:
            with self.subTest(suits=suits):
                self.assertEqual(
                    system.choose_call(
                        context(
                            _profile_from_suits(suits),
                            (),
                            legal_calls,
                            Seat.NORTH,
                        )
                    ),
                    expected,
                )

    def test_six_card_preempts_map_suit_lengths_and_club_exceptions(self) -> None:
        system = load_system(SIX_CARD_PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        cases = (
            ("spades", 6, Bid(2, Denomination.SPADES)),
            ("hearts", 7, Bid(3, Denomination.HEARTS)),
            ("diamonds", 7, Bid(3, Denomination.DIAMONDS)),
            ("clubs", 6, Bid(3, Denomination.CLUBS)),
            ("clubs", 7, Bid(3, Denomination.CLUBS)),
            ("spades", 8, Bid(4, Denomination.SPADES)),
            ("hearts", 9, Bid(4, Denomination.HEARTS)),
            ("diamonds", 8, Bid(4, Denomination.DIAMONDS)),
            ("clubs", 8, Bid(4, Denomination.CLUBS)),
            ("spades", 9, Bid(4, Denomination.SPADES)),
            ("diamonds", 9, Bid(5, Denomination.DIAMONDS)),
            ("clubs", 9, Bid(5, Denomination.CLUBS)),
        )
        for suit, length, expected in cases:
            with self.subTest(suit=suit, length=length):
                profile = _long_suit_profile(suit, length)
                self.assertEqual(
                    system.choose_call(
                        context(profile, (), legal_calls, Seat.NORTH)
                    ),
                    expected,
                )

    def test_preempt_openings_limit_unbid_majors_by_opening_level(self) -> None:
        suits = (
            Denomination.SPADES, Denomination.HEARTS,
            Denomination.DIAMONDS, Denomination.CLUBS,
        )
        openings = (
            (2, Denomination.DIAMONDS, 6), (2, Denomination.HEARTS, 6),
            (2, Denomination.SPADES, 6), (3, Denomination.CLUBS, 7),
            (3, Denomination.DIAMONDS, 7), (3, Denomination.HEARTS, 7),
            (3, Denomination.SPADES, 7), (4, Denomination.CLUBS, 8),
            (4, Denomination.DIAMONDS, 8), (4, Denomination.HEARTS, 8),
            (4, Denomination.SPADES, 8), (5, Denomination.CLUBS, 9),
            (5, Denomination.DIAMONDS, 9),
        )
        for system_path in (SIX_CARD_PREEMPT_SYSTEM, PREEMPT_SYSTEM):
            system = load_system(system_path)
            for level, suit, length in openings:
                opening = Bid(level, suit)
                maximum = 3 if level == 2 else 4
                for major in (Denomination.SPADES, Denomination.HEARTS):
                    if major is suit:
                        continue
                    for outside_length in (maximum, maximum + 1):
                        if length + outside_length > 13:
                            continue
                        with self.subTest(
                            system=system_path.stem, opening=str(opening),
                            major=major, outside_length=outside_length,
                        ):
                            cards = ["", "", "", ""]
                            cards[suits.index(suit)] = "KJ9876543"[:length]
                            cards[suits.index(major)] = "T9876"[:outside_length]
                            filler = (
                                Denomination.DIAMONDS if suit is Denomination.CLUBS
                                else Denomination.CLUBS
                            )
                            cards[suits.index(filler)] = "98765432"[:13 - length - outside_length]
                            hand = _profile_from_suits((cards[0], cards[1], cards[2], cards[3]))
                            initial = context(hand, (), _preempt_legal_calls(), Seat.NORTH)
                            expected = opening if outside_length == maximum else PassCall.PASS
                            self.assertEqual(system.choose_call(initial), expected)
                            if expected is PassCall.PASS:
                                continue
                            inferred = _infer_public_suit_lengths(initial, system.modules, opening)
                            self.assertLessEqual(inferred[major].maximum, maximum)
                            expression = " ".join(
                                system.dealer_call_condition(initial, opening).expressions
                            )
                            self.assertIn(f"{major.name.lower()}(north) <= {maximum}", expression)

    def test_six_card_preempts_choose_longest_then_keep_suit_tie_order(self) -> None:
        system = load_system(SIX_CARD_PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        cases = (
            (
                ("T98765", "T987654", "", ""),
                PassCall.PASS,
            ),
            (
                ("T98765", "T98765", "2", ""),
                PassCall.PASS,
            ),
            (
                ("", "2", "T98765", "T98765"),
                Bid(2, Denomination.DIAMONDS),
            ),
        )
        for suits, expected in cases:
            with self.subTest(suits=suits):
                self.assertEqual(
                    system.choose_call(
                        context(
                            _profile_from_suits(suits),
                            (),
                            legal_calls,
                            Seat.NORTH,
                        )
                    ),
                    expected,
                )

    def test_six_card_preempts_retain_standard_opening_priority(self) -> None:
        system = load_system(ROOT / "systems" / "standard-test.toml")
        legal_calls = frozenset(
            {
                PassCall.PASS,
                *(
                    Bid(level, denomination)
                    for level in range(1, 8)
                    for denomination in Denomination
                ),
            }
        )
        profile = _profile_from_suits(("KQ9876", "AJT2", "54", "3"))
        self.assertEqual(
            system.choose_call(context(profile, (), legal_calls, Seat.NORTH)),
            Bid(1, Denomination.SPADES),
        )

    def test_six_card_preempts_dealer_constraints_include_honor_quality(self) -> None:
        system = load_system(SIX_CARD_PREEMPT_SYSTEM)
        profile = _profile_from_suits(("QJT987", "AKJ", "32", "54"))
        decision_context = context(
            profile,
            (),
            _preempt_legal_calls(),
            Seat.NORTH,
        )
        condition = system.dealer_call_condition(
            decision_context,
            Bid(2, Denomination.SPADES),
        )
        expression = " ".join(condition.expressions)
        self.assertTrue(condition.selects_call)
        self.assertIn("hcp(north, spades)", expression)
        for card in ("AS", "KS", "QS", "JS", "TS", "9S"):
            with self.subTest(card=card):
                self.assertIn(f"hascard(north, {card})", expression)

    def test_six_card_preempts_require_suit_hcp_and_rank_metadata(self) -> None:
        system = load_system(SIX_CARD_PREEMPT_SYSTEM)
        profile_without_rank_detail = HandProfile(
            8,
            (6, 3, 2, 2),
            (4, 4, 0, 0),
        )
        with self.assertRaisesRegex(ValueError, "honor and intermediate ranks"):
            system.choose_call(
                context(
                    profile_without_rank_detail,
                    (),
                    _preempt_legal_calls(),
                    Seat.NORTH,
                )
            )

        profile_without_suit_hcp = HandProfile(
            8,
            (6, 3, 2, 2),
            suit_honors=("A", "KJ", "", ""),
            suit_intermediates=("9", "", "", ""),
        )
        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            system.choose_call(
                context(
                    profile_without_suit_hcp,
                    (),
                    _preempt_legal_calls(),
                    Seat.NORTH,
                )
            )

    def test_suit_tie_order_is_selected_by_module_toml(self) -> None:
        suit_order = '["clubs", "diamonds", "hearts", "spades"]'
        conditions = (
            ("diamonds", "2D"),
            ("clubs", "2C"),
        )
        rules = "\n".join(
            f"""\
[[rules]]
id = "open-{suit}"
call = "{call}"

[rules.when]
min_hcp = 4
max_hcp = 10
suit = "{suit}"
min_suit_length = 6
min_suit_hcp = 4
max_outside_major_length = 3
longest_qualifying_suit_min_length = 6
suit_tie_order = {suit_order}
"""
            for suit, call in conditions
        )
        module = f"""\
schema_version = 1
kind = "module"
id = "tie-order"
version = "1.0.0"
name = "Configurable suit tie order"

{rules}"""
        manifest = """\
schema_version = 1
kind = "system"
id = "tie-order-system"
version = "1.0.0"
name = "Configurable suit tie order"
on_no_match = "PASS"

[[modules]]
id = "tie-order"
version = "1.0.0"
path = "module.toml"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "module.toml").write_text(module, encoding="utf-8")
            system_path = path / "system.toml"
            system_path.write_text(manifest, encoding="utf-8")
            system = load_system(system_path)

        profile = HandProfile(8, (0, 1, 6, 6), (0, 0, 4, 4))
        self.assertEqual(
            system.choose_call(
                context(
                    profile,
                    (),
                    frozenset(
                        {
                            PassCall.PASS,
                            Bid(2, Denomination.CLUBS),
                            Bid(2, Denomination.DIAMONDS),
                        }
                    ),
                    Seat.NORTH,
                )
            ),
            Bid(2, Denomination.CLUBS),
        )

    def test_preempts_reject_outside_major_and_any_prior_contract_bid(self) -> None:
        system = load_system(PREEMPT_SYSTEM)
        legal_calls = _preempt_legal_calls()
        outside_major = HandProfile(4, (4, 0, 6, 3), (0, 0, 4, 0))
        self.assertIs(
            system.choose_call(context(outside_major, (), legal_calls, Seat.NORTH)),
            PassCall.PASS,
        )

        eligible = HandProfile(4, (6, 3, 2, 2), (4, 0, 0, 0))
        after_pass = (AuctionEntry(Seat.NORTH, PassCall.PASS),)
        self.assertEqual(
            system.choose_call(
                context(eligible, after_pass, legal_calls, Seat.EAST)
            ),
            Bid(2, Denomination.SPADES),
        )
        after_contract = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.CLUBS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        self.assertIs(
            system.choose_call(
                context(eligible, after_contract, legal_calls, Seat.SOUTH)
            ),
            PassCall.PASS,
        )

    def test_preempt_rule_requires_per_suit_hcp_in_hand_profile(self) -> None:
        system = load_system(PREEMPT_SYSTEM)
        profile_without_suit_hcp = HandProfile(8, (6, 3, 2, 2))
        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            system.choose_call(
                context(
                    profile_without_suit_hcp,
                    (),
                    _preempt_legal_calls(),
                    Seat.NORTH,
                )
            )

    def test_simple_overcalls_use_each_level_and_longest_qualifying_suit(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        cases = (
            (
                HandProfile(8, (5, 3, 3, 2)),
                Bid(1, Denomination.CLUBS),
                Bid(1, Denomination.SPADES),
            ),
            (
                HandProfile(9, (5, 3, 3, 2)),
                Bid(1, Denomination.CLUBS),
                Bid(1, Denomination.SPADES),
            ),
            (
                HandProfile(12, (5, 3, 3, 2)),
                Bid(2, Denomination.CLUBS),
                Bid(2, Denomination.SPADES),
            ),
            (
                HandProfile(10, (6, 3, 2, 2)),
                Bid(2, Denomination.CLUBS),
                Bid(2, Denomination.SPADES),
            ),
            (
                HandProfile(13, (2, 4, 2, 5)),
                Bid(2, Denomination.SPADES),
                Bid(3, Denomination.CLUBS),
            ),
            (
                HandProfile(11, (3, 2, 2, 6)),
                Bid(2, Denomination.SPADES),
                Bid(3, Denomination.CLUBS),
            ),
            (
                HandProfile(11, (5, 1, 1, 6)),
                Bid(1, Denomination.HEARTS),
                Bid(2, Denomination.CLUBS),
            ),
            (
                HandProfile(9, (5, 5, 2, 1)),
                Bid(1, Denomination.CLUBS),
                Bid(1, Denomination.SPADES),
            ),
        )
        for hand, opening, expected in cases:
            with self.subTest(opening=opening, shape=hand.shape, hcp=hand.hcp):
                self.assertEqual(
                    system.choose_call(_simple_overcall_context(hand, opening)),
                    expected,
                )

    def test_balancing_overcalls_and_doubles(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        club = Bid(1, Denomination.CLUBS)
        diamond = Bid(1, Denomination.DIAMONDS)
        spade = Bid(1, Denomination.SPADES)
        heart_two = Bid(2, Denomination.HEARTS)
        p = PassCall.PASS
        cases = (
            (club, HandProfile(9, (5, 3, 3, 2)), p),
            (club, HandProfile(10, (5, 3, 3, 2)), spade),
            (spade, HandProfile(11, (3, 5, 3, 2)), p),
            (spade, HandProfile(12, (3, 5, 3, 2)), heart_two),
            (spade, HandProfile(10, (2, 6, 3, 2)), heart_two),
            (diamond, HandProfile(10, (4, 4, 1, 4)), DoubleCall.DOUBLE),
            (diamond, _profile_from_suits(("A5", "AKJ3", "A6", "KT863")), DoubleCall.DOUBLE),
            (club, HandProfile(15, (3, 3, 4, 3)), Bid(1, Denomination.NOTRUMP)),
        )
        for opening, hand, expected in cases:
            with self.subTest(opening=opening, hand=hand):
                ctx = _simple_overcall_context(hand, opening, balancing=True)
                self.assertEqual(system.choose_call(ctx), expected)
                if expected == spade:
                    condition = system.dealer_call_condition(ctx, spade)
                    self.assertTrue(condition.selects_call)
                    self.assertIn("hcp(west) >= 10", " ".join(condition.expressions))

        direct = _simple_overcall_context(HandProfile(9, (5, 3, 3, 2)), club)
        self.assertEqual(system.choose_call(direct), spade)

    def test_systemic_preempts_jump_overcall_in_second_and_fourth_seat(self) -> None:
        system = load_system(ROOT / "systems/standard-test.toml")
        hand = _profile_from_suits(("AKJT98", "765", "43", "32"))
        opening = Bid(1, Denomination.CLUBS)

        self.assertEqual(
            system.choose_call(_simple_overcall_context(hand, opening)),
            Bid(2, Denomination.SPADES),
        )

        rule_of_twenty_hand = _profile_from_suits(
            ("AKQJ98", "J65", "43", "32")
        )
        self.assertEqual(
            system.choose_call(
                _simple_overcall_context(rule_of_twenty_hand, opening)
            ),
            Bid(1, Denomination.SPADES),
        )

        fourth_seat = _simple_overcall_context(hand, opening, balancing=True)
        self.assertIs(system.choose_call(fourth_seat), PassCall.PASS)
        qualifying_hand = _profile_from_suits(("AKQ987", "J65", "43", "32"))
        fourth_seat = replace(fourth_seat, hand=qualifying_hand)
        jump = Bid(2, Denomination.SPADES)
        self.assertEqual(system.choose_call(fourth_seat), jump)
        condition = system.dealer_call_condition(fourth_seat, jump)
        self.assertTrue(condition.selects_call)
        self.assertIn("hcp(west) >= 10", " ".join(condition.expressions))

        suit_response = Bid(1, Denomination.HEARTS)
        response_auction = (
            AuctionEntry(Seat.NORTH, opening),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, suit_response),
        )
        response_context = context(
            hand,
            response_auction,
            _legal_calls(suit_response, Seat.SOUTH, 1, Seat.WEST),
            Seat.WEST,
        )
        self.assertEqual(system.choose_call(response_context), Bid(2, Denomination.SPADES))
        self.assertTrue(
            system.dealer_call_condition(
                response_context, Bid(2, Denomination.SPADES),
            ).selects_call
        )

        notrump_response = Bid(1, Denomination.NOTRUMP)
        notrump_auction = (
            AuctionEntry(Seat.NORTH, opening),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, notrump_response),
        )
        seven_card_spade_hand = _profile_from_suits(
            ("AKJT987", "65", "43", "32")
        )
        notrump_context = context(
            seven_card_spade_hand,
            notrump_auction,
            _legal_calls(notrump_response, Seat.SOUTH, 1, Seat.WEST),
            Seat.WEST,
        )
        self.assertEqual(
            system.choose_call(notrump_context),
            Bid(3, Denomination.SPADES),
        )
        self.assertTrue(
            system.dealer_call_condition(
                notrump_context, Bid(3, Denomination.SPADES),
            ).selects_call
        )

        generated_condition = system.dealer_call_condition(
            _simple_overcall_context(hand, opening),
            Bid(2, Denomination.SPADES),
        )
        self.assertTrue(generated_condition.selects_call)
        self.assertTrue(any("hascard" in expression for expression in generated_condition.expressions))

    def test_systemic_preempt_source_is_module_agnostic(self) -> None:
        manifest = f"""\
schema_version = 1
kind = "system"
id = "traditional-preempts-with-simple-overcalls"
version = "1.0.0"
name = "Traditional preempts with simple overcalls"
on_no_match = "PASS"

[[modules]]
id = "traditional-preempts"
version = "1.1.0"
path = "{ROOT / 'systems/modules/traditional-preempts.toml'}"

[[modules]]
id = "simple-overcalls"
version = "1.1.0"
path = "{ROOT / 'systems/modules/simple-overcalls.toml'}"

[[modules]]
id = "pass-blast-invite"
version = "1.0.0"
path = "{ROOT / 'systems/modules/pass-blast-invite.toml'}"
"""
        with tempfile.TemporaryDirectory() as directory:
            system_path = Path(directory) / "system.toml"
            system_path.write_text(manifest, encoding="utf-8")
            system = load_system(system_path)

        hand = _profile_from_suits(("AKJT98", "765", "43", "32"))
        self.assertEqual(
            system.choose_call(
                _simple_overcall_context(hand, Bid(1, Denomination.CLUBS))
            ),
            Bid(2, Denomination.SPADES),
        )
        auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.CLUBS)),
            AuctionEntry(Seat.EAST, Bid(2, Denomination.SPADES)),
            AuctionEntry(Seat.SOUTH, PassCall.PASS),
        )
        advancer = context(
            HandProfile(8, (3, 3, 5, 2)), auction,
            _legal_calls(Bid(2, Denomination.SPADES), Seat.EAST, 1, Seat.WEST),
            Seat.WEST,
        )
        state = _context_with_public_signals(advancer, system.modules, system.fallback)
        self.assertEqual(state.fit_states[Denomination.SPADES].partner_length.minimum, 6)
        self.assertEqual(state.partner_hcp_range, (4, 10))

    def test_systemic_preempt_must_be_a_jump_in_a_new_suit(self) -> None:
        system = load_system(ROOT / "systems/standard-test.toml")
        hand = _profile_from_suits(("AKJT98", "765", "43", "32"))
        same_suit_opening = Bid(1, Denomination.SPADES)
        two_level_opening = Bid(2, Denomination.CLUBS)

        self.assertIs(
            system.choose_call(_simple_overcall_context(hand, same_suit_opening)),
            PassCall.PASS,
        )
        self.assertIs(
            system.choose_call(_simple_overcall_context(hand, two_level_opening)),
            PassCall.PASS,
        )

    def test_simple_overcalls_enforce_strength_caps_and_tier_boundaries(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        cases = (
            (HandProfile(7, (5, 3, 3, 2)), Bid(1, Denomination.CLUBS)),
            (HandProfile(11, (5, 3, 3, 2)), Bid(2, Denomination.CLUBS)),
            (HandProfile(9, (6, 3, 2, 2)), Bid(2, Denomination.CLUBS)),
            (HandProfile(10, (5, 4, 2, 2)), Bid(2, Denomination.SPADES)),
            (HandProfile(18, (6, 3, 2, 2)), Bid(1, Denomination.HEARTS)),
        )
        for hand, opening in cases:
            with self.subTest(opening=opening, shape=hand.shape, hcp=hand.hcp):
                self.assertIs(
                    system.choose_call(_simple_overcall_context(hand, opening)),
                    PassCall.PASS,
                )

    def test_balanced_overcalls_use_opening_level_stoppers_and_strength(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        balanced_minor = HandProfile(15, (5, 3, 3, 2))
        balanced_major_no_stop_with_long_suit = HandProfile(
            15,
            (5, 3, 3, 2),
            (7, 1, 7, 0),
            ("AK", "J", "AK", ""),
        )
        heart_stopper = HandProfile(
            15,
            (4, 3, 3, 3),
            (7, 3, 4, 1),
            ("AK", "QJ", "A", "J"),
        )
        no_heart_stopper = HandProfile(
            15,
            (4, 3, 3, 3),
            (7, 1, 7, 0),
            ("AK", "J", "AK", ""),
        )
        two_level_jack_stopper = HandProfile(
            16,
            (4, 4, 3, 2),
            (7, 1, 7, 1),
            ("AK", "J", "AK", "J"),
        )
        no_two_level_stopper = HandProfile(
            16,
            (4, 4, 3, 2),
            (7, 0, 7, 2),
            ("AK", "", "AK", "Q"),
        )
        strong_balanced = HandProfile(19, (4, 3, 3, 3))

        expectations = (
            (balanced_minor, Bid(1, Denomination.CLUBS), Bid(1, Denomination.NOTRUMP)),
            (heart_stopper, Bid(1, Denomination.HEARTS), Bid(1, Denomination.NOTRUMP)),
            (no_heart_stopper, Bid(1, Denomination.HEARTS), DoubleCall.DOUBLE),
            (
                balanced_major_no_stop_with_long_suit,
                Bid(1, Denomination.HEARTS),
                DoubleCall.DOUBLE,
            ),
            (
                two_level_jack_stopper,
                Bid(2, Denomination.HEARTS),
                Bid(2, Denomination.NOTRUMP),
            ),
            (no_two_level_stopper, Bid(2, Denomination.HEARTS), DoubleCall.DOUBLE),
            (strong_balanced, Bid(1, Denomination.SPADES), DoubleCall.DOUBLE),
        )
        for hand, opening, expected in expectations:
            with self.subTest(opening=opening, hcp=hand.hcp):
                self.assertEqual(
                    system.choose_call(_simple_overcall_context(hand, opening)),
                    expected,
                )

    def test_one_notrump_overcall_continuations_and_strength_boundaries(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        p = PassCall.PASS

        def response(calls: tuple[Call, ...], hcp: int, shape: tuple[int, int, int, int]) -> DecisionContext:
            seat = Seat.NORTH
            entries = []
            last_bid = None
            bidder = None
            for call in calls:
                entries.append(AuctionEntry(seat, call))
                if isinstance(call, Bid):
                    last_bid, bidder = call, seat
                seat = seat.next
            return context(HandProfile(hcp, shape), tuple(entries),
                           _legal_calls(last_bid, bidder, 1, seat), seat)

        club = Bid(1, Denomination.CLUBS)
        nt = Bid(1, Denomination.NOTRUMP)
        prefix = (club, nt, p)
        for hcp, expected in (
            (0, p), (7, p), (8, Bid(2, Denomination.NOTRUMP)),
            (9, Bid(3, Denomination.NOTRUMP)), (13, Bid(3, Denomination.NOTRUMP)),
        ):
            with self.subTest(hcp=hcp):
                self.assertEqual(system.choose_call(response(prefix, hcp, (3, 3, 3, 4))), expected)

        self.assertEqual(
            system.choose_call(response((club, p, p, nt, p), 8, (3, 3, 3, 4))),
            Bid(2, Denomination.NOTRUMP),
        )

        stayman = prefix + (Bid(2, Denomination.CLUBS), p, Bid(2, Denomination.SPADES), p)
        for hcp, expected in ((13, Bid(4, Denomination.SPADES)), (14, Bid(3, Denomination.HEARTS))):
            with self.subTest(hcp=hcp):
                ctx = response(stayman, hcp, (4, 4, 3, 2))
                self.assertEqual(system.choose_call(ctx), expected)
                self.assertTrue(system.dealer_call_condition(ctx, expected).selects_call)

        for opening in (Denomination.CLUBS, Denomination.DIAMONDS,
                        Denomination.HEARTS, Denomination.SPADES):
            smolen = (Bid(1, opening), nt, p)
            self.assertEqual(system.choose_call(response(smolen, 10, (5, 4, 1, 3))),
                             Bid(2, Denomination.CLUBS))
            smolen += (Bid(2, Denomination.CLUBS), p)
            self.assertEqual(system.choose_call(response(smolen, 15, (2, 3, 4, 4))),
                             Bid(2, Denomination.DIAMONDS))
            smolen += (Bid(2, Denomination.DIAMONDS), p)
            self.assertEqual(system.choose_call(response(smolen, 10, (5, 4, 1, 3))),
                             Bid(3, Denomination.HEARTS))
            smolen += (Bid(3, Denomination.HEARTS), p)
            context_with_evaluator = replace(
                response(smolen, 15, (2, 3, 4, 4)),
                simulation_evaluator=lambda candidates: Bid(3, Denomination.NOTRUMP),
            )
            self.assertEqual(system.choose_call(context_with_evaluator),
                             Bid(3, Denomination.NOTRUMP))

        transfer = prefix + (Bid(2, Denomination.HEARTS), p)
        self.assertEqual(system.choose_call(response(transfer, 18, (4, 3, 4, 2))),
                         Bid(2, Denomination.NOTRUMP))

        invite = prefix + (Bid(2, Denomination.NOTRUMP), p)
        for hcp in (15, 16, 17, 18):
            for winner, expected in (
                (p, p), (Bid(3, Denomination.NOTRUMP), Bid(3, Denomination.DIAMONDS)),
            ):
                seen: list[tuple[Call, ...]] = []

                def evaluate(candidates: Sequence[Call], _bounds: tuple[int, int]) -> Call:
                    seen.append(tuple(candidates))
                    return winner

                ctx = replace(response(invite, hcp, (3, 3, 3, 4)), opposite_hcp_simulation_evaluator=evaluate)
                self.assertEqual(system.choose_call(ctx), expected)
                self.assertEqual(seen, [(p, Bid(3, Denomination.NOTRUMP))])

        with_fallback = system.modules + (load_module(ROOT / "systems/modules/pass-blast-invite.toml"),)
        initial = response(prefix, 9, (3, 3, 3, 4))
        state = _context_with_public_signals(initial, with_fallback, p)
        self.assertEqual(state.partner_hcp_range, (15, 18))
        replay = response(prefix + (Bid(3, Denomination.NOTRUMP), p), 15, (3, 3, 3, 4))
        self.assertIs(_context_with_public_signals(replay, with_fallback, p).auction_strength,
                      AuctionStrength.GAME_FORCING)
        generator = AuctionStateGenerator(with_fallback, fallback=p)
        for index, entry in enumerate(replay.auction):
            before = response(tuple(item.call for item in replay.auction[:index]), 15, (3, 3, 3, 4))
            generator.advance(entry, before)
        self.assertEqual(generator.context_for(replay).auction_strength,
                         _context_with_public_signals(replay, with_fallback, p).auction_strength)

        interference = response((club, nt, Bid(2, Denomination.DIAMONDS)), 10, (5, 4, 1, 3))
        self.assertIsNone(system.modules[0].choose(interference))

        ordinary = load_module(ROOT / "systems/modules/1nt-system.toml")
        ordinary_ctx = response((nt, p, Bid(2, Denomination.CLUBS), p,
                                 Bid(2, Denomination.SPADES), p), 14, (4, 4, 3, 2))
        decision = ordinary.choose(ordinary_ctx)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, Bid(4, Denomination.SPADES))

    def test_major_stopper_rules_require_honor_profile(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        with self.assertRaisesRegex(ValueError, "suit honors"):
            system.choose_call(
                _simple_overcall_context(
                    HandProfile(15, (4, 3, 3, 3)),
                    Bid(1, Denomination.HEARTS),
                )
            )

    def test_simple_takeout_doubles_apply_the_minor_and_major_shapes(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        cases = (
            (
                HandProfile(12, (4, 3, 3, 3)),
                Bid(1, Denomination.CLUBS),
                DoubleCall.DOUBLE,
            ),
            (
                HandProfile(12, (5, 3, 3, 2)),
                Bid(1, Denomination.CLUBS),
                Bid(1, Denomination.SPADES),
            ),
            (
                HandProfile(12, (4, 3, 3, 3)),
                Bid(1, Denomination.DIAMONDS),
                DoubleCall.DOUBLE,
            ),
            (
                HandProfile(10, (4, 3, 1, 5)),
                Bid(2, Denomination.DIAMONDS),
                DoubleCall.DOUBLE,
            ),
            (
                HandProfile(12, (4, 2, 4, 3)),
                Bid(1, Denomination.HEARTS),
                DoubleCall.DOUBLE,
            ),
            (
                HandProfile(10, (4, 1, 4, 4)),
                Bid(2, Denomination.HEARTS),
                DoubleCall.DOUBLE,
            ),
        )
        for hand, opening, expected in cases:
            with self.subTest(opening=opening, shape=hand.shape, hcp=hand.hcp):
                self.assertEqual(
                    system.choose_call(_simple_overcall_context(hand, opening)),
                    expected,
                )

    def test_major_takeout_double_requires_exactly_four_in_other_major(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        hand = HandProfile(10, (5, 2, 3, 3))
        self.assertIs(
            system.choose_call(
                _simple_overcall_context(hand, Bid(2, Denomination.HEARTS))
            ),
            PassCall.PASS,
        )

    def test_simple_overcalls_do_not_apply_after_opponents_respond(self) -> None:
        system = load_system(SIMPLE_OVERCALL_SYSTEM)
        hand = HandProfile(12, (4, 3, 3, 3))
        wrong_auction = (
            AuctionEntry(Seat.NORTH, Bid(1, Denomination.CLUBS)),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, Bid(1, Denomination.HEARTS)),
        )
        decision = system.choose_call(
            context(
                hand,
                wrong_auction,
                frozenset({PassCall.PASS, DoubleCall.DOUBLE}),
                Seat.WEST,
            )
        )
        self.assertIs(decision, PassCall.PASS)

    def test_higher_priority_module_can_handle_artificial_eligible_opening(self) -> None:
        special_module = """\
schema_version = 1
kind = "module"
id = "special-2c-response"
version = "1.0.0"
name = "Special 2C response"

[[rules]]
id = "special-response"
call = "2D"

[rules.when]
min_hcp = 0
"""
        manifest = f"""\
schema_version = 1
kind = "system"
id = "combined-overcalls"
version = "1.0.0"
name = "Special response before simple overcalls"
on_no_match = "PASS"

[[modules]]
id = "special-2c-response"
version = "1.0.0"
path = "special.toml"

[[modules]]
id = "simple-overcalls"
version = "1.1.0"
path = "{ROOT / 'systems/modules/simple-overcalls.toml'}"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "special.toml").write_text(special_module, encoding="utf-8")
            system_path = path / "system.toml"
            system_path.write_text(manifest, encoding="utf-8")
            system = load_system(system_path)

        self.assertEqual(
            system.choose_call(
                _simple_overcall_context(
                    HandProfile(10, (6, 3, 2, 2)),
                    Bid(2, Denomination.CLUBS),
                )
            ),
            Bid(2, Denomination.DIAMONDS),
        )


if __name__ == "__main__":
    unittest.main()
