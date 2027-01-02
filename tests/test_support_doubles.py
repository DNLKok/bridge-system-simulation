from dataclasses import replace
from pathlib import Path
import tomllib
from unittest.mock import Mock

import pytest

from bridge_sim import support_doubles
from bridge_sim.auction import _simulation_unconstrained_entries
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import Denomination, HandProfile, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength, PublicFitState, _context_with_public_signals, _matches_module_opening, load_module, load_system,
)
from bridge_sim.support_doubles import support_auction_prefixes
from tests.test_competitive_opener_rebids import call, context


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def system():
    return load_system(ROOT / "systems/dutch-doubleton.toml")


@pytest.mark.parametrize(
    ("auction", "shape", "expected"),
    [
        ("1C P 1H 1S", (3, 3, 3, 4), "X"),
        ("1C P 1H X", (3, 3, 3, 4), "XX"),
        ("1C 1H X 2C", (3, 2, 4, 4), "X"),
        ("1D 1S X 2C", (3, 3, 5, 2), "X"),
        ("1H X 1S X", (3, 5, 2, 3), "XX"),
        ("P 1C P 1H 1S", (3, 3, 4, 3), "X"),
        ("1C P 1H 1NT", (3, 3, 4, 3), "X"),
    ],
)
def test_three_card_support_is_mandatory_at_any_strength(system, auction, shape, expected):
    for hcp in (12, 19):
        assert system.choose_call(context(auction, hcp, shape)) == call(expected)


@pytest.mark.parametrize(
    ("hcp", "expected"), [(12, "2H"), (15, "3H"), (18, "4H")]
)
def test_four_card_support_is_raised(system, hcp, expected):
    assert system.choose_call(context("1C P 1H 1S", hcp, (2, 4, 3, 4))) == call(expected)


def test_all_configured_auction_prefixes_have_a_legal_support_action(system):
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    for opening, left, response, right in support_auction_prefixes():
        auction = " ".join(
            "P" if item == call("P") else "X" if item == call("X") else str(item)
            for item in (opening, left, response, right)
        )
        shape = (3, 5, 3, 2) if opening == call("1H") else (3, 3, 4, 3)
        turn = context(auction, 12, shape)
        assert _matches_module_opening(turn, module), auction
        decision = module.choose(turn)
        assert decision is not None, auction
        assert decision.call == (call("XX") if right == call("X") else call("X")), auction
        assert decision.call in turn.legal_calls


def test_activation_covers_negative_double_inference_but_skips_unrelated_auctions(system):
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    assert _matches_module_opening(context("1C 1H", 10, (4, 2, 4, 3)), module)
    assert not _matches_module_opening(context("1H P 1S P", 12, (3, 3, 3, 4)), module)
    state = _context_with_public_signals(
        context("1C 1H X P", 12, (3, 2, 3, 5)), system.modules, system.fallback,
    )
    assert state.fit_states[Denomination.SPADES].partner_length.minimum == 4
    assert state.fit_states[Denomination.SPADES].partner_length.maximum == 4


@pytest.mark.parametrize("auction", ["1C P 1H 1S X P", "1C P 1H X XX P"])
def test_support_double_publicly_shows_exactly_three_without_claiming_fit(system, auction):
    turn = context(auction, 10, (4, 4, 3, 2))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.fit_states[Denomination.HEARTS].partner_length.minimum == 3
    assert state.fit_states[Denomination.HEARTS].partner_length.maximum == 3
    assert state.fit_states[Denomination.HEARTS].public is not PublicFitState.FIT_ESTABLISHED


def test_opener_considers_notrump_and_possible_major_game_after_two_major(system):
    turn = context("1C P 1H 1S X P 2H P", 18, (3, 3, 3, 4))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.fit_states[Denomination.HEARTS].public is not PublicFitState.FIT_ESTABLISHED
    evaluate = Mock(return_value=(True, False))
    result = system.choose_call(replace(turn, pass_blast_notrump_evaluator=evaluate))
    assert result == call("3NT")
    assert Denomination.HEARTS in evaluate.call_args.args[0]


@pytest.mark.parametrize(
    ("auction", "hcp_range", "fit_established"),
    [
        ("1C P 1H 1S 3H P", (15, 17), True),
        ("1C P 1H 1S X P 2NT P", (10, 11), False),
        ("1C P 1H 1S X P 3H P", (10, 11), True),
    ],
)
def test_invitations_preserve_strength_and_fit_for_continuations(
    system, auction, hcp_range, fit_established,
):
    turn = context(auction, 11, (4, 4, 3, 2))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.invitation
    assert state.partner_hcp_range == hcp_range
    assert "limited_hand" in state.public_tags[turn.seat.next.next]
    assert (state.fit_states[Denomination.HEARTS].public is PublicFitState.FIT_ESTABLISHED) == fit_established


def test_two_major_signoff_is_a_valid_sampled_call_without_forcing_a_fit(system):
    turn = context("1C P 1H 1S X P", 10, (4, 4, 3, 2))
    condition = system.dealer_call_condition(turn, call("2H"))
    assert condition.selects_call
    assert "(hearts(south) >= 4)" in condition.expressions
    assert not any("hearts(south) >= 5" in expression for expression in condition.expressions)


@pytest.mark.parametrize(
    ("auction", "shape", "result", "expected"),
    [
        ("1C P 1H X XX P", (4, 4, 3, 2), (False, True, "3NT", "2H"), "2H"),
        ("1C P 1H X XX P", (4, 4, 3, 2), (False, True, "3NT", "P"), "P"),
        ("1C P 1H X XX P", (4, 4, 3, 2), (False, True, "3NT", "1S"), "1S"),
        ("1C P 1H X XX P", (2, 5, 3, 3), (False, False, "4H", "2H"), "3H"),
        ("1C P 1H X XX P", (2, 5, 3, 3), (True, False, "4H", "2H"), "4H"),
        ("1C P 1H X XX P", (4, 4, 4, 1), (True, False, "3NT", "2H"), "2S"),
        ("1C P 1H 1NT X P", (4, 4, 4, 1), (True, False, "3NT", "2H"), "3NT"),
    ],
)
def test_responder_simulates_contracts_after_support_redouble(system, auction, shape, result, expected):
    game, partscore, game_call, partscore_call = result
    evaluate = Mock(return_value=(game, partscore, call(game_call), call(partscore_call)))
    turn = replace(context(auction, 10, shape), preempt_response_evaluator=evaluate)
    assert system.choose_call(turn) == call(expected)
    partscores, games, _, _ = evaluate.call_args.args
    assert call("2H") in partscores
    assert call("P") in partscores
    assert call("3NT") in games


def test_support_response_candidates_are_editable_in_toml(system, tmp_path):
    source = (ROOT / "systems/modules/support-doubles.toml").read_text()
    start = source.index('id = "support-0-response"')
    threshold = source.index('call = "2C", when = { suit_lengths = { clubs = { min = 5 } } }', start)
    edited = source[:threshold] + source[threshold:].replace(
        'call = "2C", when = { suit_lengths = { clubs = { min = 5 } } }',
        'call = "2C", when = { suit_lengths = { clubs = { min = 6 } } }',
        1,
    )
    path = tmp_path / "support-doubles.toml"
    path.write_text(edited)
    configured = load_module(path)
    original = next(module for module in system.modules if module.module_id == "support-doubles")
    evaluate = Mock(return_value=(False, True, call("3NT"), call("2H")))
    turn = replace(
        context("1C P 1H X XX P", 10, (2, 4, 2, 5)),
        preempt_response_evaluator=evaluate,
    )
    decision = original.choose(turn)
    assert decision is not None
    assert decision.call == call("2H")
    assert call("2C") in evaluate.call_args.args[0]
    assert call("5C") in evaluate.call_args.args[1]
    decision = configured.choose(turn)
    assert decision is not None
    assert decision.call == call("2H")
    assert call("2C") not in evaluate.call_args.args[0]
    assert call("5C") not in evaluate.call_args.args[1]


def test_support_response_rejects_unconfigured_restricted_game(tmp_path):
    source = (ROOT / "systems/modules/support-doubles.toml").read_text()
    start = source.index('id = "support-0-response"')
    threshold = source.index('restricted_game = "3NT"', start)
    edited = source[:threshold] + source[threshold:].replace(
        'restricted_game = "3NT"', 'restricted_game = "7NT"', 1,
    )
    path = tmp_path / "invalid-support.toml"
    path.write_text(edited)
    with pytest.raises(ValueError, match="restricted_game must be a configured game"):
        load_module(path)


def test_support_response_legacy_flag_loads_toml(system, tmp_path):
    path = tmp_path / "legacy.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "legacy"\n'
        'version = "1.0.0"\nname = "Legacy"\n'
        'partner_opening_calls = ["1C", "1D", "1H", "1S"]\n'
        'support_doubles = true\n'
    )
    legacy = load_module(path)
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    responses = tuple(rule for rule in module.rules if rule.support_double_response is not None)
    assert legacy.rules == responses


def test_support_response_remapping_uses_target_auction_stopper(tmp_path):
    support_path = ROOT / "systems/modules/support-doubles.toml"
    path = tmp_path / "remapped.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "remapped"\n'
        'version = "1.0.0"\nname = "Remapped"\n'
        'partner_opening_calls = ["1C", "1D", "1H", "1S"]\n'
        '[[imports]]\nid = "support-doubles"\nversion = "1.0.0"\n'
        f'path = "{support_path}"\n'
        'auction_remap = { opening_call = "1C", from = ["PASS", "1H", "1S"], '
        'to = ["1D", "1H", "1S"], include_descendants = true, '
        'partner_opening_calls = ["1C", "1D", "1H", "1S"] }\n'
    )
    module = load_module(path)
    turn = context("1C 1D 1H 1S X P", 10, (3, 4, 3, 3))
    turn = replace(
        turn, hand=HandProfile(10, (3, 4, 3, 3), suit_honors=("A", "", "", "")),
        preempt_response_evaluator=Mock(return_value=(True, False, call("3NT"), call("2H"))),
    )
    decision = module.choose(turn)
    assert decision is not None
    assert decision.call == call("2D")


def test_support_response_remapping_outside_configured_routes_preserves_behavior(tmp_path):
    support_path = ROOT / "systems/modules/support-doubles.toml"
    path = tmp_path / "remapped.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "remapped"\n'
        'version = "1.0.0"\nname = "Remapped"\n'
        'partner_opening_calls = ["1C", "1D", "1H", "1S"]\n'
        '[[imports]]\nid = "support-doubles"\nversion = "1.0.0"\n'
        f'path = "{support_path}"\n'
        'auction_remap = { opening_call = "1H", from = ["PASS", "1S", "2D"], '
        'to = ["2C", "X", "2D"], include_descendants = true, '
        'partner_opening_calls = ["1C", "1D", "1H", "1S"] }\n'
    )
    module = load_module(path)
    turn = context("1H 2C X 2D X P", 10, (2, 4, 4, 3))
    turn = replace(
        turn, hand=HandProfile(10, (2, 4, 4, 3), suit_honors=("", "", "", "A")),
        preempt_response_evaluator=Mock(return_value=(True, False, call("3NT"), call("2H"))),
    )
    decision = module.choose(turn)
    assert decision is not None
    assert decision.call == call("3NT")


@pytest.mark.parametrize(("custom_header", "cue"), [(False, "3D"), (True, "4D")])
def test_uncommon_remap_uses_compiled_live_template_and_source_dealer_plan(monkeypatch, custom_header, cue):
    source = (ROOT / "systems/modules/support-doubles.toml").read_text()
    header, plan, *_ = tomllib.loads(source)["support_double_responses"]
    header["remapped"]["cue_calls"]["D"] = ["4D"]
    plan["strength_simulation"]["dealer_select_calls"] = ["2H"]
    rules = support_doubles.build_response_rules([header, plan] if custom_header else [plan])
    route = rules[0].support_double_response
    assert route is not None

    def fail(*args, **kwargs):
        pytest.fail("A live remap must not read TOML or parse a simulation plan")

    for name in ("_compile_remapped", "_parse_call", "_parse_condition", "_parse_strength_simulation"):
        monkeypatch.setattr(support_doubles, name, fail)
    monkeypatch.setattr(tomllib, "load", fail)

    turn = context("1C 1D 1H 2S X P", 10, (3, 4, 3, 3))
    evaluate = Mock(return_value=(True, False, call("3NT"), call("2H")))
    turn = replace(
        turn, hand=replace(turn.hand, suit_honors=("A", "", "", "")),
        preempt_response_evaluator=evaluate,
    )
    assert route.choose(turn, rules[0].rule_id) == call(cue)
    assert evaluate.call_args.args[:2] == ((call("2H"), call("P")), (call("3NT"),))
    assert route.dealer_condition(turn, call("2H")).selects_call
    assert not route.dealer_condition(turn, call("P")).selects_call


def test_support_response_requires_stopper_information(system):
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    turn = context("1C P 1H 1S X P", 10, (4, 4, 3, 2))
    with pytest.raises(ValueError, match="require suit honors"):
        module.choose(turn)


def test_support_response_rejects_unconfigured_simulation_result(system):
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    turn = context("1C P 1H X XX P", 10, (4, 4, 3, 2))
    turn = replace(
        turn, preempt_response_evaluator=Mock(return_value=(True, False, call("5C"), call("2H"))),
    )
    with pytest.raises(RuntimeError, match="unconfigured call"):
        module.choose(turn)


def test_diamond_invitation_has_priority_over_notrump(system):
    turn = context("1D P 1H 1S X P", 10, (3, 4, 3, 3))
    turn = replace(
        turn, hand=HandProfile(10, (3, 4, 3, 3), suit_honors=("A", "", "", "")),
        preempt_response_evaluator=Mock(return_value=(False, False, call("3NT"), call("2H"))),
    )
    assert system.choose_call(turn) == call("3D")


def test_no_natural_return_to_opponents_suit_and_cue_is_game_forcing(system):
    turn = context("1C P 1S 2C X P", 12, (4, 2, 2, 5))
    turn = replace(
        turn, hand=HandProfile(12, (4, 2, 2, 5), suit_honors=("", "", "", "")),
        preempt_response_evaluator=Mock(return_value=(True, False, call("3NT"), call("2S"))),
    )
    assert system.choose_call(turn) == call("3C")
    partscores = turn.preempt_response_evaluator.call_args.args[0]
    assert call("3C") not in partscores
    state = _context_with_public_signals(
        context("1C P 1S 2C X P 3C P", 14, (3, 3, 3, 4)), system.modules, system.fallback,
    )
    assert state.auction_strength is AuctionStrength.GAME_FORCING


def test_game_force_cue_denies_other_suitable_game_bids(system):
    turn = context("1C P 1H X XX P", 12, (4, 4, 4, 1))
    condition = system.dealer_call_condition(turn, call("2S"))
    expression = " ".join(condition.expressions)
    assert "(hearts(south) <= 4)" in expression
    assert "(clubs(south) <= 4)" in expression
    assert "!(shape(south, any 4333 + any 4432 + any 5332))" in expression


def test_available_major_game_takes_priority_over_game_force_cue(system):
    turn = context("1C P 1H 1S X P", 12, (2, 5, 4, 2))
    turn = replace(
        turn, hand=HandProfile(12, (2, 5, 4, 2), suit_honors=("", "", "", "")),
        preempt_response_evaluator=Mock(return_value=(True, False, call("3NT"), call("2H"))),
    )
    assert system.choose_call(turn) == call("4H")


@pytest.mark.parametrize(
    ("auction", "hcp_range"),
    [
        ("1C P 1H X XX P 1S P", (9, 11)),
        ("1C P 1H X XX P 2C P", (8, 9)),
        ("1D P 1H 1S X P 3D P", (10, 11)),
    ],
)
def test_natural_responses_are_limited_and_nonforcing(system, auction, hcp_range):
    turn = context(auction, 15, (3, 3, 3, 4))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.partner_hcp_range == hcp_range
    assert "limited_hand" in state.public_tags[turn.seat.next.next]
    assert not state.one_round_forcing


def test_notrump_announces_shape_and_direct_overcall_stopper_to_dealer(system):
    turn = context("1C 1D 1H 1S X P", 12, (3, 4, 3, 3))
    condition = system.dealer_call_condition(turn, call("3NT"))
    assert condition.selects_call
    expression = " ".join(condition.expressions)
    assert "shape(south, any 4333 + any 4432 + any 5332)" in expression
    assert "hascard(south, AD)" in expression
    assert "hascard(south, AS)" not in expression


def test_passing_denies_three_card_major_support(system):
    turn = context("1C P 1H 1S P P", 10, (4, 4, 3, 2))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.fit_states[Denomination.HEARTS].partner_length.maximum == 2
    expressions = system.dealer_call_condition(
        context("1C P 1H 1S", 12, (3, 2, 4, 4)), call("P"),
    ).expressions
    assert any("hcp(north) >= 18" in expression for expression in expressions)


def test_balanced_minimum_passes_instead_of_bidding_one_notrump(system):
    turn = context("1C P 1H X", 13, (4, 2, 3, 4))
    assert system.choose_call(turn) == call("P")


def test_opener_does_not_rebid_a_suit_opponents_have_bid(system):
    turn = context("1D P 1S 2D", 13, (2, 2, 6, 3))
    assert system.choose_call(turn) == call("P")


def test_strong_notrump_requires_only_the_direct_overcall_stopper(system):
    turn = context("1C 1D 1H 1S", 18, (4, 2, 4, 3))
    stopped = HandProfile(18, (4, 2, 4, 3), suit_honors=("", "", "A", ""))
    missing = HandProfile(18, (4, 2, 4, 3), suit_honors=("A", "", "", ""))
    assert system.choose_call(replace(turn, hand=stopped)) == call("1NT")
    assert system.choose_call(replace(turn, hand=missing)) == call("P")
    expression = " ".join(system.dealer_call_condition(turn, call("1NT")).expressions)
    assert "hascard(north, AD)" in expression
    assert "hascard(north, AS)" not in expression


@pytest.mark.parametrize("opening", ["1C", "1D"])
def test_double_of_heart_response_claims_spades_for_opener(system, opening):
    turn = context(f"{opening} X 1H X", 18, (4, 2, 3, 4))
    for honors, expected in (("A", "1NT"), ("", "P")):
        hand = replace(turn.hand, suit_honors=(honors, "", "", ""))
        assert system.choose_call(replace(turn, hand=hand)) == call(expected)
    assert system.choose_call(context(f"{opening} X 1H X", 12, (3, 3, 4, 3))) == call("XX")
    expression = " ".join(system.dealer_call_condition(turn, call("1NT")).expressions)
    assert "hascard(north, AS)" in expression


@pytest.mark.parametrize(
    ("auction", "shape", "honors", "expected"),
    [
        ("1C 1D 1H 1S", (1, 1, 3, 8), ("", "", "A", ""), "3NT"),
        ("1C 1D 1H 1S", (1, 1, 3, 8), ("A", "", "", ""), "2D"),
        ("1C X 1H X", (1, 1, 3, 8), ("", "", "", ""), "1S"),
        ("1D X 1H X", (2, 1, 7, 3), ("", "", "", ""), "1S"),
    ],
)
def test_strong_long_suit_uses_designated_stopper_or_cue(
    system, auction, shape, honors, expected,
):
    turn = context(auction, 18, shape)
    turn = replace(turn, hand=replace(turn.hand, suit_honors=honors))
    assert system.choose_call(turn) == call(expected)
    state = _context_with_public_signals(
        context(f"{auction} {expected} P", 10, (4, 4, 3, 2)),
        system.modules, system.fallback,
    )
    assert state.auction_strength is AuctionStrength.GAME_FORCING


@pytest.mark.parametrize(
    ("predeal", "observed", "possible"),
    [
        ("SK, H5, DAQJ62, CAKJ984", "3NT", True),
        ("SK, H5, DAQJ62, CAKJ984", "2D", False),
        ("SA, HA, D765, CAKQJ9876", "2D", True),
        ("SA, HA, D765, CAKQJ9876", "3NT", False),
    ],
)
def test_direct_overcall_stopper_is_enforced_in_dealer(
    system, tmp_path, predeal, observed, possible,
):
    turn = context("1C 1D 1H 1S", 18, (1, 1, 3, 8))
    condition = system.dealer_call_condition(turn, call(observed))
    script = _conditional_dealer_script(
        Seat.NORTH, Vulnerability.NONE, condition.expressions, generate=1000,
    ).replace("vulnerable none", f"vulnerable none\npredeal north {predeal}")
    path = tmp_path / "direct-stopper.dealer"
    path.write_text(script, encoding="utf-8")
    if possible:
        assert len(tuple(DealerProvider().generate(path, seed=3))) == 1
    else:
        with pytest.raises(NoDealsGeneratedError):
            tuple(DealerProvider().generate(path, seed=3))


@pytest.mark.parametrize(
    ("auction", "shape", "honors", "expected"),
    [
        ("1C 1D 1H 1S X P", (4, 4, 3, 2), ("", "", "A", ""), "3NT"),
        ("1C 1D 1H 1S X P", (4, 4, 3, 2), ("A", "", "", ""), "2D"),
        ("1D 1H X 2C X P", (4, 4, 2, 3), ("", "A", "", ""), "3NT"),
        ("1D 1H X 2C X P", (4, 4, 2, 3), ("", "", "", "A"), "2H"),
        ("1C X 1H X XX P", (4, 4, 3, 2), ("A", "", "", ""), "3NT"),
        ("1C X 1H X XX P", (4, 4, 3, 2), ("", "", "", ""), "1S"),
    ],
)
def test_responder_uses_the_designated_opponent_suit_for_notrump_and_cue(
    system, auction, shape, honors, expected,
):
    turn = context(auction, 12, shape)
    partscore = "2S" if auction.startswith("1D 1H X") else "2H"
    turn = replace(
        turn, hand=replace(turn.hand, suit_honors=honors),
        preempt_response_evaluator=Mock(
            return_value=(True, False, call("3NT"), call(partscore)),
        ),
    )
    assert system.choose_call(turn) == call(expected)
    state = _context_with_public_signals(
        context(f"{auction} {expected} P", 15, (3, 3, 4, 3)),
        system.modules, system.fallback,
    )
    assert state.auction_strength is AuctionStrength.GAME_FORCING


@pytest.mark.parametrize("auction", ["1C 1D X 1H", "1D 2C X 2D"])
def test_ambiguous_negative_double_is_outside_support_doubles(system, auction):
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    assert module.choose(context(auction, 12, (3, 3, 4, 3))) is None


@pytest.mark.parametrize(("honors", "expected"), [("A", "3NT"), ("", "2S")])
def test_strong_six_card_opening_suit_uses_notrump_or_forcing_cue(system, honors, expected):
    turn = context("1D P 1H 1S", 18, (3, 1, 6, 3))
    hand = HandProfile(18, (3, 1, 6, 3), suit_honors=(honors, "", "", ""))
    assert system.choose_call(replace(turn, hand=hand)) == call(expected)
    state = _context_with_public_signals(
        context(f"1D P 1H 1S {expected} P", 10, (4, 4, 3, 2)),
        system.modules, system.fallback,
    )
    assert state.auction_strength is AuctionStrength.GAME_FORCING
    assert state.partner_hcp_range[0] >= 18


@pytest.mark.parametrize(
    ("auction", "hcp", "shape", "honors", "expected"),
    [
        ("1C P 1H 1S", 18, (1, 1, 5, 6), ("K", "", "AQJ", "AKJ"), "2D"),
        ("1C P 1H 1S", 19, (1, 1, 5, 6), ("A", "", "AQJ", "AKJ"), "3NT"),
        ("1C P 1H 1S", 19, (1, 1, 3, 8), ("K", "", "AQ", "AKQJ"), "2S"),
        ("1D P 1H 1S", 20, (2, 1, 6, 4), ("J", "", "AKQ", "AKQJ"), "3C"),
        ("1C 1D 1H X", 18, (4, 1, 2, 6), ("Q", "", "", "AKQJ"), "2S"),
        ("1C 1D 1H X", 17, (4, 1, 2, 6), ("Q", "", "", "AKQJ"), "1S"),
        ("1C 1D 1H X", 18, (4, 1, 3, 5), ("Q", "", "", "AKQJ"), "1S"),
    ],
)
def test_strong_natural_bids_take_priority_over_opener_cue(system, auction, hcp, shape, honors, expected):
    turn = context(auction, hcp, shape)
    assert system.choose_call(replace(
        turn, hand=HandProfile(hcp, shape, suit_honors=honors),
    )) == call(expected)


def test_reverse_after_interference_remains_game_forcing(system):
    turn = context("1C P 1H 1S 2D P", 10, (3, 5, 3, 2))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.auction_strength is AuctionStrength.GAME_FORCING
    assert state.partner_hcp_range[0] >= 16
    assert state.fit_states[Denomination.CLUBS].partner_length.minimum >= 5
    assert state.fit_states[Denomination.DIAMONDS].partner_length.minimum >= 4


@pytest.mark.parametrize(
    ("auction", "predeal", "observed", "possible"),
    [
        ("1C P 1H 1S", "SK, H5, DAQJ62, CAKJ984", "2D", True),
        ("1C P 1H 1S", "SK, H5, DAQJ62, CAKJ984", "2S", False),
        ("1C P 1H 1S", "SA, H5, DAQJ62, CAKJ984", "3NT", True),
        ("1C P 1H 1S", "SA, H5, DAQJ62, CAKJ984", "2D", False),
        ("1C P 1H 1S", "SK, H5, DAQ2, CAKQJ9876", "2S", True),
        ("1D P 1H 1S", "SJ2, H3, DAKQ987, CAKQJ", "3C", True),
        ("1D P 1H 1S", "SJ2, H3, DAKQ987, CAKQJ", "2S", False),
    ],
)
def test_opener_cue_dealer_constraints_deny_eligible_strong_suits(
    system, tmp_path, auction, predeal, observed, possible,
):
    turn = context(auction, 18, (1, 1, 5, 6))
    condition = system.dealer_call_condition(turn, call(observed))
    script = _conditional_dealer_script(
        Seat.NORTH, Vulnerability.NONE, condition.expressions, generate=1000,
    ).replace("vulnerable none", f"vulnerable none\npredeal north {predeal}")
    path = tmp_path / "strong-cue.dealer"
    path.write_text(script, encoding="utf-8")
    if possible:
        assert len(tuple(DealerProvider().generate(path, seed=3))) == 1
    else:
        with pytest.raises(NoDealsGeneratedError):
            tuple(DealerProvider().generate(path, seed=3))


@pytest.mark.parametrize(
    ("auction", "hcp", "shape", "expected"),
    [
        ("1C P 1H 1S", 14, (2, 2, 4, 5), "P"),
        ("1C P 1H 1S", 15, (2, 2, 4, 5), "2C"),
        ("1C P 1H 1S", 14, (3, 1, 4, 5), "P"),
        ("1C P 1H 1S", 15, (3, 1, 4, 5), "2C"),
        ("1D P 1S 2C", 14, (2, 4, 5, 2), "P"),
        ("1D P 1S 2C", 15, (2, 4, 5, 2), "2D"),
        ("1C P 1H X", 14, (2, 2, 4, 5), "P"),
        ("1C P 1H X", 15, (2, 2, 4, 5), "2C"),
        ("1C 1H X 1S", 14, (2, 2, 4, 5), "P"),
        ("1C 1H X 1S", 15, (2, 2, 4, 5), "2C"),
        ("1D P 1H 1S", 14, (2, 2, 5, 4), "2C"),
        ("1C P 1H 1S", 13, (3, 0, 5, 5), "2C"),
    ],
)
def test_five_card_opening_suit_rebids_require_extras_with_5422_or_5431(
    system, auction, hcp, shape, expected,
):
    assert system.choose_call(context(auction, hcp, shape)) == call(expected)


@pytest.mark.parametrize(
    ("predeal", "observed", "possible"),
    [
        ("SJ9, HT7, DAKJ7, CAJT32", "P", True),
        ("SJ9, HT7, DAKJ7, CAJT32", "2C", False),
        ("SJ9, HT7, DAKQ7, CAJT32", "P", False),
        ("SJ9, HT7, DAKQ7, CAJT32", "2C", True),
        ("SJ9, HT7, DAK7, CAJT632", "2C", True),
    ],
)
def test_five_card_rebid_strength_is_reflected_in_dealer_constraints(
    system, tmp_path, predeal, observed, possible,
):
    turn = context("1C P 1H 1S", 14, (2, 2, 4, 5))
    condition = system.dealer_call_condition(turn, call(observed))
    script = _conditional_dealer_script(
        Seat.NORTH, Vulnerability.NONE, condition.expressions, generate=1000,
    ).replace("vulnerable none", f"vulnerable none\npredeal north {predeal}")
    path = tmp_path / "rebid.dealer"
    path.write_text(script, encoding="utf-8")
    if possible:
        assert len(tuple(DealerProvider().generate(path, seed=3))) == 1
    else:
        with pytest.raises(NoDealsGeneratedError):
            tuple(DealerProvider().generate(path, seed=3))


@pytest.mark.parametrize(
    ("auction", "hcp", "shape", "expected"),
    [
        ("1C P 1H 1S", 13, (2, 2, 3, 6), "2C"),
        ("1C P 1H 1S", 16, (2, 2, 3, 6), "3C"),
        ("1H P 1S 2C", 16, (2, 6, 3, 2), "3H"),
    ],
)
def test_natural_long_suit_rebids_keep_existing_strength_ranges(system, auction, hcp, shape, expected):
    assert system.choose_call(context(auction, hcp, shape)) == call(expected)


@pytest.mark.parametrize("auction", ["1D 1S 2H X", "1C P 1H 2H", "1H 1S X 2C"])
def test_unqualified_auctions_do_not_use_support_doubles(system, auction):
    turn = context(auction, 12, (3, 3, 4, 3))
    module = next(module for module in system.modules if module.module_id == "support-doubles")
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert module.choose(state) is None


def test_opener_uses_pass_blast_invite_after_minor_return(system):
    turn = context("1C P 1H X XX P 2C P", 18, (3, 3, 3, 4))
    evaluate = Mock(return_value=(False, False))
    result = system.choose_call(replace(turn, pass_blast_notrump_evaluator=evaluate))
    assert result == call("2NT")
    assert Denomination.HEARTS in evaluate.call_args.args[0]


@pytest.mark.parametrize("auction", [
    "1D P 1H X 2C P",
    "1D P 1H P 2C P",
    "1D 1H 1S P 2C P",
    "1D P 1NT P 2C P",
])
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ((False, True, "3NT", "P"), "P"),
        ((False, True, "3NT", "2D"), "2D"),
        ((False, False, "3NT", "2D"), "3D"),
        ((True, False, "3NT", "2D"), "3NT"),
        ((True, False, "5D", "2D"), "5D"),
    ],
)
def test_diamond_club_rebid_compares_known_fit_contracts(system, auction, outcome, expected):
    turn = context(auction, 9, (3, 4, 4, 2))
    game, partscore, best_game, best_partscore = outcome
    evaluate = Mock(return_value=(game, partscore, call(best_game), call(best_partscore)))
    assert system.choose_call(replace(turn, preempt_response_evaluator=evaluate)) == call(expected)
    partscores, games, preferred, _ = evaluate.call_args.args
    assert partscores == (call("P"), call("2D"))
    assert games == preferred == (call("3NT"), call("5D"))


@pytest.mark.parametrize(
    ("shape", "expected", "games"),
    [
        ((4, 4, 3, 2), "2NT", ("3NT",)),
        ((3, 4, 2, 4), "3C", ("3NT", "5C")),
        ((1, 4, 4, 4), "3C", ("3NT", "5C", "5D")),
    ],
)
def test_diamond_club_invitations_prefer_known_minor_fit(system, shape, expected, games):
    turn = context("1D P 1H X 2C P", 9, shape)
    evaluate = Mock(return_value=(False, False, call("3NT"), call("P")))
    choose = Mock(return_value=call("3C"))
    assert system.choose_call(replace(
        turn, preempt_response_evaluator=evaluate, simulation_evaluator=choose,
    )) == call(expected)
    assert evaluate.call_args.args[1] == tuple(map(call, games))
    if len(games) == 3:
        choose.assert_called_once_with((call("3C"), call("3D")))
    else:
        choose.assert_not_called()


def test_strength_simulation_rejects_an_unconfigured_result(system):
    turn = context("1D P 1H X 2C P", 9, (3, 4, 4, 2))
    evaluate = Mock(return_value=(True, False, call("5C"), call("P")))
    with pytest.raises(RuntimeError, match="unconfigured call"):
        system.choose_call(replace(turn, preempt_response_evaluator=evaluate))


def test_strength_simulation_requires_fit_for_every_invitation(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "invalid"\nversion = "1.0.0"\nname = "Invalid"\n'
        '[[rules]]\nid = "bad"\nwhen = { opening_call = "1D" }\n'
        'strength_simulation = { partscores = ["PASS"], games = ["3NT"], '
        'invitations = ["3C"], fallback_invitation = "2NT", fit_requirements = { "3D" = "diamonds" } }\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incompatible strength_simulation calls"):
        load_module(path)


def test_conditional_strength_simulation_is_available_to_other_modules(tmp_path):
    path = tmp_path / "conditional.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "conditional"\n'
        'version = "1.0.0"\nname = "Conditional"\n'
        '[[rules]]\nid = "response"\n'
        'when = { opening_call = "1C", after_opening_calls = ["PASS", "1H", "1S", "X", "PASS"] }\n'
        '[rules.strength_simulation]\n'
        'dealer_select_calls = ["PASS"]\nstopper_suits = ["spades"]\n'
        'partscores = [{ options = [{ call = "2H" }] }, { options = [{ call = "PASS" }] }, '
        '{ options = [{ call = "1D", when = { suit_lengths = { diamonds = { min = 4 } } } }, '
        '{ call = "2D", when = { suit_lengths = { diamonds = { min = 5 } } } }, '
        '{ call = "3D", when = { suit_lengths = { diamonds = { min = 4 } } } }], legal_only = true }]\n'
        'games = [{ options = [{ call = "3NT" }] }]\n'
        'restricted_game = "3NT"\nrestricted_game_when = { shapes = ["4333", "4432", "5332"] }\n'
        'restricted_game_unconditional = false\nrestricted_game_fallback = "2S"\n'
        'invitations = [{ calls = ["2NT"], require_stoppers = true }]\n',
        encoding="utf-8",
    )
    module = load_module(path)
    evaluate = Mock(return_value=(True, False, call("3NT"), call("2H")))
    turn = context("1C P 1H 1S X P", 10, (3, 4, 4, 2))
    turn = replace(
        turn, hand=HandProfile(10, turn.hand.shape, suit_honors=("", "", "", "")),
        preempt_response_evaluator=evaluate,
    )
    decision = module.choose(turn)
    assert decision is not None and decision.call == call("2S")
    assert evaluate.call_args.args[0] == (call("2H"), call("P"))
    assert module.rules[0].dealer_call_condition(turn, call("P")).selects_call
    assert not module.rules[0].dealer_call_condition(turn, call("2S")).selects_call
    path.write_text(path.read_text().replace('dealer_select_calls = ["PASS"]', 'dealer_select_calls = ["XX"]'))
    with pytest.raises(ValueError, match="dealer_select_calls references an unconfigured call"):
        load_module(path)


@pytest.mark.parametrize("auction", ["1D P 1H X 2C P", "1D P 1H P 2C P"])
def test_minor_rebid_invitation_preserves_public_meaning_and_existing_reply(system, auction):
    turn = context(f"{auction} 3D P", 13, (3, 1, 5, 4))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.invitation
    assert state.partner_hcp_range == (10, 11)
    assert state.fit_states[Denomination.DIAMONDS].public is PublicFitState.FIT_ESTABLISHED
    evaluate = Mock(return_value=call("P"))
    assert system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)) == call("P")
    assert call("5D") in evaluate.call_args.args[0]
    assert call("3NT") in evaluate.call_args.args[0]


def test_minor_rebid_weak_diamond_return_announces_its_existing_range(system):
    turn = context("1D P 1H X 2C P 2D P", 13, (3, 1, 5, 4))
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.partner_hcp_range == (6, 9)
    assert state.fit_states[Denomination.DIAMONDS].public is PublicFitState.FIT_ESTABLISHED


@pytest.mark.parametrize("forcing", ["one-round", "game"])
def test_minor_rebid_simulation_does_not_override_forcing_auctions(system, forcing):
    turn = context("1D P 1H X 2C P", 10, (3, 4, 4, 2))
    turn = replace(
        turn, one_round_forcing=forcing == "one-round",
        auction_strength=(
            AuctionStrength.GAME_FORCING if forcing == "game"
            else AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
        ),
    )
    module = next(module for module in system.modules if module.module_id == "minor-rebid-responses")
    assert not _matches_module_opening(turn, module)
    assert module.choose(turn) is None
    assert not module.dealer_call_condition(turn, call("3D")).selects_call


@pytest.mark.parametrize(
    ("observed", "cards", "possible"),
    [
        ("2D", "SAJ2, HKJ32, D9876, C32", True),
        ("2D", "SAJ2, HKJ32, D987, C432", False),
        ("3D", "SAJ2, HKQ32, D9876, C32", True),
        ("3D", "SAJ2, HKQ32, D987, C432", False),
        ("2NT", "SAJ2, HKQ32, D9876, C32", False),
        ("2NT", "SAJ2, HKQ32, D987, C432", True),
    ],
)
def test_minor_rebid_dealer_conditions_require_the_announced_fit(
    system, tmp_path, observed, cards, possible,
):
    turn = context("1D P 1H X 2C P", 10, (3, 4, 4, 2))
    condition = system.dealer_call_condition(turn, call(observed))
    script = _conditional_dealer_script(
        Seat.NORTH, Vulnerability.NONE, condition.expressions, generate=1000,
    ).replace("vulnerable none", f"vulnerable none\npredeal south {cards}")
    path = tmp_path / "minor-rebid.dealer"
    path.write_text(script, encoding="utf-8")
    if possible:
        assert len(tuple(DealerProvider().generate(path, seed=3))) == 1
    else:
        with pytest.raises(NoDealsGeneratedError):
            tuple(DealerProvider().generate(path, seed=3))


@pytest.mark.parametrize(
    "auction",
    [
        "1C P 1H 1S X P",
        "1C 1H X 2C X P",
        "1C P 1H X XX P 1S P",
        "1C 1D 1H 1S X P",
        "1C X 1H X XX P",
    ],
)
def test_support_simulations_retain_all_auction_calls(auction):
    turn = context(auction, 10, (3, 3, 3, 4))
    assert _simulation_unconstrained_entries(turn.auction, turn.seat) == ()
