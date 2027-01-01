from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from bridge_sim.auction import _simulation_unconstrained_entries
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import AuctionStrength, _context_with_public_signals, load_module, load_system
from tests.test_competitive_opener_rebids import call, context


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def system():
    return load_system(ROOT / "systems/dutch-doubleton.toml")


def turn(auction, hcp, shape, honors=("", "", "", "")):
    return replace(context(auction, hcp, shape), hand=HandProfile(hcp, shape, suit_honors=honors))


@pytest.mark.parametrize(
    ("auction", "shape", "candidates", "chosen"),
    [
        ("1D P 1S 3C", (4, 2, 5, 2), "3S 4S", "3S"),
        ("1C P 1H 3S", (3, 4, 2, 4), "P 4H", "4H"),
        ("1H P 1S 4D", (4, 5, 2, 2), "P 4S", "P"),
        ("1H P 1S 5C", (4, 6, 2, 1), "P 5S", "5S"),
    ],
)
def test_major_fit_simulates_legal_choices(system, auction, shape, candidates, chosen):
    evaluate = Mock(return_value=call(chosen))
    result = system.choose_call(replace(turn(auction, 15, shape), simulation_evaluator=evaluate))
    assert result == call(chosen)
    assert evaluate.call_args.args[0] == tuple(call(item) for item in candidates.split())


def test_fit_comparison_rejects_unconfigured_pass(system):
    decision = replace(turn("1D P 1S 3C", 12, (4, 2, 5, 2)), simulation_evaluator=lambda _: PassCall.PASS)
    with pytest.raises(RuntimeError, match="unconfigured call"):
        system.choose_call(decision)


@pytest.mark.parametrize("auction", ["1D P 1S 3C", "1D P 1S 4C", "1D P 1S 5C"])
def test_takeout_double_requires_seven_card_fit_and_shortness(system, auction):
    assert system.choose_call(turn(auction, 15, (3, 3, 5, 2))) is DoubleCall.DOUBLE
    evaluate = Mock(side_effect=lambda choices: choices[0])
    assert system.choose_call(replace(
        turn(auction, 14, (3, 3, 5, 2)), simulation_evaluator=evaluate,
    )) is not DoubleCall.DOUBLE


@pytest.mark.parametrize(("hcp", "diamonds"), [(17, 4), (16, 5)])
def test_new_suit_is_game_forcing(system, hcp, diamonds):
    hand = (2, 5, diamonds, 6 - diamonds)
    decision = turn("1H P 1S 3C", hcp, hand)
    assert system.choose_call(decision) == call("3D")
    public = _context_with_public_signals(
        turn("1H P 1S 3C 3D P", 10, (4, 2, 3, 4)), system.modules, system.fallback,
    )
    assert public.auction_strength is AuctionStrength.GAME_FORCING


@pytest.mark.parametrize(("auction", "expected"), [
    ("1H P 1S 4D", "5C"),
    ("1H P 1S 5D", "6C"),
])
def test_new_suit_at_higher_levels_is_game_forcing(system, auction, expected):
    assert system.choose_call(turn(auction, 17, (2, 5, 2, 4))) == call(expected)


def test_three_level_interference_does_not_create_four_level_new_suit(system):
    evaluate = Mock(return_value=call("P"))
    decision = turn("1C P 1H 3S", 17, (2, 2, 4, 5), ("A", "", "", ""))
    assert system.choose_call(replace(decision, simulation_evaluator=evaluate)) is PassCall.PASS
    assert set(evaluate.call_args.args[0]) == {call("P"), call("3NT")}


def test_opening_rebid_and_blocked_rebid_candidates(system):
    evaluate = Mock(return_value=call("3H"))
    hand = turn("1H P 1S 3C", 13, (2, 6, 2, 3), ("", "", "", "A"))
    assert system.choose_call(replace(hand, simulation_evaluator=evaluate)) == call("3H")
    assert set(evaluate.call_args.args[0]) == {call("3H"), call("3NT"), call("4H")}

    evaluate = Mock(return_value=call("5C"))
    hand = turn("1C P 1H 3S", 12, (2, 2, 3, 6), ("A", "", "", ""))
    assert system.choose_call(replace(hand, simulation_evaluator=evaluate)) == call("5C")
    assert set(evaluate.call_args.args[0]) == {call("P"), call("3NT"), call("5C")}

    evaluate = Mock(return_value=call("5C"))
    hand = turn("1C P 1H 3S", 12, (2, 2, 3, 6))
    assert system.choose_call(replace(hand, simulation_evaluator=evaluate)) == call("5C")
    assert set(evaluate.call_args.args[0]) == {call("P"), call("5C")}


def test_three_notrump_requires_stopper_and_high_interference_has_no_nt(system):
    evaluate = Mock(return_value=call("3NT"))
    hand = turn("1H P 1S 3C", 12, (2, 5, 3, 3), ("", "", "", "A"))
    assert system.choose_call(replace(hand, simulation_evaluator=evaluate)) == call("3NT")
    assert set(evaluate.call_args.args[0]) == {call("P"), call("3NT")}
    assert system.choose_call(turn("1H P 1S 3C", 12, (2, 5, 3, 3))) is PassCall.PASS

    evaluate = Mock(return_value=call("P"))
    hand = turn("1H P 1S 4C", 12, (2, 6, 3, 2), ("", "", "", "A"))
    assert system.choose_call(replace(hand, simulation_evaluator=evaluate)) is PassCall.PASS
    assert call("3NT") not in evaluate.call_args.args[0]


def test_takeout_response_uses_lengths_and_stopper(system):
    evaluate = Mock(return_value=call("3NT"))
    decision = turn("1H P 1S 3C X P", 9, (5, 4, 3, 1), ("", "", "", "A"))
    assert system.choose_call(replace(decision, simulation_evaluator=evaluate)) == call("3NT")
    candidates = set(evaluate.call_args.args[0])
    assert candidates == {call("P"), call("3S"), call("4S"), call("3NT"), call("3H"), call("4H")}

    evaluate = Mock(return_value=call("P"))
    decision = turn("1H P 1S 3C X P", 9, (4, 3, 4, 2))
    assert system.choose_call(replace(decision, simulation_evaluator=evaluate)) is PassCall.PASS
    assert set(evaluate.call_args.args[0]) == {call("P"), call("3D"), call("5D")}


def test_takeout_double_announces_its_shape(system):
    reply = turn("1H P 1S 3C X P", 9, (5, 2, 4, 2))
    state = _context_with_public_signals(reply, system.modules, system.fallback)
    assert state.partner_hcp_range[0] >= 15
    assert state.fit_states[call("1S").denomination].partner_length.minimum == 3
    assert state.fit_states[call("1S").denomination].partner_length.maximum == 3
    assert state.fit_states[call("1D").denomination].partner_length.minimum >= 3
    assert state.fit_states[call("1C").denomination].partner_length.maximum <= 2


def test_invitation_uses_limited_module_and_new_suits_force(system):
    reply = turn("1H P 1S 3C 3H P", 10, (4, 2, 3, 4))
    state = _context_with_public_signals(reply, system.modules, system.fallback)
    assert state.invitation
    assert state.partner_hcp_range == (14, 17)
    evaluate = Mock(return_value=call("P"))
    assert system.choose_call(replace(reply, opposite_hcp_simulation_evaluator=evaluate)) is PassCall.PASS
    assert evaluate.call_args.args[1] == (14, 17)

    continuation = turn("1H P 1S 3C 3H P 3S P", 15, (2, 6, 2, 3))
    state = _context_with_public_signals(continuation, system.modules, system.fallback)
    assert state.auction_strength is AuctionStrength.GAME_FORCING
    gf_module = next(module for module in system.modules if module.module_id == "jump-to-game-in-GF")
    assert gf_module.choose(state) is not None


def test_simulations_keep_the_actual_interference():
    decision = turn("1H P 1S 3C X P", 9, (5, 4, 3, 1))
    assert _simulation_unconstrained_entries(decision.auction, decision.seat) == ()
    outside_scope = turn("1C P 1H 3C", 9, (3, 4, 3, 3))
    assert _simulation_unconstrained_entries(outside_scope.auction, outside_scope.seat) == (1, 3)


def test_dealer_respects_takeout_priority(system):
    module = next(module for module in system.modules if module.module_id == "high-level-interference")
    decision = turn("1D P 1S 3C", 21, (3, 4, 5, 1), ("QJ", "KQJ", "AKJ", "A"))
    assert system.choose_call(decision) is DoubleCall.DOUBLE
    for action, possible in ((call("X"), True), (call("3H"), False), (call("3NT"), False)):
        condition = module.dealer_call_condition(decision, action)
        assert condition.selects_call
        with TemporaryDirectory() as directory:
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions, generate=1000,
            ).replace("vulnerable none", "vulnerable none\npredeal north SQJ2, HKQJ2, DAKJ32, CA")
            path = Path(directory) / "high-interference.dealer"
            path.write_text(script, encoding="utf-8")
            if possible:
                assert len(tuple(DealerProvider().generate(path, seed=3))) == 1
            else:
                with pytest.raises(NoDealsGeneratedError):
                    tuple(DealerProvider().generate(path, seed=3))


def test_blocked_minor_rebid_is_an_invitation_when_below_game(system):
    evaluate = Mock(return_value=call("4D"))
    decision = turn("1D P 1S 4C", 12, (2, 2, 6, 3))
    assert system.choose_call(replace(decision, simulation_evaluator=evaluate)) == call("4D")
    assert set(evaluate.call_args.args[0]) == {call("P"), call("4D"), call("5D")}
    reply = turn("1D P 1S 4C 4D P", 9, (4, 3, 3, 3))
    state = _context_with_public_signals(reply, system.modules, system.fallback)
    assert state.invitation
    assert state.partner_hcp_range == (14, 17)


@pytest.mark.parametrize(
    "extra",
    [
        'index_exact_auctions = true\nrules = [{ id = "r", call = "PASS", when = {} }]',
        'rules = [{ id = "r", call = "PASS", require_configured_simulation = true, when = {} }]',
        'public_signals = [{ after_opening_calls = [], call = "PASS", min_hcp = 1, dealer_excludes = [{}] }]',
        'rules = [{ id = "r", call = "PASS", when = { min_top_three_honors = 2 } }]',
        'rules = [{ id = "r", call = "PASS", when = { suit = "hearts", min_top_three_honors = 4 } }]',
        'rules = [{ id = "r", call = "PASS", when = { additional_stopper_suits = ["hearts"] } }]',
        'public_signals = [{ after_opening_calls = [], call = "PASS", denies_all_stoppers = true }]',
        'public_signals = [{ after_opening_calls = [], call = "PASS", selects_call = "yes" }]',
        'public_signals = [{ after_opening_calls = [], call = "PASS", min_hcp = 1, selects_call = true, dealer_constraint_only = true }]',
    ],
)
def test_module_rejects_invalid_declarative_options(tmp_path, extra):
    module = tmp_path / "invalid.toml"
    module.write_text(
        'schema_version = 1\nkind = "module"\nid = "invalid"\nversion = "1.0.0"\nname = "Invalid"\n'
        + extra,
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_module(module)
