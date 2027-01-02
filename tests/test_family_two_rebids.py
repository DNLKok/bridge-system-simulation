from dataclasses import replace
from pathlib import Path
import tomllib
from unittest.mock import Mock

import pytest

from bridge_sim.auction import _legal_calls, _simulation_unconstrained_entries
from bridge_sim.deals import Vulnerability
from bridge_sim.family_two_rebids import family_two_module
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStrength, CompositeBiddingSystem, DecisionContext, PublicFitState,
    _context_with_public_signals, load_module, load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "systems" / "modules"
FAMILY_TWO_CONFIG = tomllib.loads((MODULES / "family-two-rebids.toml").read_text())["family_two_rebids"]


def call(text):
    if text == "PASS":
        return PassCall.PASS
    if text == "X":
        return DoubleCall.DOUBLE
    return Bid(int(text[0]), Denomination(text[1:]))


def context(text, hcp=13, shape=(2, 5, 3, 3), dealer=Seat.NORTH, **kwargs):
    entries = []
    seat = dealer
    standing = bidder = None
    multiplier = 1
    for token in text.split():
        value = call(token)
        entries.append(AuctionEntry(seat, value))
        if isinstance(value, Bid):
            standing, bidder, multiplier = value, seat, 1
        elif value is DoubleCall.DOUBLE:
            multiplier = 2
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(hcp, shape), auction=tuple(entries), seat=seat, dealer=dealer,
        vulnerability=Vulnerability.NONE, legal_calls=_legal_calls(standing, bidder, multiplier, seat),
        **kwargs,
    )


@pytest.fixture(scope="module")
def module():
    return load_module(MODULES / "family-two-rebids.toml")


@pytest.fixture(scope="module")
def system(module):
    return CompositeBiddingSystem(
        "test", "1.0", "test",
        (module, load_module(MODULES / "responding-after-1M-overcall.toml"),
         load_module(MODULES / "responding-after-1m-1M-overcall.toml")),
        PassCall.PASS,
    )


@pytest.mark.parametrize(
    "auction,hcp,shape,expected",
    [
        ("1H 2C X PASS", 12, (4, 5, 4, 0), ("PASS", "2D", "2S")),
        ("1H 2C X PASS", 13, (4, 5, 4, 0), ("PASS", "2D", "2S", "3S")),
        ("1H 2C X PASS", 15, (4, 5, 4, 0), ("PASS", "2D", "2S", "3S")),
        ("1H 2C X PASS", 16, (4, 5, 4, 0), ("PASS", "2D", "2S", "3D")),
        ("1S 2H X PASS", 11, (5, 0, 4, 4), ("PASS", "3C", "3D")),
        ("1C 1H X PASS", 15, (4, 1, 4, 4), ("PASS", "2D", "1S", "3S")),
        ("1H 2D X PASS", 12, (3, 5, 3, 2), ("PASS", "2H")),
        ("1S 2C X PASS", 12, (6, 3, 2, 2), ("PASS", "2S")),
    ],
)
def test_candidate_sets_include_only_natural_calls_and_correct_jump_ranges(system, auction, hcp, shape, expected):
    evaluate = Mock(side_effect=lambda candidates: candidates[-1])
    system.choose_call(context(auction, hcp, shape, simulation_evaluator=evaluate))
    assert evaluate.call_args.args[0] == tuple(map(call, expected))


def test_pass_conversion_is_available_even_if_double_is_one_round_forcing(system):
    evaluate = Mock(return_value=PassCall.PASS)
    turn = context("1C 1H X PASS", 14, (4, 4, 3, 2), simulation_evaluator=evaluate)
    assert system.choose_call(turn) is PassCall.PASS
    assert PassCall.PASS in evaluate.call_args.args[0]


@pytest.mark.parametrize(
    "auction,promised",
    [
        ("1H 2C X PASS", "S"), ("1H 2D X PASS", "S"),
        ("1S 2C X PASS", "H"), ("1S 2D X PASS", "H"),
        ("1S 2H X PASS", "CD"), ("1C 1H X PASS", "S"),
        ("1D 1S X PASS", "H"),
    ],
)
def test_public_double_promises_are_available_to_opener(system, auction, promised):
    state = _context_with_public_signals(context(auction), system.modules, system.fallback)
    for suit in promised:
        assert state.fit_states[Denomination(suit)].partner_length.minimum >= 4


def test_jump_public_signals_distinguish_invitation_and_game_force(system):
    invite = context("1H 2C X PASS 3S PASS")
    state = _context_with_public_signals(invite, system.modules, system.fallback)
    assert state.invitation
    assert state.has_tag(Seat.NORTH, "limited_hand")
    assert state.fit_states[Denomination.SPADES].public is PublicFitState.FIT_ESTABLISHED
    assert state.partner_hcp_range == (13, 15)
    forcing = context("1H 2C X PASS 3D PASS")
    state = _context_with_public_signals(forcing, system.modules, system.fallback)
    assert state.auction_strength is AuctionStrength.GAME_FORCING
    assert not state.invitation
    assert state.partner_hcp_range == (16, 37)

    simple = context("1H 2C X PASS 2S PASS")
    state = _context_with_public_signals(simple, system.modules, system.fallback)
    assert state.fit_states[Denomination.SPADES].public is PublicFitState.FIT_ESTABLISHED


def test_jump_overcall_double_does_not_invent_a_promised_suit(system):
    state = _context_with_public_signals(context("1C 2D X PASS"), system.modules, system.fallback)
    assert state.partner_hcp_range[0] == 10
    for suit in (Denomination.HEARTS, Denomination.SPADES):
        assert state.fit_states[suit].partner_length.minimum == 0


@pytest.mark.parametrize(
    "opening,overcall,minimum,promised",
    [(route["opening"], route["overcall"], route["responder_minimum_hcp"], route["promised_suits"])
     for route in FAMILY_TWO_CONFIG["routes"]],
)
def test_routes_preserve_opponent_calls_and_are_active_in_any_seat(module, opening, overcall, minimum, promised):
    turn = context(f"PASS {opening} {overcall} X PASS", dealer=Seat.WEST)
    assert _simulation_unconstrained_entries(turn.auction, turn.seat, CompositeBiddingSystem(
        "test", "1", "test", (module,), PassCall.PASS,
    )) == ()
    decision = module.choose(replace(turn, simulation_evaluator=lambda candidates: candidates[0]))
    assert decision is not None
    assert decision.call is PassCall.PASS


def test_family_two_legacy_table_threshold_controls_candidates_and_public_signals(tmp_path):
    source = (MODULES / "family-two-rebids.toml").read_text().split(
        "\n[family_two_rebids.continuation]", 1,
    )[0]
    path = tmp_path / "family-two.toml"
    path.write_text(source.replace("invitation_min_combined_hcp = 21", "invitation_min_combined_hcp = 22"))
    configured = load_module(path)
    turn = context("1H 2C X PASS", 13, (4, 5, 4, 0), simulation_evaluator=lambda calls: calls[0])
    rule = next(rule for rule in configured.rules if rule.rule_id == "negative-double-1H-2C")
    assert call("3S") not in rule._simulation_candidates(turn)
    signal = next(
        signal for signal in configured.public_signals
        if signal.opening_call == call("1H")
        and signal.after_opening_calls == (call("2C"), DoubleCall.DOUBLE, PassCall.PASS)
        and signal.call == call("3S")
    )
    assert signal.min_hcp == 14


def test_family_two_toml_continuation_controls_candidates_public_signals_and_dealer(tmp_path):
    source = (MODULES / "family-two-rebids.toml").read_text()
    path = tmp_path / "continuation.toml"
    path.write_text(
        source.replace('["pass", "cheapest", "jump"]', '["jump", "cheapest", "pass"]')
        .replace("jump_level = 3", "jump_level = 4")
        .replace("fallback_to_opening_suit = true", "fallback_to_opening_suit = false")
        .replace("establishes_invitation = true", "establishes_invitation = false")
    )
    configured = load_module(path)
    rule = next(rule for rule in configured.rules if rule.rule_id == "negative-double-1H-2C")
    turn = context("1H 2C X PASS", 13, (4, 5, 4, 0))
    assert rule._simulation_candidates(turn) == tuple(map(call, ("4S", "2D", "2S", "PASS")))
    assert rule._simulation_candidates(context("1H 2C X PASS", 13)) == (PassCall.PASS,)
    assert rule.dealer_call_condition(turn, call("2H")).expressions == ("(hearts(north) >= 6)",)
    assert rule.dealer_call_condition(turn, call("4S")).selects_call
    assert not rule.dealer_call_condition(turn, call("3S")).selects_call
    signal = next(
        signal for signal in configured.public_signals
        if signal.opening_call == call("1H") and signal.call == call("4S")
        and signal.after_opening_calls == (call("2C"), DoubleCall.DOUBLE, PassCall.PASS)
    )
    assert (signal.min_hcp, signal.max_hcp) == (13, 15)
    assert not signal.establishes_invitation


def test_family_two_toml_route_controls_strength_and_jump(tmp_path):
    source = (MODULES / "family-two-rebids.toml").read_text()
    start = source.index('opening = "1H", overcall = "2C"')
    threshold = source.index("responder_minimum_hcp = 8", start)
    edited = source[:threshold] + source[threshold:].replace(
        "responder_minimum_hcp = 8", "responder_minimum_hcp = 9", 1,
    )
    path = tmp_path / "family-two.toml"
    path.write_text(edited)
    configured = load_module(path)
    turn = context("1H 2C X PASS", 12, (4, 5, 4, 0), simulation_evaluator=lambda calls: calls[0])
    rule = next(rule for rule in configured.rules if rule.rule_id == "negative-double-1H-2C")
    assert call("3S") in rule._simulation_candidates(turn)
    double = next(
        signal for signal in configured.public_signals
        if signal.opening_call == call("1H")
        and signal.after_opening_calls == (call("2C"),)
        and signal.call is DoubleCall.DOUBLE
    )
    assert double.min_hcp == 9


def test_family_two_invalid_thresholds_are_rejected():
    config = tomllib.loads((MODULES / "family-two-rebids.toml").read_text())["family_two_rebids"]
    config["invitation_min_combined_hcp"] = 24
    with pytest.raises(ValueError, match="invitation minimum"):
        family_two_module(config)


def test_family_two_promised_suit_requires_a_four_card_double():
    config = tomllib.loads((MODULES / "family-two-rebids.toml").read_text())["family_two_rebids"]
    config["routes"][0]["double_suit_lengths"]["spades"]["min"] = 3
    with pytest.raises(ValueError, match="promised_suits"):
        family_two_module(config)


def test_family_two_legacy_flag_loads_toml(module, tmp_path):
    path = tmp_path / "legacy.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "legacy"\n'
        'version = "1.0.0"\nname = "Legacy"\n'
        'partner_opening_calls = ["1C", "1D", "1H", "1S"]\n'
        'family_two_rebids = true\n'
    )
    legacy = load_module(path)
    assert legacy.rules == module.rules
    assert legacy.public_signals == module.public_signals
    assert legacy.activation_prefixes == module.activation_prefixes
    assert legacy.simulation_preserve_opponents == module.simulation_preserve_opponents


@pytest.mark.parametrize(
    "auction",
    ["1C 1D X PASS", "1D 2C X PASS", "1H 1S X PASS",
     "1H 3C X PASS", "1H PASS 1S 2C", "1H 2C X 3C",
     "1H 2C X 2H", "1H 2C X 2NT"],
)
def test_exceptions_and_competitive_continuations_are_not_claimed(module, auction):
    assert module.choose(context(auction, simulation_evaluator=lambda candidates: candidates[0])) is None


@pytest.mark.parametrize(
    "auction,hcp,shape,expected",
    [
        ("1H 2C X 2D", 13, (4, 5, 4, 0), ("PASS", "2S", "3S")),
        ("1H 2C X 2D", 16, (4, 5, 4, 0), ("PASS", "2S")),
        ("1H 2C X 2S", 14, (1, 5, 4, 3), ("PASS", "3D")),
        ("1H 2C X 3D", 14, (4, 5, 4, 0), ("PASS", "3S")),
        ("1C 1H X 1S", 18, (4, 1, 4, 4), ("PASS", "2D", "3D")),
        ("1H 2C X 7S", 14, (1, 5, 4, 3), ("PASS",)),
    ],
)
def test_fourth_seat_new_suit_candidates(system, auction, hcp, shape, expected):
    evaluate = Mock(side_effect=lambda candidates: candidates[-1])
    system.choose_call(context(auction, hcp, shape, simulation_evaluator=evaluate))
    assert evaluate.call_args.args[0] == tuple(map(call, expected))


def test_fourth_seat_preserves_opponents_and_public_signals(system):
    turn = context("1H 2C X 2D", 13, (4, 5, 4, 0),
                   simulation_evaluator=lambda calls: call("3S"))
    assert _simulation_unconstrained_entries(turn.auction, turn.seat, system) == ()
    assert system.choose_call(turn) == call("3S")
    state = _context_with_public_signals(
        context("1H 2C X 2D 3S PASS"), system.modules, system.fallback,
    )
    assert state.invitation
    assert state.partner_hcp_range == (13, 15)
    assert state.fit_states[Denomination.SPADES].public is PublicFitState.FIT_ESTABLISHED


def test_projection_allows_stronger_than_minimum_responder(system):
    # 13 + the public 8-HCP minimum projects 21, but the actual responder may
    # have 14 HCP (27 combined); the invitation limits opener, not the total.
    turn = context("1H 2C X 2D", 13, (4, 5, 4, 0),
                   simulation_evaluator=lambda candidates: call("3S"))
    assert system.choose_call(turn) == call("3S")
    state = _context_with_public_signals(turn, system.modules, system.fallback)
    assert state.partner_hcp_range == (8, 37)
    assert state.fit_states[Denomination.SPADES].partner_length.minimum == 4
    responder = context("1H 2C", 14, (4, 1, 6, 2))
    assert system.choose_call(responder) is DoubleCall.DOUBLE


def test_all_legal_new_suit_fourth_seat_prefixes(module):
    composite = CompositeBiddingSystem("test", "1", "test", (module,), PassCall.PASS)
    suits = tuple(map(Denomination, "CDHS"))
    for route in FAMILY_TWO_CONFIG["routes"]:
        opening_bid, overcall_bid = call(route["opening"]), call(route["overcall"])
        for suit in suits:
            if suit in (opening_bid.denomination, overcall_bid.denomination):
                continue
            for level in range(1, 8):
                fourth = Bid(level, suit)
                if fourth.order <= overcall_bid.order:
                    continue
                turn = context(f"{opening_bid} {overcall_bid} X {fourth}")

                def evaluate(candidates):
                    for candidate in candidates:
                        assert candidate in turn.legal_calls
                        if isinstance(candidate, Bid):
                            assert candidate.order > fourth.order
                            assert candidate.denomination not in (overcall_bid.denomination, suit)
                    return PassCall.PASS

                assert module.choose(replace(turn, simulation_evaluator=evaluate)).call is PassCall.PASS
                assert _simulation_unconstrained_entries(turn.auction, turn.seat, composite) == ()


def test_toml_loader_constructs_the_module():
    module = load_module(MODULES / "family-two-rebids.toml")
    assert len(module.rules) == len(family_two_module().rules)
    turn = context("1H 2C X 2D", 13, (4, 5, 4, 0),
                   simulation_evaluator=lambda calls: call("2S"))
    assert module.choose(turn).call == call("2S")


def test_fourth_seat_dealer_replay_uses_last_bid_and_only_unbid_suits(module):
    turn = context("1H 2C X 2D")
    condition = module.dealer_call_condition(turn, call("2H"))
    assert condition.selects_call
    assert condition.expressions == ("((hearts(north) >= 6) || (spades(north) <= 3))",)
    assert not module.dealer_call_condition(turn, call("3D")).selects_call
    assert not module.dealer_call_condition(turn, call("2D")).selects_call


def test_fallback_uses_length_before_filtering_illegal_calls(module):
    turn = context("1H 2C X PASS", shape=(3, 5, 4, 1))
    rule = next(rule for rule in module.rules if rule.rule_id == "negative-double-1H-2C")
    assert rule._simulation_candidates(turn) == (PassCall.PASS, call("2D"))
    filtered = replace(turn, legal_calls=turn.legal_calls - {call("2D")})
    assert rule._simulation_candidates(filtered) == (PassCall.PASS,)


def test_opening_fallback_without_other_cheapest_suits_is_unconditional(module):
    turn = context("1S 2C X 7H", shape=(4, 2, 5, 2))
    rule = next(rule for rule in module.rules if rule.rule_id == "negative-double-1S-2C-7H")
    assert rule._simulation_candidates(turn) == (PassCall.PASS, call("7S"))
    assert rule.dealer_call_condition(turn, call("7S")).expressions == ("(1)",)


@pytest.mark.parametrize("fourth", ("PASS", "2D"))
def test_registration_in_existing_system(fourth):
    composed = load_system(ROOT / "systems" / "dutch-doubleton.toml")
    evaluate = Mock(return_value=call("2S"))
    turn = context(f"1H 2C X {fourth}", 13, (4, 5, 4, 0),
                   simulation_evaluator=evaluate)
    assert composed.choose_call(turn) == call("2S")
    expected = ("PASS", "2D", "2S", "3S") if fourth == "PASS" else ("PASS", "2S", "3S")
    assert evaluate.call_args.args[0] == tuple(map(call, expected))
    assert _simulation_unconstrained_entries(turn.auction, turn.seat, composed) == ()
    continuation = context(f"1H 2C X {fourth} 3S PASS")
    state = _context_with_public_signals(continuation, composed.modules, composed.fallback)
    assert state.invitation
    assert state.partner_hcp_range == (13, 15)
    assert state.fit_states[Denomination.SPADES].public is PublicFitState.FIT_ESTABLISHED


@pytest.mark.parametrize(
    "auction,hand,expected",
    [
        ("1C 1D X PASS", (14, (4, 4, 1, 4)), "2H"),
        ("1D 2C X PASS", (12, (4, 4, 4, 1)), "2H"),
        ("1H 1S X PASS", (14, (0, 5, 4, 4)), "2C"),
        ("1H PASS 1S 2C", (14, (3, 5, 4, 1)), "X"),
    ],
)
def test_dedicated_treatments_keep_precedence(module, auction, hand, expected):
    specialized = (
        load_module(MODULES / "support-doubles.toml"),
        load_module(MODULES / "opener-after-1h-spade-double.toml"),
        load_module(MODULES / "responding-after-1C-1D-overcall.toml"),
        load_module(MODULES / "responding-after-1D-2C-overcall.toml"),
    )
    composed = CompositeBiddingSystem("test", "1", "test", (*specialized, module), PassCall.PASS)
    turn = context(auction, *hand, simulation_evaluator=lambda calls: calls[0])
    assert composed.choose_call(turn) == call(expected)
    assert module.choose(turn) is None


def test_dealer_replay_describes_jump_and_fallback_constraints(module, system):
    turn = context("1H 2C X PASS")
    rule = next(rule for rule in module.rules if rule.rule_id == "negative-double-1H-2C")
    invite = rule.dealer_call_condition(turn, call("3S"))
    assert invite.selects_call
    assert invite.expressions == ("(hcp(north) >= 13) && (hcp(north) <= 15) && (spades(north) >= 4)",)
    assert rule.dealer_call_condition(turn, call("3D")).expressions == (
        "(hcp(north) >= 16) && (diamonds(north) >= 4)",
    )
    replay = system.dealer_call_condition(turn, call("3S"))
    assert replay.selects_call
    assert any("hcp(north) >= 13" in expression for expression in replay.expressions)
    assert any("hcp(north) <= 15" in expression for expression in replay.expressions)
    fallback = rule.dealer_call_condition(turn, call("2H"))
    assert fallback.expressions == (
        "((hearts(north) >= 6) || (diamonds(north) <= 3) && (spades(north) <= 3))",
    )
    assert not rule.dealer_call_condition(turn, call("2C")).selects_call
