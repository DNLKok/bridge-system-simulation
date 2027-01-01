from __future__ import annotations

from itertools import combinations

from .model import Bid, Denomination, DoubleCall, PassCall
from .systems import _parse_public_signals, _parse_rule


_SUITS = ("clubs", "diamonds", "hearts", "spades")
_LETTERS = ("C", "D", "H", "S")
_BALANCED = ["4333", "4432", "5332"]


def build_rules():
    rules = []
    signals = []
    prefixes = set()

    def rule(identifier, when, **action):
        rules.append(_parse_rule({"id": identifier, "when": when, **action}, len(rules), {}))

    def signal(when, call, **meaning):
        signals.extend(_parse_public_signals([{
            "opening_call": when["opening_call"],
            "after_opening_calls": when["after_opening_calls"],
            "call": call,
            **meaning,
        }], {}))

    for own in _LETTERS:
        opening = f"1{own}"
        doubled = {"opening_call": opening, "after_opening_calls": ["PASS", "1NT", "DOUBLE"]}
        prefixes.add((Bid(1, Denomination(own)), PassCall.PASS,
                      Bid(1, Denomination.NOTRUMP), DoubleCall.DOUBLE))

        # A redouble asks for a suit only when the runout cannot get stuck in spades.
        for strong in (True, False):
            for others in (*combinations(_SUITS[:3], 2), None):
                when = dict(doubled)
                when.update({"min_hcp": 18} if strong else {"max_hcp": 17})
                if others is not None:
                    when["suit_lengths"] = {suit: {"min": 3} for suit in (*others, "spades")}
                candidates = ["PASS", *(f"2{suit}" for suit in _LETTERS)]
                if strong:
                    candidates += ["3NT", "5C", "5D", "4H", "4S"]
                action = {
                    "evaluate_calls": candidates,
                    "evaluate_suit_lengths": {suit: {"min": 4} for suit in _SUITS},
                    "dealer_constraint_from_when": True,
                }
                if others is not None:
                    action["simulated_call_map"] = {f"2{suit}": "REDOUBLE" for suit in _LETTERS}
                rule(f"{opening}-doubled-{strong}-{others}", when, **action)

        for index, suit in enumerate(_SUITS):
            call = f"2{_LETTERS[index]}"
            after = ["PASS", "1NT", "DOUBLE", "REDOUBLE", "PASS"]
            comparisons = [
                {"suit": suit, "comparison": ">" if earlier < index else ">=",
                 "other_suit": other}
                for earlier, other in enumerate(_SUITS) if earlier != index
            ]
            when = {"opening_call": opening, "after_opening_calls": after,
                    "suit_length_comparisons": comparisons}
            rule(f"{opening}-sos-{call}", when, call=call)
            if index < 3:
                prefix = [*after, call, "PASS"]
                reject = {"opening_call": opening, "after_opening_calls": prefix,
                          "suit_lengths": {suit: {"max": 2}}}
                next_call = f"2{_LETTERS[index + 1]}"
                rule(f"{opening}-sos-reject-{call}", reject, call=next_call)
                final = {"opening_call": opening,
                         "after_opening_calls": [*prefix, next_call, "PASS"]}
                rule(f"{opening}-sos-final-{call}", final,
                     evaluate_expected_fit=["PASS", *(f"2{x}" for x in _LETTERS[index + 2:])])
            accept = {"opening_call": opening,
                      "after_opening_calls": [*after, call, "PASS"]}
            rule(f"{opening}-sos-accept-{call}", accept, call="PASS")

        for enemy_index, enemy in enumerate(_LETTERS):
            if enemy == own:
                continue
            enemy_name = _SUITS[enemy_index]
            for level in range(2, 8):
                overcall = f"{level}{enemy}"
                when = {"opening_call": opening, "after_opening_calls": ["PASS", "1NT", overcall]}
                prefixes.add((Bid(1, Denomination(own)), PassCall.PASS,
                              Bid(1, Denomination.NOTRUMP), Bid(level, Denomination(enemy))))
                cue = f"{level + 1}{enemy}" if level < 7 else None
                if level <= 3:
                    stopped = {**when, "min_hcp": 18, "stopper_suit": enemy_name, "has_stopper": True}
                    unstopped = {**when, "min_hcp": 18, "stopper_suit": enemy_name, "has_stopper": False}
                    rule(f"{opening}-{overcall}-strong-stopped", stopped, call="3NT")
                    rule(f"{opening}-{overcall}-strong-cue", unstopped, call=cue)
                    signal(when, cue, min_hcp=18, establishes_game_force=True,
                           establishes_one_round_force=level == 3 and enemy in ("H", "S"))
                    if level == 3 and enemy in ("H", "S"):
                        response = {"opening_call": opening,
                                    "after_opening_calls": [*when["after_opening_calls"], cue, "PASS"]}
                        games = ["5C", "5D", "4S"] if enemy == "H" else ["5C", "5D", "5H"]
                        rule(f"{opening}-{overcall}-advance-cue", response,
                             evaluate_calls=games, require_configured_simulation=True)

                lengths = {suit: {"max": 2} if suit == enemy_name else {"min": 3}
                           for suit in _SUITS}
                takeout = {**when, "min_hcp": 13 if level == 2 else 15,
                           "exclude_shapes": _BALANCED, "suit_lengths": lengths}
                rule(f"{opening}-{overcall}-takeout", takeout, call="DOUBLE")
                if level >= 4:
                    balanced = {**when, "min_hcp": 18, "max_hcp": 19,
                                "shapes": _BALANCED, "suit_lengths": lengths}
                    rule(f"{opening}-{overcall}-balanced-double", balanced, call="DOUBLE")

                    available = []
                    for target in _LETTERS:
                        if target == enemy:
                            continue
                        bid_level = level if _LETTERS.index(target) > enemy_index else level + 1
                        if bid_level <= 7:
                            available.append(f"{bid_level}{target}")
                    if available:
                        for bid in available:
                            suit = _SUITS[_LETTERS.index(bid[-1])]
                            high = {**when, "min_hcp": 14, "exclude_shapes": _BALANCED,
                                    "suit_lengths": {suit: {"min": 5}}}
                            rule(f"{opening}-{overcall}-compare-{bid}", high,
                                 evaluate_calls=["PASS", *available],
                                 evaluate_suit_lengths={suit: {"min": 5} for suit in _SUITS},
                                 dealer_constraint_from_when=True)
                            signal(when, bid, min_hcp=14, suit_lengths={suit: {"min": 5}},
                                   dealer_constraint_only=True)
                    rule(f"{opening}-{overcall}-pass", when, call="PASS")
                else:
                    for target_index, target in enumerate(_LETTERS):
                        if target == enemy:
                            continue
                        bid_level = level if target_index > enemy_index else level + 1
                        if bid_level > 3:
                            continue
                        bid = f"{bid_level}{target}"
                        minimum = 12 if (bid_level, target_index) <= (2, _LETTERS.index(own)) else 15
                        if bid_level == 3:
                            minimum = 15
                        target_name = _SUITS[target_index]
                        length = 6 if target == own else 4
                        natural = {**when, "min_hcp": minimum, "max_hcp": 17,
                                   "exclude_shapes": _BALANCED,
                                   "suit_lengths": {target_name: {"min": length}}}
                        rule(f"{opening}-{overcall}-{bid}", natural, call=bid)
                        signal(when, bid, min_hcp=minimum, max_hcp=17,
                               suit_lengths={target_name: {"min": length}},
                               add_tags=["limited_hand"], dealer_constraint_only=True)
                    rule(f"{opening}-{overcall}-pass", when, call="PASS")

                # Responder may defend, compete, or bid game after the takeout double.
                after_double = [*when["after_opening_calls"], "DOUBLE", "PASS"]
                advance = {"opening_call": opening, "after_opening_calls": after_double}
                candidates = ["PASS"]
                bounds = {}
                for target_index, target in enumerate(_LETTERS):
                    if target == enemy:
                        continue
                    cheapest = level if target_index > enemy_index else level + 1
                    game = 4 if target in ("H", "S") else 5
                    if cheapest <= 7:
                        natural_call = f"{cheapest}{target}"
                        candidates.append(natural_call)
                        length = 5 if own == "C" and target == own else 3 if target == own else 4
                        signal(advance, natural_call,
                               suit_lengths={_SUITS[target_index]: {"min": length}},
                               dealer_constraint_only=True)
                    if game >= cheapest:
                        game_call = f"{game}{target}"
                        candidates.append(game_call)
                        if game_call != f"{cheapest}{target}":
                            length = 5 if own == "C" and target == own else 3 if target == own else 4
                            signal(advance, game_call,
                                   suit_lengths={_SUITS[target_index]: {"min": length}},
                                   dealer_constraint_only=True)
                    bounds[_SUITS[target_index]] = {"min": 5 if own == "C" and target == own else
                                                     3 if target == own else 4}
                candidates = list(dict.fromkeys(candidates))
                if level <= 3:
                    stopped = {**advance, "stopper_suit": enemy_name, "has_stopper": True}
                    rule(f"{opening}-{overcall}-advance-stopped", stopped,
                         evaluate_calls=[*candidates, "3NT"], evaluate_suit_lengths=bounds)
                rule(f"{opening}-{overcall}-advance", advance,
                     evaluate_calls=candidates, evaluate_suit_lengths=bounds)

    return rules, signals, prefixes
