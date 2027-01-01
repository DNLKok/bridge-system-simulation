"""Opener's competitive actions when responder passes and fourth hand bids a new suit."""

from itertools import combinations

from .model import Bid, Call, DoubleCall, Denomination, PassCall
from .systems import BiddingRule, PublicAuctionSignal, RuleCondition


_SUITS = (
    Denomination.CLUBS, Denomination.DIAMONDS,
    Denomination.HEARTS, Denomination.SPADES,
)
_BALANCED = frozenset({(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)})
_PASS = PassCall.PASS
_DOUBLE = DoubleCall.DOUBLE


def _cheapest(suit: Denomination, after: Bid) -> Bid:
    return next(
        bid for level in range(1, 8)
        if (bid := Bid(level, suit)).order > after.order
    )


def _high_takeout_response_minimum(own: Denomination, suit: Denomination, after: Bid) -> int:
    level = _cheapest(suit, after).level
    major = suit in (Denomination.HEARTS, Denomination.SPADES)
    if level <= 3:
        return 3 if suit is own else 4
    if level == 4:
        return 3 if suit is own and major else 4 if suit is own or major else 5
    return 4 if suit is own and major else 5


def build_rules() -> tuple[list[BiddingRule], list[PublicAuctionSignal], set[tuple[Call, ...]]]:
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    prefixes: set[tuple[Call, ...]] = set()

    for own in _SUITS:
        opening = Bid(1, own)
        direct_calls = (
            _DOUBLE,
            *(Bid(level, suit) for level in range(1, 5) for suit in _SUITS
              if suit is not own and Bid(level, suit).order > opening.order),
        )
        for direct in direct_calls:
            for fourth_suit in _SUITS:
                if fourth_suit is own or (
                    isinstance(direct, Bid) and fourth_suit is direct.denomination
                ):
                    continue
                for level in range(1, 6):
                    fourth = Bid(level, fourth_suit)
                    if fourth.order <= (direct.order if isinstance(direct, Bid) else opening.order):
                        continue
                    prefix = (direct, _PASS, fourth)
                    prefixes.add((opening, *prefix))
                    remaining = tuple(
                        suit for suit in _SUITS
                        if suit not in (own, fourth_suit)
                        and (not isinstance(direct, Bid) or suit is not direct.denomination)
                    )
                    available = (own, *remaining)
                    own_min = 5 if own in (Denomination.HEARTS, Denomination.SPADES) else 6
                    base = dict(opening_call=opening, after_opening_calls=prefix)
                    stem = f"{opening}-{direct}-{fourth}"

                    def add(name: str, call, **conditions) -> None:
                        rules.append(BiddingRule(
                            f"{stem}-{name}", RuleCondition(**base, **conditions), (call,),
                        ))

                    def describe(call, *, after=prefix, fit=None, **attributes) -> None:
                        signals.append(PublicAuctionSignal(
                            after, call, None, fit, None, None, False,
                            opening_call=opening, **attributes,
                        ))

                    own_bid = _cheapest(own, fourth)
                    game_level = 4 if own in (Denomination.HEARTS, Denomination.SPADES) else 5
                    if own_bid.level + 1 <= game_level and own_bid.level + 1 < 4:
                        jump = Bid(own_bid.level + 1, own)
                        add("jump-rebid", jump, min_hcp=16,
                            suit_lengths=((own, 6, None),))
                        describe(jump, min_hcp=16, suit_lengths=((own, 6, None),))
                        jump_response = (*prefix, jump, _PASS)
                        rules.append(BiddingRule(
                            f"{stem}-after-jump-pass",
                            RuleCondition(opening_call=opening, after_opening_calls=jump_response,
                                          max_hcp=5 if jump.level < game_level else None),
                            (_PASS,),
                        ))
                        describe(_PASS, after=jump_response, min_hcp=0)

                    double_lengths = (
                        (fourth_suit, None, 2),
                        *((suit, 3, None) for suit in available),
                    )
                    double_min = 15 if fourth.level >= 3 else 12
                    # Balanced minimum hands act only with a suitable takeout shape.
                    add("balanced-double", _DOUBLE, min_hcp=double_min, max_hcp=14,
                        shapes=_BALANCED, suit_lengths=double_lengths)
                    add("weak-balanced-pass", _PASS, min_hcp=12, max_hcp=14,
                        shapes=_BALANCED)
                    # PASS can also be the system fallback, not just this rule.
                    describe(_PASS, min_hcp=0)

                    ranked = sorted(available, key=lambda suit: _cheapest(suit, fourth).order)
                    if fourth.level >= 4:
                        # At the five level, retain the option to defend.
                        add("takeout-double", _DOUBLE, min_hcp=double_min,
                            suit_lengths=double_lengths)
                        for first, second in combinations(ranked, 2):
                            rules.append(BiddingRule(
                                f"{stem}-two-suits-{first.value}-{second.value}",
                                RuleCondition(**base, min_hcp=12,
                                              suit_lengths=((first, 5, None), (second, 5, None))),
                                (_PASS, _cheapest(first, fourth), _cheapest(second, fourth)),
                                evaluate_calls=True, dealer_constraint_from_when=True,
                            ))
                        for suit in ranked:
                            rules.append(BiddingRule(
                                f"{stem}-six-{suit.value}",
                                RuleCondition(**base, min_hcp=12,
                                              suit_lengths=((suit, 6, None),)),
                                (_PASS, _cheapest(suit, fourth)),
                                evaluate_calls=True, dealer_constraint_from_when=True,
                            ))
                    else:
                        # A cheap new major precedes longer suits at higher levels.
                        one_level = [s for s in remaining if _cheapest(s, fourth).level == 1]
                        for suit in one_level:
                            add(f"one-level-{suit.value}", _cheapest(suit, fourth),
                                min_hcp=12, excluded_shapes=_BALANCED,
                                suit_lengths=((suit, 4, None),))
                        low_suits = [s for s in ranked if _cheapest(s, fourth).level <= 3]
                        for suit in low_suits:
                            if suit in one_level:
                                continue
                            minimum = own_min if suit is own else 4
                            comparisons = tuple(
                                (suit, ">" if ranked.index(other) < ranked.index(suit) else ">=",
                                 other, own_min if other is own else 4, 0)
                                for other in low_suits if other is not suit and other not in one_level
                            )
                            add(f"natural-{suit.value}", _cheapest(suit, fourth),
                                min_hcp=12, excluded_shapes=_BALANCED,
                                suit_lengths=((suit, minimum, None),),
                                suit_length_comparisons=comparisons)

                        if fourth.level == 3:
                            high_suits = [s for s in ranked if _cheapest(s, fourth).level == 4]
                            for length in range(13, 3, -1):
                                for suit in high_suits:
                                    minimum = 6 if suit is own else 4
                                    if length < minimum:
                                        continue
                                    quality = length == minimum
                                    conditions = dict(
                                        min_hcp=12, excluded_shapes=_BALANCED,
                                        suit_lengths=((fourth_suit, None, 2), (suit, length, None)),
                                    )
                                    if quality:
                                        conditions.update(
                                            suit=suit, max_suit_length=length,
                                            min_top_three_honors=2,
                                        )
                                    add(f"high-{suit.value}-{length}", _cheapest(suit, fourth),
                                        **conditions)
                        else:
                            for suit in ranked:
                                minimum = own_min if suit is own else 4
                                add(f"extra-balanced-{suit.value}", _cheapest(suit, fourth),
                                    min_hcp=15, shapes=_BALANCED,
                                    suit_lengths=((suit, minimum, None),))
                        add("takeout-double", _DOUBLE, min_hcp=double_min,
                            suit_lengths=double_lengths)

                    for suit in available:
                        bid = _cheapest(suit, fourth)
                        minimum = (
                            5 if fourth.level >= 4 else
                            6 if bid.level >= 4 and suit is own else
                            own_min if suit is own else 4
                        )
                        describe(
                            bid, min_hcp=12, suit_lengths=((suit, minimum, None),),
                            dealer_constraint_only=bid.level >= 4,
                        )
                    describe(_DOUBLE, min_hcp=double_min, suit_lengths=double_lengths)

                    continuation = (*prefix, _DOUBLE, _PASS)
                    describe(_PASS, after=continuation, min_hcp=0)
                    choices = sorted(
                        available,
                        key=lambda suit: (
                            suit not in (Denomination.HEARTS, Denomination.SPADES),
                            suit is not own,
                        ),
                    )
                    if fourth.level >= 3:
                        requirements = tuple(
                            (suit, _high_takeout_response_minimum(own, suit, fourth), None)
                            for suit in choices
                        )
                        rules.append(BiddingRule(
                            f"{stem}-double-response-pass",
                            RuleCondition(
                                opening_call=opening, after_opening_calls=continuation,
                                suit_lengths=tuple((suit, None, minimum - 1)
                                                   for suit, minimum, _ in requirements),
                            ),
                            (_PASS,),
                        ))
                        rules.append(BiddingRule(
                            f"{stem}-double-response-simulate",
                            RuleCondition(opening_call=opening, after_opening_calls=continuation),
                            (_PASS, *(_cheapest(suit, fourth) for suit in choices)),
                            evaluate_calls=True, evaluate_suit_lengths=requirements,
                        ))
                        response_minimums = {suit: minimum for suit, minimum, _ in requirements}
                    else:
                        rules.append(BiddingRule(
                            f"{stem}-convert-double",
                            RuleCondition(opening_call=opening, after_opening_calls=continuation,
                                          max_hcp=5, suit_lengths=((fourth_suit, 5, None),)),
                            (_PASS,),
                        ))
                        response_minimums = dict.fromkeys(choices, 3)
                    for length in (() if fourth.level >= 3 else (4, 3)):
                        for suit in choices:
                            response = _cheapest(suit, fourth)
                            rules.append(BiddingRule(
                                f"{stem}-double-response-{suit.value}-{length}",
                                RuleCondition(opening_call=opening, after_opening_calls=continuation,
                                              suit_lengths=((suit, length, None),)),
                                (response,),
                            ))
                    for suit in available:
                        response = _cheapest(suit, fourth)
                        describe(response, after=continuation,
                                 suit_lengths=((suit, response_minimums[suit], None),))
                        rules.append(BiddingRule(
                            f"{stem}-after-double-{suit.value}-pass",
                            RuleCondition(opening_call=opening, max_hcp=15,
                                          after_opening_calls=(*continuation, response, _PASS)),
                            (_PASS,),
                        ))
                        describe(_PASS, after=(*continuation, response, _PASS), min_hcp=0)

                    # A passed responder can sign off or raise the suit opener showed.
                    for suit in available:
                        natural = _cheapest(suit, fourth)
                        response_prefix = (*prefix, natural, _PASS)
                        describe(_PASS, after=response_prefix, min_hcp=0)
                        raise_bid = _cheapest(suit, natural)
                        game = 4 if suit in (Denomination.HEARTS, Denomination.SPADES) else 5
                        if natural.level >= game:
                            rules.append(BiddingRule(
                                f"{stem}-natural-{suit.value}-game-pass",
                                RuleCondition(opening_call=opening,
                                              after_opening_calls=response_prefix),
                                (_PASS,),
                            ))
                            continue
                        rules.append(BiddingRule(
                            f"{stem}-raise-{suit.value}",
                            RuleCondition(opening_call=opening, after_opening_calls=response_prefix,
                                          min_hcp=6, suit_lengths=((suit, 4, None),)),
                            (raise_bid,),
                        ))
                        describe(raise_bid, after=response_prefix,
                                 fit=suit, min_hcp=6, suit_lengths=((suit, 4, None),))
                        rules.append(BiddingRule(
                            f"{stem}-natural-{suit.value}-pass",
                            RuleCondition(opening_call=opening, after_opening_calls=response_prefix,
                                          max_hcp=5),
                            (_PASS,),
                        ))

    return rules, signals, prefixes
