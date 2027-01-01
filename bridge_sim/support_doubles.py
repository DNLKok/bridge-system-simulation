"""Support-double auction rules and simulated responder continuations."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from .model import Bid, Call, Denomination, DoubleCall, PassCall, RedoubleCall
from .systems import (
    AuctionStrength,
    BiddingRule,
    DealerCallCondition,
    DecisionContext,
    PublicAuctionSignal,
    RuleCondition,
    _has_stopper,
)


_SUITS = (Denomination.SPADES, Denomination.HEARTS, Denomination.DIAMONDS, Denomination.CLUBS)
_P = PassCall.PASS
_X = DoubleCall.DOUBLE
_XX = RedoubleCall.REDOUBLE
_BALANCED = frozenset({(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)})
_FIVE_CARD_REBID_EXTRAS = frozenset({(5, 4, 2, 2), (5, 4, 3, 1)})


def _bid(level: int, suit: Denomination) -> Bid:
    return Bid(level, suit)


def _auctions():
    for opening_suit in (Denomination.CLUBS, Denomination.DIAMONDS, Denomination.HEARTS):
        opening = _bid(1, opening_suit)
        for major in (Denomination.HEARTS, Denomination.SPADES):
            response = _bid(1, major)
            if response.order <= opening.order:
                continue
            left_calls: list[Call] = [_P, _X]
            left_calls.extend(
                _bid(1, suit) for suit in _SUITS
                if opening.order < _bid(1, suit).order < response.order
            )
            for left in left_calls:
                for right in (_X, *(
                    _bid(level, suit)
                    for level in (1, 2)
                    for suit in (*reversed(_SUITS), Denomination.NOTRUMP)
                    if response.order < _bid(level, suit).order < _bid(2, major).order
                )):
                    yield opening, left, response, right, major
        if opening_suit in (Denomination.CLUBS, Denomination.DIAMONDS):
            for overcall, major in (
                (_bid(1, Denomination.HEARTS), Denomination.SPADES),
                (_bid(1, Denomination.SPADES), Denomination.HEARTS),
            ):
                for level in (1, 2):
                    for suit in (*reversed(_SUITS), Denomination.NOTRUMP):
                        right = _bid(level, suit)
                        if overcall.order < right.order < _bid(2, major).order:
                            yield opening, overcall, _X, right, major


@lru_cache(maxsize=1)
def support_auction_prefixes() -> frozenset[tuple[Call, ...]]:
    return frozenset((opening, left, response, right) for opening, left, response, right, _ in _auctions())


def _signal(opening: Bid, prefix: tuple[Call, ...], call: Call, **kwargs) -> PublicAuctionSignal:
    return PublicAuctionSignal(
        after_opening_calls=prefix, call=call, call_above=None,
        establishes_fit=kwargs.pop("establishes_fit", None),
        rejects_fit=None, sets_auction_strength=kwargs.pop("sets_auction_strength", None),
        establishes_invitation=kwargs.pop("establishes_invitation", False),
        opening_call=opening, **kwargs,
    )


def _opponent_suits(left: Call, right: Call) -> tuple[Denomination, ...]:
    return tuple(dict.fromkeys(
        bid.denomination for bid in (left, right)
        if isinstance(bid, Bid) and bid.denomination is not Denomination.NOTRUMP
    ))


def _cue(opening: Bid, major: Denomination, left: Call, right: Call) -> Bid | None:
    standing = right if isinstance(right, Bid) else _bid(1, major)
    if not isinstance(standing, Bid):
        raise RuntimeError("A support-double auction must have a standing bid.")
    suits = _opponent_suits(left, right)
    candidates = [
        _bid(level, suit) for level in range(1, 5) for suit in suits
        if suit is not major
        and _bid(level, suit).order > standing.order
    ]
    if candidates:
        return min(candidates, key=lambda bid: bid.order)
    if suits:
        return None
    if right is _X and opening.denomination in (Denomination.CLUBS, Denomination.DIAMONDS):
        return _bid(2, Denomination.SPADES) if major is Denomination.HEARTS else _bid(3, Denomination.HEARTS)
    return None


def build_rules() -> tuple[list[BiddingRule], list[PublicAuctionSignal]]:
    rules: list[BiddingRule] = []
    signals: list[PublicAuctionSignal] = []
    for opening_suit in (Denomination.CLUBS, Denomination.DIAMONDS):
        opening = _bid(1, opening_suit)
        for overcall_suit, shown_suit, maximum in (
            (Denomination.HEARTS, Denomination.SPADES, 4),
            (Denomination.SPADES, Denomination.HEARTS, 6),
        ):
            signals.append(_signal(
                opening, (_bid(1, overcall_suit),), _X,
                suit_lengths=((shown_suit, 4, maximum),), length_on_non_bid=True,
            ))
    for index, (opening, left, response, right, major) in enumerate(_auctions()):
        prefix = (left, response, right)
        support = _XX if right is _X else _X
        three = ((major, 3, 3),)
        four = ((major, 4, None),)
        short = ((major, None, 2),)
        rule_prefix = f"support-{index}"

        def fixed(name: str, action: Call, condition: RuleCondition) -> None:
            rules.append(BiddingRule(f"{rule_prefix}-{name}", condition, (action,)))

        fixed("three", support, RuleCondition(
            opening_call=opening, after_opening_calls=prefix, suit_lengths=three,
        ))
        signals.append(_signal(opening, prefix, support, suit_lengths=three, length_on_non_bid=True))
        for level, minimum, maximum in ((2, None, 14), (3, 15, 17), (4, 18, None)):
            action = _bid(level, major)
            fixed(f"raise-{level}", action, RuleCondition(
                opening_call=opening, after_opening_calls=prefix, suit_lengths=four,
                min_hcp=minimum, max_hcp=maximum,
            ))
            signals.append(_signal(
                opening, prefix, action, suit_lengths=four, min_hcp=minimum, max_hcp=maximum,
                establishes_fit=major,
                establishes_invitation=level == 3,
                add_tags=frozenset({"limited_hand"}) if level < 4 else frozenset(),
            ))

        standing = right if isinstance(right, Bid) else response
        assert isinstance(standing, Bid)
        opponents = _opponent_suits(left, right)
        long_opening = (*short, (opening.denomination, 6, None))
        strong_notrump = RuleCondition(
            opening_call=opening, after_opening_calls=prefix, min_hcp=18,
            suit_lengths=long_opening,
            stopper_suit=opponents[0] if opponents else None,
            has_stopper=True if opponents else None,
            additional_stopper_suits=opponents[1:],
        )
        fixed("strong-long-notrump", _bid(3, Denomination.NOTRUMP), strong_notrump)
        signals.append(_signal(
            opening, prefix, _bid(3, Denomination.NOTRUMP), min_hcp=18,
            suit_lengths=long_opening, stopper_suits=opponents,
            sets_auction_strength=AuctionStrength.GAME_FORCING,
        ))
        nt = next(
            _bid(level, Denomination.NOTRUMP) for level in (1, 2)
            if _bid(level, Denomination.NOTRUMP).order > standing.order
        )
        fixed("notrump", nt, RuleCondition(
            opening_call=opening, after_opening_calls=prefix, suit_lengths=short,
            min_hcp=18, max_hcp=19, shapes=_BALANCED,
            stopper_suit=opponents[0] if opponents else None,
            has_stopper=True if opponents else None,
            additional_stopper_suits=opponents[1:],
        ))
        spade = _bid(1, Denomination.SPADES)
        if major is Denomination.HEARTS and spade.order > standing.order:
            fixed("spades", spade, RuleCondition(
                opening_call=opening, after_opening_calls=prefix,
                max_hcp=17, suit_lengths=(*short, (Denomination.SPADES, 4, None)),
                excluded_shapes=_BALANCED,
            ))
            fixed("spades-with-extras", spade, RuleCondition(
                opening_call=opening, after_opening_calls=prefix, min_hcp=18,
                suit_lengths=(*short, (Denomination.SPADES, 4, None),
                              (opening.denomination, None, 5)),
                excluded_shapes=_BALANCED,
            ))
        for suit in reversed(_SUITS):
            if suit in (opening.denomination, major, *opponents):
                continue
            action = _bid(2, suit)
            reverse = suit.value in ("D", "H", "S") and action.order > _bid(2, opening.denomination).order
            lengths = (*short, (suit, 4, None), *(((opening.denomination, 5, None),) if reverse else ()))
            if action.order > standing.order:
                fixed(f"new-{suit.value}", action, RuleCondition(
                    opening_call=opening, after_opening_calls=prefix,
                    suit_lengths=lengths, min_hcp=16 if reverse else None,
                    max_hcp=17 if not reverse else None, excluded_shapes=_BALANCED,
                ))
                if opening.denomination is Denomination.CLUBS and reverse:
                    signals.append(_signal(
                        opening, prefix, action, min_hcp=16, suit_lengths=lengths,
                        dealer_excludes=(strong_notrump,),
                        sets_auction_strength=AuctionStrength.GAME_FORCING,
                    ))
            if not reverse or action.order <= standing.order:
                jump = _bid(3, suit)
                minimum = 16 if reverse else 18
                fixed(f"strong-new-{suit.value}", jump, RuleCondition(
                    opening_call=opening, after_opening_calls=prefix,
                    suit_lengths=lengths, min_hcp=minimum, excluded_shapes=_BALANCED,
                ))
                signals.append(_signal(
                    opening, prefix, jump, min_hcp=minimum, suit_lengths=lengths,
                    dealer_excludes=(strong_notrump,),
                    sets_auction_strength=AuctionStrength.GAME_FORCING,
                ))
        opener_cue = _cue(opening, major, left, right) if opponents else None
        if opener_cue is not None:
            for suit in opponents:
                fixed(f"strong-long-cue-{suit.value}", opener_cue, RuleCondition(
                    opening_call=opening, after_opening_calls=prefix, min_hcp=18,
                    suit_lengths=long_opening, stopper_suit=suit, has_stopper=False,
                ))
            denied_suits = tuple(
                (suit, None, 3) for suit in _SUITS
                if suit not in (opening.denomination, major, *opponents)
            )
            signals.append(_signal(
                opening, prefix, opener_cue, min_hcp=18,
                suit_lengths=(*long_opening, *denied_suits),
                stopper_suits=opponents, denies_all_stoppers=True,
                sets_auction_strength=AuctionStrength.GAME_FORCING,
            ))
        rebid = _bid(2, opening.denomination)
        if rebid.order > standing.order and opening.denomination not in opponents:
            if opening.denomination is not Denomination.HEARTS:
                fixed("five-rebid", rebid, RuleCondition(
                    opening_call=opening, after_opening_calls=prefix,
                    suit_lengths=(*short, (opening.denomination, 5, 5)),
                    excluded_shapes=_BALANCED | _FIVE_CARD_REBID_EXTRAS,
                ))
                fixed("five-rebid-with-extras", rebid, RuleCondition(
                    opening_call=opening, after_opening_calls=prefix, min_hcp=15,
                    suit_lengths=(*short, (opening.denomination, 5, 5)),
                    shapes=_FIVE_CARD_REBID_EXTRAS,
                ))
            fixed("minimum-rebid", rebid, RuleCondition(
                opening_call=opening, after_opening_calls=prefix, max_hcp=14,
                suit_lengths=(*short, (opening.denomination, 6, None)),
                excluded_shapes=_BALANCED,
            ))
            jump = _bid(3, opening.denomination)
            fixed("intermediate-rebid", jump, RuleCondition(
                opening_call=opening, after_opening_calls=prefix, min_hcp=15, max_hcp=17,
                suit_lengths=(*short, (opening.denomination, 6, None)),
                excluded_shapes=_BALANCED,
            ))
            signals.append(_signal(
                opening, prefix, jump, min_hcp=15, max_hcp=17,
                suit_lengths=(*short, (opening.denomination, 6, None)),
                establishes_invitation=opening.denomination is Denomination.HEARTS,
                add_tags=frozenset({"limited_hand"}),
            ))
        fixed("pass", _P, RuleCondition(
            opening_call=opening, after_opening_calls=prefix, suit_lengths=short,
        ))
        signals.append(_signal(
            opening, prefix, _P, suit_lengths=short,
            length_on_non_bid=True, dealer_constraint_only=True,
        ))

        after_support = (*prefix, support, _P)
        rules.append(BiddingRule(
            f"{rule_prefix}-response",
            RuleCondition(opening_call=opening, after_opening_calls=after_support),
            (), support_double_response=True,
        ))
        cue = _cue(opening, major, left, right)
        signals.append(_signal(opening, after_support, _P))
        signals.append(_signal(
            opening, after_support, _bid(2, major), suit_lengths=((major, 4, None),),
        ))
        signals.append(_signal(
            opening, after_support, _bid(3, major), min_hcp=10, max_hcp=11,
            suit_lengths=((major, 5, None),), establishes_fit=major,
            establishes_invitation=True, add_tags=frozenset({"limited_hand"}),
        ))
        signals.append(_signal(
            opening, after_support, _bid(4, major), min_hcp=12,
            suit_lengths=((major, 5, None),), establishes_fit=major,
            sets_auction_strength=AuctionStrength.GAME_FORCING,
        ))
        signals.append(_signal(
            opening, after_support, _bid(2, Denomination.NOTRUMP),
            min_hcp=10, max_hcp=11, establishes_invitation=True,
            balanced=True, stopper_suits=opponents,
            suit_lengths=tuple((suit, 2, 5) for suit in _SUITS),
            add_tags=frozenset({"limited_hand"}),
        ))
        unbalanced_notrump = not opponents and (
            isinstance(right, Bid) and right.denomination is Denomination.NOTRUMP
            or opening.denomination is Denomination.HEARTS
        )
        signals.append(_signal(
            opening, after_support, _bid(3, Denomination.NOTRUMP),
            min_hcp=12, sets_auction_strength=AuctionStrength.GAME_FORCING,
            balanced=not unbalanced_notrump, stopper_suits=opponents,
            suit_lengths=tuple((suit, 2, 5) for suit in _SUITS) if not unbalanced_notrump else (),
        ))
        if cue is not None:
            denied_lengths = [(major, None, 4)]
            if opening.denomination not in opponents:
                denied_lengths.append((
                    opening.denomination, None,
                    4 if opening.denomination is Denomination.CLUBS else 2,
                ))
            signals.append(_signal(
                opening, after_support, cue, min_hcp=12,
                suit_lengths=tuple(denied_lengths),
                stopper_suits=opponents, denies_balanced_stopped=True,
                sets_auction_strength=AuctionStrength.GAME_FORCING,
            ))
        for suit in _SUITS:
            if suit is major or suit in opponents:
                continue
            minimum_length = (
                5 if suit is opening.denomination is Denomination.CLUBS
                else 3 if suit is opening.denomination is Denomination.DIAMONDS
                else None if suit is opening.denomination
                else 5
            )
            if minimum_length is None:
                continue
            for level in (1, 2, 3):
                action = _bid(level, suit)
                if action.order <= standing.order or action == cue:
                    continue
                if suit is opening.denomination and level == 1:
                    continue
                minimum = 6 if suit is opening.denomination and level == 2 else 10 if suit is opening.denomination else 9
                maximum = 9 if suit is opening.denomination and level == 2 else 11
                length = 4 if level == 1 and suit is not opening.denomination else minimum_length
                signals.append(_signal(
                    opening, after_support, action, min_hcp=minimum, max_hcp=maximum,
                    suit_lengths=((suit, length, None),),
                    add_tags=frozenset({"limited_hand"}),
                ))
            if suit is opening.denomination and suit in (Denomination.CLUBS, Denomination.DIAMONDS):
                signals.append(_signal(
                    opening, after_support, _bid(5, suit), min_hcp=12,
                    suit_lengths=((suit, minimum_length, None),),
                    sets_auction_strength=AuctionStrength.GAME_FORCING,
                ))
        for action in (_bid(2, major), _bid(2, opening.denomination)):
            rules.append(BiddingRule(
                f"{rule_prefix}-continuation-{action}",
                RuleCondition(opening_call=opening, after_opening_calls=(*after_support, action, _P)),
                (), pass_blast_invite=True,
            ))
    return rules, signals


def _auction_details(context: DecisionContext) -> tuple[Bid, Call, Call, Denomination]:
    start = next(
        index for index, entry in enumerate(context.auction)
        if entry.call is not _P
    )
    opening, left, response, right = (entry.call for entry in context.auction[start:start + 4])
    if not isinstance(opening, Bid):
        raise RuntimeError("Support-double auction has no opening bid.")
    if isinstance(response, Bid):
        major = response.denomination
    elif response is _X and isinstance(left, Bid):
        major = Denomination.SPADES if left.denomination is Denomination.HEARTS else Denomination.HEARTS
    else:
        raise RuntimeError("Support-double auction has no shown major.")
    return opening, left, right, major


def _stoppers(context: DecisionContext, suits: Sequence[Denomination]) -> bool:
    if not suits:
        return True
    if context.hand.suit_honors is None:
        raise ValueError("Support-double notrump decisions require suit honors.")
    return all(
        _has_stopper(
            context.hand.suit_honors[_SUITS.index(suit)],
            context.hand.shape[_SUITS.index(suit)],
        )
        for suit in suits
    )


def choose_response(context: DecisionContext, rule_id: str) -> Call:
    opening, left, right, major = _auction_details(context)
    opponents = _opponent_suits(left, right)
    cue = _cue(opening, major, left, right)
    hand = context.hand
    lengths = dict(zip(_SUITS, hand.shape, strict=True))
    balanced = hand.canonical_shape in ((4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2))
    stopped = _stoppers(context, opponents)
    notrump_suitable = (balanced and stopped) or (
        not opponents
        and (
            isinstance(right, Bid) and right.denomination is Denomination.NOTRUMP
            or opening.denomination is Denomination.HEARTS
        )
    )

    major_partscore = _bid(2, major)
    partscores: list[Call] = [major_partscore]
    if _P in context.legal_calls:
        partscores.append(_P)
    minor_length = (
        5 if opening.denomination is Denomination.CLUBS
        else 3 if opening.denomination is Denomination.DIAMONDS
        else None
    )
    minor_partscore = None
    if (
        minor_length is not None and opening.denomination not in opponents
        and lengths[opening.denomination] >= minor_length
    ):
        minor_partscore = next((
            _bid(level, opening.denomination) for level in (2, 3)
            if _bid(level, opening.denomination) in context.legal_calls
        ), None)
        if minor_partscore is not None:
            partscores.append(minor_partscore)
    for suit in _SUITS:
        if suit in (opening.denomination, major, *opponents):
            continue
        action = next((
            _bid(level, suit) for level in (1, 2, 3)
            if _bid(level, suit) in context.legal_calls and _bid(level, suit) != cue
        ), None)
        if action is not None and lengths[suit] >= (4 if action.level == 1 else 5):
            partscores.append(action)

    games: list[Call] = [_bid(3, Denomination.NOTRUMP)]
    if lengths[major] >= 5:
        games.insert(0, _bid(4, major))
    if minor_partscore is not None:
        games.append(_bid(5, opening.denomination))
    evaluator = context.preempt_response_evaluator
    if evaluator is None:
        raise RuntimeError(f"Rule {rule_id!r} requires a pass-blast-invite simulation evaluator.")
    game_wins, partscore_wins, best_game, best_partscore = evaluator(
        tuple(partscores), tuple(games), tuple(games), context.partner_hcp_range,
    )
    if best_game not in games or best_partscore not in partscores:
        raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
    if game_wins:
        if best_game != _bid(3, Denomination.NOTRUMP) or notrump_suitable:
            return best_game
        alternatives = tuple(game for game in games if game != best_game)
        if len(alternatives) == 1:
            return alternatives[0]
        if alternatives:
            if context.simulation_evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
            choice = context.simulation_evaluator(alternatives)
            if choice not in alternatives:
                raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
            return choice
        if cue is not None:
            return cue
        return _bid(3, Denomination.NOTRUMP)
    if partscore_wins:
        return best_partscore
    if best_game == _bid(4, major):
        return _bid(3, major)
    if opening.denomination is Denomination.DIAMONDS and minor_partscore is not None:
        return _bid(3, Denomination.DIAMONDS)
    if opening.denomination is Denomination.CLUBS and minor_partscore is not None:
        if balanced and stopped:
            if context.simulation_evaluator is None:
                raise RuntimeError(f"Rule {rule_id!r} requires a simulation evaluator.")
            choices = (_bid(3, Denomination.CLUBS), _bid(2, Denomination.NOTRUMP))
            choice = context.simulation_evaluator(choices)
            if choice not in choices:
                raise RuntimeError(f"Simulation for rule {rule_id!r} returned an unconfigured call.")
            return choice
        return _bid(3, Denomination.CLUBS)
    if balanced and stopped:
        return _bid(2, Denomination.NOTRUMP)
    if lengths[major] >= 5:
        return _bid(3, major)
    return best_partscore


def response_dealer_condition(context: DecisionContext, observed_call: Call) -> DealerCallCondition:
    return DealerCallCondition(selects_call=observed_call is _P)
