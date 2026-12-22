# Dutch Doubleton: candidate system work items

Analysis as of 2026-12-22. Board numbers refer to the
[512-deal report](../reports/dutch-doubleton-512-20261225/20261222_011558_NS-DD_EW-DD.pdf).

## Competitive auctions

1. **Fourth-seat interference — enabled.** The
   [module](../systems/modules/fourth-seat-interference.toml) is included in
   Dutch Doubleton, including fourth-hand takeout doubles.
2. **Responding to partner's suit overcall.** Define raises, new suits, cue-bids
   and notrump responses, including after partner overcalls a preempt. Boards
   11, 15, 34 and 53 are useful examples to investigate.
3. **Responding to partner's takeout double.** Define advancer's actions and
   doubler's rebids. This is separate from responding when our opening is
   doubled.
4. **Opener's rebid after 1m-(1M)-response.** In particular, after responder's
   forcing double, new suit or cue-bid. On board 335, `1C-(1H)-2H` ended in
   2H with a four-card combined heart holding; 2H was a forcing club raise.
5. **Opener's rebid after 1D-(2C).** Apart from the defined 2NT-3D relay,
   continuations were left open.
6. **Later bids after 1C-(1D).** Responder's second round after opener's rebid
   was explicitly deferred; also review the remaining opener continuations.
   Board 93 is a useful example.
7. **Opener after a double of a jump overcall.** In particular, the previously
   deferred `1S-(3D)-X`.
8. **Responses to uncovered overcalls.** Define responses to jump overcalls
   over minor openings, and to the remaining high-level overcalls over majors.
9. **Multi-Landy continuations — partly addressed.** Direct-seat 2M responses
   and overcaller's pass-or-correct continuations after 2D have been defined.
   Review remaining continuations, including fourth-seat 2M responses:
   - Board 75: `(1NT)-2H-(Pass)-3C`; overcaller had diamonds but passed the
     minor-suit enquiry. The direct-seat 3C enquiry and correction are now defined.
   - Board 122: `(1NT)-2D-(Pass)-3H`; overcaller had six spades, yet the
     auction ended in a six-card heart fit. Overcaller's pass-or-correct
     continuations after 2D are now defined.

   See [multi-landy.toml](../systems/modules/multi-landy.toml).
10. **Competition after our 1NT opening or conventional response.** Review
    escapes after a double and interference during Stayman or transfers.
    Board 28 ended in 1NT doubled despite a nine-card heart fit.
11. **Responses to our preemptive openings — addressed.** Both preempt modules
    share [three-level and higher responses](../systems/modules/responding-to-preempts.toml)
    and [weak-two continuations](../systems/modules/responding-to-two-level-preempts.toml),
    including minimum/maximum simulations, the 2NT shortness inquiry and
    interference. Recheck board 14, which previously stopped in 3H despite
    a double-dummy 4H game, in a future report.

## Uncontested and general bidding

12. **Replace the temporary passed-hand 2/1 treatment.** A better continuation
    than the current generic invitation simulation after a passed-hand
    response to 1M was explicitly deferred.
13. **Custom continuations after reverses — partly addressed.** Opener's rebids
    after responder introduces a five-card major at the two level are defined
    in the [reverses module](../systems/modules/reverses.toml). Subsequent
    continuations still need review.
14. **Slam exploration.** Generic slam-interest auctions currently use
    game-forcing logic without generic slam exploration, as documented in the
    [README](../README.md).
15. **Review major-fit discovery and game decisions.** Boards 10, 15 and 184
    show missed game opportunities; boards 11 and 122 show substantial
    undiscovered spade fits. These are investigation candidates, not proof
    that the system should have found the double-dummy result.

## Diagnostics

16. **Record unresolved auctions and warnings per board — deferred.** This report used
    `pass_unresolved_forcing = true`, so some missing forcing continuations
    became passes. No saved warning log or warning annotations were found in
    the PDF; the deals were not regenerated. A future report could distinguish
    explicit passes, fallback passes and overridden forcing passes.

For context, the report records 65 partscores with a double-dummy game
available, 54 contracts outside an available eight-card major fit, and 14 suit
contracts in fits of six cards or fewer. These are useful leads, not
necessarily bidding errors.
