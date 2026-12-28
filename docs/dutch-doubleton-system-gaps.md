# Dutch Doubleton: system gaps and review boards

Updated 2026-12-24. Board numbers below refer to the
[512-deal full DD vs. full DD report](../reports/20261224_NS-DD_EW-DD_512.pdf)
(seed `1798131601`). See also the
[35 unresolved forcing passes](../reports/20261224_NS-DD_EW-DD_512.forcing-passes.txt).
The report predates the new weak-two inquiry sampling cutoff.

## Open issues

### Priority gaps from the report

| Work item | Boards and evidence |
| --- | --- |
| **Later competitive opener turns** | **10:** opener and responder fell back to Pass after `1C-1S` and a fourth-seat `2H` overcall raised to `3H`; their side had 27 HCP and a double-dummy diamond slam. **432:** 18-HCP opener fell back to Pass after `1C-1D-(1S)`. **210:** the weak diamond-raise relay worked as written, but left the 21-HCP opener no route shown to explore game. |
| **Slam exploration** | **101, 115, 132, 332, 373, 413** reached game but were 17 IMPs from double-dummy par. **101** is a clear quiet-auction example: a Schuler-shift auction established spades, then generic GF jumped to `4S`. These are evidence for a slam investigation, not a claim that the grand slams were all biddable. |

### Other items to review

Opener's [passout-seat reopening rules](../systems/modules/opener-reopening.toml)
now cover a direct natural suit overcall through the three-level after a
one-level suit opening and two passes. Fourth-seat interference after a
response remains a separate gap.

- **Other `1D-(2C)` continuations.** Opener's rebids after the negative
  double are defined even if advancer bids or redoubles. Responder can
  continue over a stolen-bid double when the original overcaller passes.
  Reopening after a blocked pass and other fourth-seat interference
  remain open. Rebids after `2M` and `3C` and the `2NT-3D` relay are defined.
- **Opener after takeout doubles of other jump overcalls.** Rebid and
  defensive-pass choices are defined after a one-level suit opening and
  a natural three-level suit jump overcall, including advancer interference.
  Review the two- and four-level jump continuations separately. On **474**,
  the former `1H-(4D)-X` with six spades and 10 HCP is no longer available
  under the five-card cap, while a direct `4S` still requires 11 HCP.
- **Second-round calls after `1C-(1D)`.** With no further interference,
  the limited and game-forcing opener rebids after `1M`, double and the
  forcing `2D` raise have generic continuations. The fourth-suit and
  reverse continuations are defined. After the forcing `2D` raise,
  opener's `2H` or `2S` shows 14+ HCP and uses the generic game force.
  Further interference remains a separate case.
- **Other preempt interference.** Responder modules are now enabled after
  jump overcalls of both minors and majors. Review the remaining high-level
  auctions and opener's follow-ups rather than treating responder's entire
  first round as missing.
- **Multi-Landy and 1NT competition.** Direct-seat responses and the
  pass-or-correct continuations after `2D` are defined in
  [Multi-Landy](../systems/modules/multi-landy.toml). Review remaining
  fourth-seat continuations and escapes after direct interference over our
  1NT opening. Fourth-seat bids over responses to 1NT are covered for
  Stayman, transfers, invitations, and three-level or higher responses.
- **Uncontested suit sequences.** Review later
  [reverse continuations](../systems/modules/reverses.toml), the strength
  split on `1D-1S; 2C` (**258**, 17 opposite 9), and discovery of second suits
  with weak responders (**500**, a weak 5-5 major hand settled in a six-card
  diamond fit with a nine-card heart fit available).
- **Simulated penalty conversions.** On **147, 295, 355, 397, 411**, the
  defender's Pass over a doubled preempt was explicitly compared with legal
  contracts and won the simulation. Review what strong doubles communicate
  and how the samples rate defending; these are not missing continuations.
  **80** was an intentional weak penalty pass and beat the contract by
  three tricks, despite the opponents being flagged for a six-card fit.
- **Report diagnostics.** Automatic per-turn attribution of explicit,
  simulated, and ordinary fallback passes remains open.

## Resolved on December 24 (newest first)

1. **Continuations after overcalls.** Preemptive jump overcalls reuse the
  preempt response scheme. Removed the natural `2NT` overcall of strong
  `2C`. After a limited, fit-showing `3M` advance of a natural overcall
  and an opposing pass, the shared limited-hand evaluator compares `3M`
  with `4M` where no earlier specific rule applies. On replay, **214**
  now bids `4S` after partner's `3S` raise. Responses to our preempt
  openings do not use this limited-raise treatment.
2. **Passout after an opposing one-level suit opening.** After `(1X)-P-(P)`,
   use direct-seat overcall and double rules with a 10 HCP floor. Replay:
   **29** doubles `1D`, **202** overcalls `1S` over `1D`, and **414** overcalls
   `2D` over `1H`. For covered natural suit overcalls, advancer treats
   opener's pass, rebid, or double as the same call by responder in the
   direct-seat auction. The separate passout defense to `1NT` is unchanged.
3. **Previously unresolved forcing replies in competition.** Replayed the
   four remaining report failures: **142** and **200** rebid `2NT`, **261**
   rebids `3C`, and **370** rebids `3D`. None had an unresolved forcing pass.
4. **Overcaller rebids after forcing advances.** The previously unresolved
   advances get rebids: **122** `2C`, **442** `1NT`, **472** `2C`, and **487**
   `2H`.
5. **Competitive opener rebids.** Defined rebids over the covered one-level
   responses and negative doubles when opener's RHO passes. Boards **24**,
   **135**, **187**, **266**, **318**, and **342** all found rebids without
   an unresolved forcing pass. Their final contracts were `4S`, `3NT`,
   `3NT`, `3S`, `4H`, and `2S`, respectively. The agreed last-resort Pass
   with 15+ and exactly five cards in opener's minor is explicit.
6. **Natural `2NT` overcalls of weak twos.** After a weak `2D`, `2H`, or `2S`,
   use standard 2NT conventions in direct and balancing auctions when the
   next opponent passes: 0-7 HCP weak, 8-13 game forcing, 14+ slam interest.
   Lebensohl after a takeout double is unchanged. On **319** and **458**,
   advancer transferred with `3H` and `4D`, respectively; both reached `4S`
   instead of playing `2NT`.
7. **Weak-two inquiry and report saving.** The inquiry uses a one-time
   cutoff instead of nested simulations for hypothetical opener hands.
   Board **507** replayed to the same `4S` in 11.6 seconds instead of over
   seven minutes. Standard reports checkpoint each auction and save
   unresolved forcing passes when that diagnostic mode is enabled.
8. **Advancing partner's takeout double.** The
   [takeout-double family](../systems/modules/advancing-takeout-doubles.toml)
   covers direct and balancing doubles of one-level openings and natural
   two-, three- and four-level preempts, including interference and
   [Lebensohl over weak twos](../systems/modules/lebensohl-over-weak-two.toml).
   Fourth-seat advances after opener and responder both bid are defined for
   the 14 pairs whose doubles already have meanings. This did not define new
   doubles after two-over-one responses or after a preempt and a response.
9. **Preemptive openings.** Added four- and five-level openings. Responses
   to our preempts were already defined.
10. **General continuations.** Game-forcing auctions can describe shape before
   choosing game. Unlimited one-round forces and limited-hand auctions have
   distinct continuations. Passed-hand `P-1M; 2C` uses the shared
   limited-hand logic; revisit only if a dedicated treatment is wanted.
11. **Advancing partner's natural suit overcall.** Defined direct advances
    after `(1C)-1D`, `(1X)-1M`, `(1X)-2m` and `(1S)-2H`, plus
    [fourth-seat advances](../systems/modules/advancing-fourth-seat-overcalls.toml)
    and [advances of natural suit overcalls of preempts](../systems/modules/advancing-over-preempts.toml).
    This did not define continuations for undefined cue-bid overcalls.

## Reading the flags

The report has 9 declaring partnerships with 26+ HCP below game (8 had a
double-dummy game), 20 trump fits of six cards or fewer (five were five-card
fits), 43 contracts outside an available eight-card major fit, and 59
partscores with a double-dummy game available. The 18 **ambiguous** auctions
are defined by the report as only one side making a bid and the other side
doubling. The label says nothing about whether an agreement was ambiguous.

Use score versus par to prioritize investigation, not to choose a correction:
114 boards had an absolute gap of 10+ IMPs and 12 had 15+. Par assumes both
sides see all four hands and may prescribe a sacrifice. For example, on
**459**, North's weak competitive `4S` raise was down three, but par itself
called for a doubled spade sacrifice. Conversely, **3** missed an eight-card
heart fit but made 3NT, costing only one IMP against par.
