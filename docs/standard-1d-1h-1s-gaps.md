# Standard: undefined continuations after 1D, 1H and 1S

Analysis as of 2026-11-29, for
[standard openings + 2/1 GF](../systems/standard-2-1-gf.toml).
The original audit found **113 distinct first-gap auction sequences** within
the scope below. Later gaps exposed by newly defined continuations have not
been audited.

## How to read this report

- Opponents pass throughout. Both initially passed and unpassed responders
  are considered. A fallback pass is treated as an undefined action, even
  when partner has already bid game.
- Each line identifies a **first** undefined decision: the player named has
  no matching rule for at least one hand reaching that point. Branches stop
  at that gap, so continuations that could arise after fixing one are not
  included. A pass selected by an explicit rule is not a gap.
- Slash-separated calls are alternatives; `M` means the same major throughout
  a row. Asterisks mark branches found only with an initially passed responder;
  daggers mark branches found only with an initially unpassed responder.
- Simulated bids are listed as possible choices, not as guaranteed winners.
- The search enumerated hand shapes and HCP, including relevant suit-HCP
  distinctions, and approximated compatibility between the two hands. Thus
  the initial list was a set of candidate gaps. Each listed auction was then
  reproduced with a real Dealer-generated deal, replaying the loaded rules for
  at least one responder status. Simulation alternatives were checked for
  eligibility, not for whether they actually win a double-dummy simulation.
  This does not prove that the profile search found every possible gap.
- The profile search did not expand beyond a public game force or slam-interest
  state; the system enables its generic game-force continuation for both.
  This report does not independently enumerate those later auctions or
  continuations after opponents bid.

Unless a row says **partial**, the profile search found no matching action
for any of the active profiles at that node. That is not a claim that every
combination of separately observed profiles is a possible physical deal.

## 1D: direct responses and opener rebids

| Auction | Missing action |
|---|---|
| 1D | Responder, **partial**: a passed hand with 12 HCP and a 3=3=3=4 profile, in spades-hearts-diamonds-clubs order. |
| 1D-2S/2NT/3D | Opener |
| 1D-3C † | Opener |
| 1D-1H; 1S/2C | Responder |
| 1D-1S; 2C/2H | Responder |

### After a raise or jump rebid

| Auction | Missing action |
|---|---|
| 1D-1M; 3D-4C | Opener, after responder's simulation choice; 4C is below game. |

### Passed responder: 1D-2C

These are not the unpassed game-forcing 2/1 sequence. Later rows only apply
to hands for which the preceding decision was defined.

| Auction | Missing action |
|---|---|
| 1D-2C; 2D-3C * | Opener, **partial**: exactly six diamonds; with seven or more, 3D is defined. |
| 1D-2C; 2D-2NT * | Opener, **partial**: exactly six diamonds and at most two clubs. |
| 1D-2C; 2H/2S-3C * | Opener |
| 1D-2C; 2H/2S-2NT * | Opener, **partial**: at most two clubs and at most six diamonds. |
| 1D-2C; 2NT-3C * | Opener |
| 1D-2C; 3C-4C * | Opener; 4C is below game. |
| 1D-2C; 2D-3C; 3D * | Responder |
| 1D-2C; 2D-2NT; 3C/3D * | Responder |
| 1D-2C; 2H/2S-2NT; 3C * | Responder |

## 1H

| Auction | Missing action |
|---|---|
| 1H-1S/1NT/2H/2S/3H | Opener |
| 1H-3C/3D † | Opener |
| 1H-2C/2D * | Opener |

## 1S

| Auction | Missing action |
|---|---|
| 1S-1NT/2S/3S | Opener |
| 1S-3C/3D/3H † | Opener |
| 1S-2C/2D/2H * | Opener |

## Solved from the original audit

| Auction | Defined action |
|---|---|
| 1D-2H | Opener uses the generic invitation simulation. |
| 1D/1H/1S | Responder with at most 5 HCP passes if no other response applies. The 12-HCP passed-hand gap after 1D remains. |
| All original game-level gaps after 1D/1H/1S | The generic game-force continuation decides after the partnership reaches game. Existing higher-priority rules still apply. |

The existing [1M-1X module](../systems/modules/1M-1X.toml) contains
rebid rules for 1H-1S and 1M-1NT, but is not included in this standard
system. Adding it would change the audited system and could expose further
continuations; this report does not make that change.
