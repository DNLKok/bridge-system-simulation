# Dutch Doubleton: undefined continuations after 1C

Analysis as of 2026-11-29.

The original audit found **70 distinct first-gap auctions**. The unresolved
rows below retain that audit's scope; later gaps exposed by newly defined
continuations have not been audited. Opponents pass throughout; a
fallback pass counts as undefined, even after game. Each branch stops at its
first gap.

Unless noted, the gap applies to **every hand consistent with the preceding
calls**. Slash-separated calls are alternatives.

## Direct responses

| Auction | Missing action |
|---|---|
| 1C-2D/2H/2S | Opener |

## After 1C-1H or 1S

| Auction | Missing action |
|---|---|
| 1C-1H; 1S/2C/2H/3C | Responder |
| 1C-1S; 2C/2S/3C | Responder |
| 1C-1H; 1NT-2C; 2D-2H/2NT/3C/3D | Opener, 12-14 balanced |
| 1C-1S; 1NT-2C; 2D-2H/2S/2NT/3C/3D | Opener, 12-14 balanced |

The last two rows are XYNT invitation continuations; responder has 10-11 HCP
under the applicable XYNT rules.

## After 1C-1D

| Auction | Missing action |
|---|---|
| 1C-1D; 2C/2D/2NT/3C | Responder |
| 1C-1D; 1H-1NT/2C/2D/2H | Opener |
| 1C-1D; 1S-1NT/2C/2D/2S/2NT/3S | Opener |
| 1C-1D; 1H-1S; 2C/2D/2H/2S | Responder |

## After 1C-1D; 1NT

| Auction | Missing action |
|---|---|
| 1C-1D; 1NT-2C; 2D-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2C; 2H-2S/3H | Opener, 18-19 balanced |
| 1C-1D; 1NT-2C; 2S-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2D; 2H-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2H; 2S-2NT | Opener, 18-19 balanced |

## Solved from the original audit

| Auction | Defined action |
|---|---|
| 1C-2NT | Opener bids 3C; responder passes. |
| 1C-3C | Opener simulates pass, 3NT and 5C. |
| 1C-1NT; 2C | Unpassed responder passes. |
| 1C-1H; 3H/3S/4C/4D/4H | Heart fit and game force; generic game-force continuation applies. |
| 1C-1S; 3S/4C/4D/4H/4S | Spade fit and game force; generic game-force continuation applies. |
| 1C-1H/1S; 3NT | Superseded: opener now rebids 2D instead of 3NT. |
| 1C-1D; 1H-1S; 1NT | Responder uses the adapted 1NT structure; later continuations have not been audited. |
| 1C-1D; 1NT | Weak responder hands without another action pass; weak hands with a four-card major and six diamonds transfer to diamonds and pass the relay. |
| 1C-1D; 1NT-2D; 2H | Weak responder passes. |
| 1C-1D; 1NT-2H; 2S | Weak responder passes. |
| 1C-1D; 1NT-2NT; 3NT | Responder passes. |
| 1C-1D; 1NT-2C; 2D-2H/2S | Opener passes. |
| 1C-1D; 1NT-2D; 2H-2S; any opener bid | Responder passes. |

**Scope:** standard openings, [Dutch Doubleton](../systems/modules/dutch-doubleton.toml),
inverted minor, 1m-1M, XYNT and the generic GF continuation. Both passed and
unpassed responders were considered; not every listed branch is reachable by
a passed hand. Each listed auction was checked with a physically possible
deal. Simulation alternatives are included as possible choices, not guaranteed
outcomes.
