# Dutch Doubleton: undefined continuations after 1C

Analysis as of 2026-11-29.

There are **70 distinct first-gap auctions**. Opponents pass throughout; a
fallback pass counts as undefined, even after game. Each branch stops at its
first gap.

Unless noted, the gap applies to **every hand consistent with the preceding
calls**. Slash-separated calls are alternatives.

## Direct responses

| Auction | Missing action |
|---|---|
| 1C-2D/2H/2S/2NT/3C | Opener |
| 1C-1NT; 2C | Responder; unpassed, 9-11 HCP with at least five clubs. Opener chose 2C in the simulation. |

## After 1C-1H or 1S

| Auction | Missing action |
|---|---|
| 1C-1H; 1S/2C/2H/3C/3H/3S/3NT/4C/4D/4H | Responder |
| 1C-1S; 2C/2S/3C/3S/3NT/4C/4D/4H/4S | Responder |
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
| 1C-1D; 1H-1S; 1NT/2C/2D/2H/2S | Responder |

## After 1C-1D; 1NT

| Auction | Missing action |
|---|---|
| 1C-1D; 1NT | Some weak responder hands, detailed below |
| 1C-1D; 1NT-2D; 2H | Responder with 0-5 HCP |
| 1C-1D; 1NT-2H; 2S | Responder with 0-5 HCP |
| 1C-1D; 1NT-2NT; 3NT | Responder with 6 HCP |
| 1C-1D; 1NT-2C; 2D-2H/2S/2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2C; 2H-2S/3H | Opener, 18-19 balanced |
| 1C-1D; 1NT-2C; 2S-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2D; 2H-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2H; 2S-2NT | Opener, 18-19 balanced |
| 1C-1D; 1NT-2D; 2H-2S; 2NT/3H/3NT/4H/4S | Responder with 6 HCP, four spades and five hearts; opener's last call is a simulation choice |

For the first row, the missing hands have **0-5 HCP**, at most four cards in
each major, and either:

- at most five diamonds and at least two clubs; or
- six or more diamonds and a four-card major.

They must also qualify for the original 1D response.

**Scope:** standard openings, [Dutch Doubleton](../systems/modules/dutch-doubleton.toml),
inverted minor, 1m-1M, XYNT and the generic GF continuation. Both passed and
unpassed responders were considered; not every listed branch is reachable by
a passed hand. Each listed auction was checked with a physically possible
deal. Simulation alternatives are included as possible choices, not guaranteed
outcomes.
