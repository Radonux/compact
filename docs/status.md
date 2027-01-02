# Status

What has run, what it showed and what is open. Rewritten in place; the
history is in git. The steps are those of the
[plan](methodology.md#plan).

## Where the project stands

Against BBRv3, Cubic's width 10 is trained well over three seeds, as are
both references without an encoder and the fixed rule; the other widths
fall short with a competing flow ([below](#against-bbrv3)).

Step 3 has its result. The latents carry the decision itself, a linear
function of them at every width, and the window in force is the previous
decision, so the window explains most of every latent. Hiding the
packets in flight from the encoder does not change that and leaves
BBRv3's controllers no worse; Cubic's widths 10 and 16 do worse
([below](#the-window-hidden-from-the-encoder)).
Beyond the window, five formulas are recovered. Without their constants,
which stand for no path variable, three read as the mean queueing delay
over 240 ms and the flow's arrival rate, alone or over the base RTT; the
other two are weak or an emulator effect ([grounding](#grounding)).
These formulas come from several networks. By the owner's choice the
concepts come from one network, found by a search over seeds: none of
the 36 earlier controllers decomposes, BBRv3's come closest, the third
batch of new draws has two hits, BBRv3's width 7 seeds 128 and 133 with
the window hidden, and the eighteenth, twenty-first, twenty-fifth,
thirty-third, thirty-fourth, fortieth, forty-first, forty-third and
forty-sixth one each, width 7 seeds 368, 419, 487, 614, 732, 745, 779
and 818 and width 10 seed 624 ([below](#the-seed-search)). Longer
training with a falling rate did not pay: the best policies come early
and most runs end below their start; at a tenth of the rate Cubic's
drift less and gain no more ([below](#longer-training)).

| Step | State |
|---|---|
| 1 Setup | done: the estimator of the seven LCFs and the rule graph as releases |
| 2 Train | bootstrapped from Cubic and BBRv3; reinforcement learning tuned at width 10 and confirmed at widths 7, 10 and 16 over three seeds; against BBRv3 Cubic's width 10 is trained well; longer training did not pay, at either rate |
| 3 Ground | the latents carry the decision, whether or not the encoder sees the window; beyond it, the queueing delay and the arrival rate; the seed search found eleven networks that are trained well and decompose; seed 487 recovers all 6 of its directions with 6 distinct formulas |
| 4 Retrain | Seed 128's concepts do not work at m = all at the hit's recipe: of eight seeds of net2 on its five formulas, none is trained well, each within the margin of BBRv3 alone and below it with a competing flow. On the seven LCFs, none is trained well either, each within alone and unresolved with a competing flow. Every cell stopped after 40 to 77 of its 120 iterations. Seed 487's concepts, run by the owner's choice, do not work at m = all either: of eight seeds of net2 on its six formulas, none is trained well. One is within the margin of BBRv3 alone and none with a competing flow, where five are unresolved and three below; reinforcement learning never beat cloning ([below](#retraining-seed-487)). Any hit runs by naming it in one input. Built: net1 on fitted formulas, with the features over past steps kept beside strided steps; net2 on net1 with a fixed window, cloned from BBRv3 ([methodology.md](methodology.md#retraining)). UNRUN: the count over m, the oracle and the comparisons. |

## Training the discovery controller

Bootstrap (`exp-controller-teachers-22`): widths 1 to 64 cloned from
Cubic and BBRv3, three seeds. Every start ended 0.55 to 2.38 below the
fixed rule, and a low imitation loss did not give a stable controller. A
start taught from the fixed rule (`exp-controller-clone-21`) ended 0.03
to 0.05 below the rule at every width; it leans on the seven LCFs and is
not used further.

Reinforcement learning at one untuned point (`exp-controller-rl-24`,
120 iterations) brought the clones to 0.13 to 0.83 below the rule. At
widths 1 and 2 the decision is read from the latents at R^2 0.80 to
0.93, and width 1 scored as well as width 64: action collapse, so the
width counts nothing. Width 64 trained no better and was dropped.

A settings search at width 10 (`exp-controller-rl-search-29`: learning
rate, clip and exploration noise, two seeds) and its confirmation at
widths 7, 10 and 16 with the reference without an encoder
(`exp-controller-rl-confirm-31`, three seeds) chose, by rules fixed in
the files, learning rate 0.0003, clip 0.2 and noise 0.2 for Cubic, and
learning rate 0.00003, clip 0.2 and noise 0.1 for BBRv3. Learning rate
0.0003 with noise 0.1 diverged for both.

| Log utility minus the fixed rule, validation links, mean of 3 seeds | none | 7 | 10 | 16 |
|---|---|---|---|---|
| Cubic | -0.16 | -0.59 | -0.17 | -0.31 |
| BBRv3 | -0.11 | -0.20 | -0.28 | -0.28 |

- Scores still rose by 0.02 to 0.03 per 20 iterations at 120, so 240
  more iterations from each run were started
  (`experiments/controller-rl-longer.json`) and cancelled once the
  first Cubic runs fell: width 16, seed 1, from -0.40 to -2.99 by iteration 60,
  width 7, seed 2, from -0.13 to -2.99 after iteration 100, both to the
  smallest window, and the reference, seed 3, from -0.23 to -0.32. The
  first update after the restart is a large step (a fresh optimizer:
  up to 71% of decisions clipped), and at learning rate 0.0003 the
  policy then drifts into the smallest window, where the reward's floor
  of 1% of capacity leaves no gradient back. The trainer now ramps the
  rate up after a restart, can anneal it to a final rate, and keeps the
  best evaluated policy (`lr_warmup`, `lr_end`, `policy-best.onnx`).
- Cubic's width 7, seed 1, fails at both confirmed settings: from the
  clone with the smallest window it settles on a small window, using 25%
  to 46% of the link. Why that clone does is UNRUN.
- More than three seeds need more clones from the bootstrap.

### Longer training

The same continuation, 240 iterations with the rate falling to a tenth
(`exp-controller-rl-scheduled-39`), scored against BBRv3 on the
validation links. Each run keeps its best evaluation, chosen on those
links; its number on the test links is UNRUN.

| Log utility minus BBRv3's, all conditions, mean of 3 seeds | Start | Best | Last | Seeds trained well at their best |
|---|---|---|---|---|
| Cubic, reference | +0.13 | +0.16 | -0.77 | 2 |
| Cubic, width 7 | -0.29 | +0.02 | -0.29 | 1 |
| Cubic, width 10 | +0.12 | +0.19 | +0.04 | 3 |
| Cubic, width 16 | -0.01 | -0.00 | -0.71 | 1 |
| BBRv3, reference | +0.18 | +0.22 | +0.20 | 3 |
| BBRv3, width 7 | +0.09 | +0.12 | +0.01 | 2 |
| BBRv3, width 10 | +0.01 | +0.09 | -0.01 | 0 |
| BBRv3, width 16 | +0.01 | +0.06 | -0.05 | 0 |

- Keeping the best policy gains 0.01 to 0.08 over the start at each
  width (0.31 at Cubic's width 7, from seed 1's failed start). The best
  comes by iteration 59 in 13 of the 18 runs with an encoder, and 14 of
  them end below their start. BBRv3's drift too, at a rate ten times
  lower than Cubic's, while BBRv3's references hold.
- Cubic's reference, seed 3, fell to -2.67 by the end.
- Where a width falls short, it is with a competing flow, as
  [below](#against-bbrv3).
- Cubic's continuation from these best policies at BBRv3's rate,
  0.00003 falling to 0.000003 over 240 iterations
  (`exp-controller-rl-cubic-slow-45`): the best gains 0.00 to 0.04 over
  the start (none, 0.03, 0.03, 0.04 for the reference and widths 7, 10,
  16), and the last ends at +0.10, -0.07, +0.17, -0.02, against -0.77,
  -0.29, +0.04, -0.71 at the higher rate. 10 of 12 still end below their
  start, by less. Seeds trained well at their best: 3, 2, 3 and 1.

### The window hidden from the encoder

The controllers trained again from the teachers with the packets in
flight, the delivered BDP over the window and the previous decision
hidden from the encoder, 11 of its 70 inputs
(`exp-controller-hidden-window-44`: 40 iterations of cloning, 120 of
reinforcement learning, the best policy kept). Log utility minus
BBRv3's on the validation links, the mean of three seeds per link, as in
the table [below](#against-bbrv3):

| Controller | Alone | With a competing flow | Trained well | Share |
|---|---|---|---|---|
| Cubic, width 7 | +0.16 (+0.09 to +0.23) | -0.24 (-0.37 to -0.10) | no | 0.50 |
| Cubic, width 10 | -0.33 (-0.47 to -0.19) | -0.62 (-0.82 to -0.42) | no | 0.42 |
| Cubic, width 16 | -0.27 (-0.36 to -0.17) | -0.14 (-0.27 to -0.02) | no | 0.49 |
| BBRv3, width 7 | +0.20 (+0.09 to +0.30) | +0.02 (-0.14 to +0.17) | no | 0.59 |
| BBRv3, width 10 | +0.25 (+0.16 to +0.34) | -0.01 (-0.18 to +0.14) | no | 0.57 |
| BBRv3, width 16 | +0.24 (+0.15 to +0.33) | -0.06 (-0.23 to +0.11) | no | 0.57 |

- BBRv3's are no worse than with the window seen: closer to BBRv3 with a
  competing flow, a little lower alone. Per seed, 3 of 9 are within 0.1
  of BBRv3 both ways at their best evaluation.
- Cubic's width 10 is worse both ways and width 16 worse alone; width 7
  is better, without the failed start of seed 1. None is trained well.
- These are best policies, chosen on the same links, against the last
  policies of the confirmation below; the test links are UNRUN.

### Against BBRv3

The confirmed controllers, their references without an encoder, the
fixed rule and the teachers on the same validation episodes
(`exp-versus-bbr3-41`). Log utility minus BBRv3's, the mean of three seeds per link,
with a 95% interval over 21 links; trained well is within 0.1 both alone
and with a competing flow. The share is the observed flow's part of what
all flows took, with a competing flow.

| Controller | Alone | With a competing flow | Trained well | Share |
|---|---|---|---|---|
| Cubic, width 7 | -0.20 (-0.42 to +0.01) | -0.38 (-0.58 to -0.19) | no | 0.50 |
| Cubic, width 10 | +0.20 (+0.07 to +0.32) | +0.04 (-0.08 to +0.17) | yes | 0.60 |
| Cubic, width 16 | +0.23 (+0.13 to +0.34) | -0.26 (-0.47 to -0.06) | no | 0.51 |
| Cubic, reference | +0.17 (+0.08 to +0.27) | +0.09 (-0.03 to +0.20) | yes | 0.65 |
| BBRv3, width 7 | +0.28 (+0.17 to +0.38) | -0.10 (-0.25 to +0.04) | no | 0.53 |
| BBRv3, width 10 | +0.31 (+0.21 to +0.40) | -0.28 (-0.49 to -0.09) | no | 0.49 |
| BBRv3, width 16 | +0.28 (+0.18 to +0.37) | -0.26 (-0.44 to -0.08) | no | 0.50 |
| BBRv3, reference | +0.31 (+0.25 to +0.37) | +0.06 (-0.04 to +0.15) | yes | 0.56 |
| The fixed rule | +0.45 (+0.40 to +0.52) | +0.13 (+0.00 to +0.24) | yes | 0.62 |
| Cubic itself | -1.01 (-1.21 to -0.81) | +0.03 (-0.04 to +0.10) | no | 0.53 |
| BBRv3 itself | | | | 0.53 |

- Alone, every controller but Cubic's width 7 is above BBRv3.
- With a competing flow, of the widths only Cubic's 10 is within 0.1;
  the others take a smaller share than their references.

## Grounding

The library is every stored label (37 columns over 100 ms and 10 ms
windows) and 12 composites under eight operators, with four sender
measurements. Every fit holds the sender's own window; the earlier
groundings that did not (`exp-ground-teachers-26`, `exp-ground-rl-27`)
picked the window first and are superseded.

The confirmed controllers (`exp-ground-rl-confirm-32`), latents pooled
per width, R^2 of a small network on the validation links:

| | Cubic 7 | Cubic 10 | Cubic 16 | BBRv3 7 | BBRv3 10 | BBRv3 16 |
|---|---|---|---|---|---|---|
| The window alone | 0.52 | 0.53 | 0.52 | 0.67 | 0.65 | 0.73 |
| The window and the first 8 features of ground truth | 0.80 | 0.82 | 0.83 | 0.85 | 0.86 | 0.86 |
| The whole library | 0.86 | 0.86 | 0.86 | 0.85 | 0.87 | 0.87 |
| The decision from the latents, linear | 0.87 | 0.93 | 0.95 | 0.92 | 0.94 | 0.96 |
| With the window hidden from the encoder (`exp-controller-hidden-window-44`): | | | | | | |
| The window alone | 0.56 | 0.52 | 0.50 | 0.81 | 0.73 | 0.73 |
| The window and the first 8 features of ground truth | 0.83 | 0.78 | 0.80 | 0.92 | 0.88 | 0.85 |
| The whole library | 0.87 | 0.83 | 0.85 | 0.92 | 0.89 | 0.83 |
| The decision from the latents, linear | 0.91 | 0.92 | 0.95 | 0.92 | 0.95 | 0.97 |

- The latents carry the decision at every width (action collapse), and
  the window in force is the previous decision, so the window explains
  the latents whether or not the encoder sees it.
- From Cubic a drop fraction comes first at every width; from BBRv3 the
  flow's arrival rate (with the window held, the RTT), then the base RTT
  and the queueing delay on the ACK path.
- The change a decision makes is mostly unexplained by ground truth of
  one step (0.17 to 0.37), and comes mostly from the decoder's memory:
  the step's latents and window explain more than 0.5 of it in 2 of 9
  runs from Cubic and none from BBRv3 (`exp-probe-memory-34`; the
  quadratic fit of `exp-probe-memory-33` could not be read).
- The window in force at a decision is always the one the controller set
  at its previous decision, in all 18 controllers.
- The two-term formula search adds 0.01 to 0.02 over single variables.

PySR on the three best confirmed networks per teacher, run on the
session's machine and published through the runner
(`exp-concepts-confirm-42`, `exp-concepts-beyond-window-43`):

- The latents are mostly the sender's own window. A network on the
  window's features explains 0.16 to 0.93 of a latent, most above 0.8. With the window as
  an input, PySR recovers 10 of 21 latents from BBRv3 and 4 of 33 from
  Cubic at 0.8; pooled, they are the log of the window and, from BBRv3,
  one mix of the window and the flow's arrival rate.
- Beyond the window, little carries over from the training links to the
  validation links: a network on the window's and the path's features
  explains at most 0.63 of what remains of a latent, and on many latents
  less than a constant. One formula is recovered, from BBRv3: the log of
  the flow's arrival rate over the base RTT (0.27, of a ceiling of 0.32).
  The remainder from Cubic reads loss and delay, which PySR fits at 0.28
  or less against ceilings up to 0.60, per latent or along the
  directions a network explains best.

The same on the three best controllers per teacher with the window
hidden from the encoder (`exp-controller-hidden-window-44`):

- Beyond the window, a network on the window's and the path's features
  explains at most 0.71 of what remains of a latent.
- Recovered from BBRv3: a latent the window does not explain (0.02),
  fitted at 0.59 of a ceiling of 0.71 by the mean queueing delay over
  240 ms and the inverse of the minimum RTT ratio over 960 ms times the
  ACK path's queueing delay; and two weaker forms of the queueing delay
  with the window (0.28 of 0.32, and 0.28 above a ceiling of 0.12).
- Recovered from Cubic: a function of the ACK path's queueing delay over
  10 ms (0.31 of 0.36). The rest reads loss again, at 0.31 or less.

The constants of the eight formulas above, and the same fits without
units and with them (`exp-concepts-units-46`):

- No constant stands for a path variable: capacity, cross traffic, fair
  share and the base RTT in their place fit worse. The 3.98 in
  log(W - 3.98) is the guest's minimum window of 4 packets; the 1.002 ms
  is the ACK path's floor of about 1 ms; the rest are offsets, weights
  between terms, or not identifiable.
- With any smooth function of a formula's value as the readout, as net2
  can apply, dropping every constant costs at most 0.02 of R^2; with a
  linear readout it costs up to 0.27.
- Without constants the formulas read as the sender's window, the mean
  queueing delay over 240 ms, and the flow's arrival rate, alone or over
  the base RTT. The weak form of the queueing delay with the window
  (ceiling 0.12) and the ACK path's delay at its floor are not concepts.
- With every input in SI and the formula and its constants
  dimensionless (`ground.py concepts --units`), PySR recovers no formula.
  The mean share of the ceiling falls from 0.28 to 0.16 and from 0.54 to
  0.37 on BBRv3's controllers (window seen, hidden), and from 0.29 to
  0.21 and stays at 0.27 on Cubic's; two plain runs differ by 0.03 or
  less.

A stress test of the fitter (`exp-ground-stress-23`) plants latents with
a known answer. From the stored labels alone the formula search names
all 12 literature composites without noise and 28 of 36 with noise; a
mix of seven concepts comes back as a sufficient set, not as the planted
basis; nothing is found in noise.

### The seed search

The concepts come from one network that is trained well and whose
latents decompose ([methodology](methodology.md#grounding)).
Forty-six batches have run, five draws at a time, and every draw
finished. The third has two hits, the fourth to the seventeenth none,
the eighteenth one, the nineteenth and twentieth none, the twenty-first
one, the twenty-second to the twenty-fourth none, the twenty-fifth one,
the twenty-sixth to the thirty-second none, the thirty-third and
thirty-fourth one each, the thirty-fifth to the thirty-ninth none, the
fortieth and forty-first one each, the forty-second none, the
forty-third one, the forty-fourth and forty-fifth none and the
forty-sixth one.

- The first batch (`exp-controller-seed-search-47`) trained seeds 101 to
  108 at each teacher's better recipe, widths 7 and 10: 32 draws, 2.5 to
  4.8 h each. Each draw was set against BBRv3 on its own (the batch's
  collect averages the seeds of each teacher and width) and scored by
  `ground.py decompose` on the session's machine at commit `9eddfc365`.
- The second (`exp-controller-seed-search-48`), third
  (`exp-controller-seed-search-49`), fourth
  (`exp-controller-seed-search-50`), fifth
  (`exp-controller-seed-search-56`), sixth
  (`exp-controller-seed-search-57`), seventh
  (`exp-controller-seed-search-58`), eighth
  (`exp-controller-seed-search-59`), ninth
  (`exp-controller-seed-search-60`), tenth
  (`exp-controller-seed-search-61`), eleventh
  (`exp-controller-seed-search-62`), twelfth
  (`exp-controller-seed-search-63`), thirteenth
  (`exp-controller-seed-search-64`), fourteenth
  (`exp-controller-seed-search-65`), fifteenth
  (`exp-controller-seed-search-66`), sixteenth
  (`exp-controller-seed-search-67`), seventeenth
  (`exp-controller-seed-search-68`), eighteenth
  (`exp-controller-seed-search-69`), nineteenth
  (`exp-controller-seed-search-70`), twentieth
  (`exp-controller-seed-search-71`), twenty-first
  (`exp-controller-seed-search-72`), twenty-second
  (`exp-controller-seed-search-73`), twenty-third
  (`exp-controller-seed-search-74`), twenty-fourth
  (`exp-controller-seed-search-75`), twenty-fifth
  (`exp-controller-seed-search-76`), twenty-sixth
  (`exp-controller-seed-search-77`), twenty-seventh
  (`exp-controller-seed-search-81`), twenty-eighth
  (`exp-controller-seed-search-83`), twenty-ninth
  (`exp-controller-seed-search-84`), thirtieth
  (`exp-controller-seed-search-85`), thirty-first
  (`exp-controller-seed-search-86`), thirty-second
  (`exp-controller-seed-search-87`), thirty-third
  (`exp-controller-seed-search-88`), thirty-fourth
  (`exp-controller-seed-search-89`), thirty-fifth
  (`exp-controller-seed-search-90`), thirty-sixth
  (`exp-controller-seed-search-91`), thirty-seventh
  (`exp-controller-seed-search-92`), thirty-eighth
  (`exp-controller-seed-search-93`), thirty-ninth
  (`exp-controller-seed-search-94`), fortieth
  (`exp-controller-seed-search-95`), forty-first
  (`exp-controller-seed-search-96`), forty-second
  (`exp-controller-seed-search-97`), forty-third
  (`exp-controller-seed-search-98`), forty-fourth
  (`exp-controller-seed-search-99`), forty-fifth
  (`exp-controller-seed-search-100`) and forty-sixth
  (`exp-controller-seed-search-101`) batches dropped Cubic and trained
  BBRv3's seeds 109 to 124, 125 to 140, 141 to 156, 157 to 172, 173 to
  188, 189 to 204, 205 to 220, 221 to 236, 237 to 252, 253 to 268, 269
  to 284, 285 to 300, 301 to 316, 317 to 332, 333 to 348, 349 to 364,
  365 to 380, 381 to 396, 397 to 412, 413 to 428, 429 to 444, 445 to
  460, 461 to 476, 477 to 492, 493 to 508, 509 to 524, 525 to 540, 541
  to 556, 557 to 572, 573 to 588, 589 to 604, 605 to 620, 621 to 636,
  637 to 652, 653 to 668, 669 to 684, 685 to 700, 701 to 716, 717 to 732,
  733 to 748, 749 to 764, 765 to 780, 781 to 796, 797 to 812 and 813 to
  828 at widths 7 and 10: 32 draws each, in about 21, 22, 25, 23, 23, 22,
  23, 21, 23, 22, 23, 22, 24, 23, 24, 23, 24, 22, 22, 23, 25, 25, 22, 24,
  23, 24, 24, 23, 23, 24, 24, 24, 25, 25, 26, 23, 23, 24, 24, 23, 23, 26,
  24, 24 and 23 h. The seventh's first five draws were cancelled together
  after 2 h, with no cause in the logs, and a second attempt re-ran them
  in 5 h. The twentieth's width 10 seed 401 was cancelled after 1.5 h when
  its runner shut down, and a second attempt re-ran it in 5 h. The
  forty-first's width 10 seed 745 failed after 8 minutes, before it
  trained, when its runner could not reach GitHub to fetch an input, and a
  second attempt re-ran it in 3 h. The forty-second's width 10 seeds 750
  to 754 were cancelled together 0.5 to 2.5 h into training, with no cause
  in the logs, and its width 10 seed 762 was cancelled after 42 minutes
  when its runner shut down; a second attempt re-ran the six in 8 h. Each
  cell scored its own draw with the same code, and the collect set each
  draw against BBRv3 on its own.

| Batch | Teacher | Trained well | Recovered along the axes | Recovered after varimax | Most recovered in one network | Decomposed | Hits |
|---|---|---|---|---|---|---|---|
| 1 | BBRv3, window hidden | 1 of 16 | 11 of 108 | 14 of 105 | 2 | 0 of 16 | 0 |
| 1 | Cubic, window seen | 0 of 16 | 5 of 100 | 2 of 107 | 1 | 0 of 16 | 0 |
| 2 | BBRv3, window hidden | 7 of 32 | 42 of 210 | 38 of 211 | 6 | 1 of 32 | 0 |
| 3 | BBRv3, window hidden | 5 of 32 | 50 of 223 | 40 of 229 | 6 | 3 of 32 | 2 |
| 4 | BBRv3, window hidden | 1 of 32 | 38 of 226 | 28 of 223 | 6 | 1 of 32 | 0 |
| 5 | BBRv3, window hidden | 5 of 32 | 31 of 226 | 22 of 220 | 5 | 0 of 32 | 0 |
| 6 | BBRv3, window hidden | 7 of 32 | 44 of 208 | 33 of 216 | 4 | 1 of 32 | 0 |
| 7 | BBRv3, window hidden | 6 of 32 | 34 of 230 | 36 of 228 | 4 | 0 of 32 | 0 |
| 8 | BBRv3, window hidden | 4 of 32 | 45 of 236 | 24 of 234 | 5 | 0 of 32 | 0 |
| 9 | BBRv3, window hidden | 2 of 32 | 48 of 238 | 34 of 230 | 5 | 2 of 32 | 0 |
| 10 | BBRv3, window hidden | 8 of 32 | 40 of 244 | 27 of 221 | 5 | 1 of 32 | 0 |
| 11 | BBRv3, window hidden | 5 of 32 | 27 of 248 | 20 of 239 | 5 | 0 of 32 | 0 |
| 12 | BBRv3, window hidden | 2 of 32 | 49 of 220 | 30 of 221 | 5 | 0 of 32 | 0 |
| 13 | BBRv3, window hidden | 5 of 32 | 43 of 222 | 24 of 212 | 4 | 0 of 32 | 0 |
| 14 | BBRv3, window hidden | 4 of 32 | 50 of 238 | 19 of 227 | 6 | 0 of 32 | 0 |
| 15 | BBRv3, window hidden | 5 of 32 | 24 of 220 | 19 of 220 | 6 | 0 of 32 | 0 |
| 16 | BBRv3, window hidden | 7 of 32 | 39 of 223 | 22 of 214 | 4 | 0 of 32 | 0 |
| 17 | BBRv3, window hidden | 8 of 32 | 36 of 216 | 26 of 231 | 3 | 0 of 32 | 0 |
| 18 | BBRv3, window hidden | 4 of 32 | 45 of 229 | 30 of 219 | 6 | 1 of 32 | 1 |
| 19 | BBRv3, window hidden | 7 of 32 | 32 of 238 | 30 of 236 | 4 | 0 of 32 | 0 |
| 20 | BBRv3, window hidden | 0 of 32 | 36 of 217 | 29 of 221 | 4 | 0 of 32 | 0 |
| 21 | BBRv3, window hidden | 2 of 32 | 52 of 218 | 29 of 224 | 6 | 1 of 32 | 1 |
| 22 | BBRv3, window hidden | 4 of 32 | 30 of 240 | 22 of 239 | 4 | 1 of 32 | 0 |
| 23 | BBRv3, window hidden | 4 of 32 | 37 of 242 | 32 of 245 | 3 | 0 of 32 | 0 |
| 24 | BBRv3, window hidden | 7 of 32 | 49 of 226 | 37 of 232 | 4 | 0 of 32 | 0 |
| 25 | BBRv3, window hidden | 7 of 32 | 44 of 230 | 28 of 232 | 6 | 1 of 32 | 1 |
| 26 | BBRv3, window hidden | 2 of 32 | 59 of 227 | 28 of 227 | 6 | 1 of 32 | 0 |
| 27 | BBRv3, window hidden | 2 of 32 | 45 of 214 | 28 of 224 | 4 | 0 of 32 | 0 |
| 28 | BBRv3, window hidden | 6 of 32 | 38 of 238 | 21 of 228 | 5 | 0 of 32 | 0 |
| 29 | BBRv3, window hidden | 3 of 32 | 28 of 244 | 28 of 236 | 4 | 0 of 32 | 0 |
| 30 | BBRv3, window hidden | 4 of 32 | 56 of 235 | 31 of 217 | 5 | 0 of 32 | 0 |
| 31 | BBRv3, window hidden | 1 of 32 | 35 of 222 | 27 of 219 | 5 | 1 of 32 | 0 |
| 32 | BBRv3, window hidden | 6 of 32 | 42 of 232 | 35 of 228 | 4 | 0 of 32 | 0 |
| 33 | BBRv3, window hidden | 4 of 32 | 31 of 230 | 21 of 228 | 5 | 1 of 32 | 1 |
| 34 | BBRv3, window hidden | 3 of 32 | 54 of 227 | 25 of 229 | 7 | 1 of 32 | 1 |
| 35 | BBRv3, window hidden | 4 of 32 | 39 of 216 | 35 of 211 | 4 | 0 of 32 | 0 |
| 36 | BBRv3, window hidden | 5 of 32 | 46 of 219 | 30 of 235 | 5 | 0 of 32 | 0 |
| 37 | BBRv3, window hidden | 0 of 32 | 51 of 211 | 28 of 218 | 6 | 0 of 32 | 0 |
| 38 | BBRv3, window hidden | 1 of 32 | 44 of 247 | 32 of 225 | 5 | 0 of 32 | 0 |
| 39 | BBRv3, window hidden | 1 of 32 | 52 of 221 | 31 of 226 | 5 | 2 of 32 | 0 |
| 40 | BBRv3, window hidden | 6 of 32 | 47 of 233 | 27 of 229 | 7 | 1 of 32 | 1 |
| 41 | BBRv3, window hidden | 2 of 32 | 34 of 238 | 31 of 226 | 5 | 1 of 32 | 1 |
| 42 | BBRv3, window hidden | 4 of 32 | 42 of 245 | 25 of 223 | 6 | 0 of 32 | 0 |
| 43 | BBRv3, window hidden | 5 of 32 | 58 of 224 | 32 of 223 | 5 | 2 of 32 | 1 |
| 44 | BBRv3, window hidden | 1 of 32 | 43 of 218 | 21 of 223 | 5 | 1 of 32 | 0 |
| 45 | BBRv3, window hidden | 6 of 32 | 32 of 244 | 25 of 231 | 4 | 0 of 32 | 0 |
| 46 | BBRv3, window hidden | 3 of 32 | 41 of 204 | 31 of 225 | 4 | 1 of 32 | 1 |

The eleven hits, each along its own axes, on 126 validation episodes
(about 91,000 decisions each):

| Hit | Alone, minus BBRv3 | With a competing flow | Directions to recover | Recovered | Distinct formulas | What the formulas read |
|---|---|---|---|---|---|---|
| Width 7 seed 128 | +0.22 (+0.13 to +0.32) | +0.08 (-0.06 to +0.21) | 5 of 7 | 5 | 4 | the flow's arrival rate, the mean queueing delay over 240 ms, the mean capacity over 960 ms, the most the buffer filled over 960 ms |
| Width 7 seed 133 | +0.18 (+0.08 to +0.27) | +0.10 (-0.07 to +0.26) | 3 of 7 | 3 | 3 | the least RTT ratio over 960 ms, the mean queueing delay over 240 ms, the flow's highest arrival rate over 240 ms |
| Width 7 seed 368 | +0.11 (-0.01 to +0.22) | +0.08 (-0.08 to +0.24) | 4 of 7 | 4 | 4 | the window, the mean queueing delay over 240 and 960 ms, the highest arrival rate of all flows over 960 ms, the least capacity over 960 ms, the most normalized power over 240 ms, the flow's arrival rate, the least share of cross traffic over 960 ms |
| Width 7 seed 419 | +0.21 (+0.08 to +0.32) | +0.05 (-0.08 to +0.18) | 3 of 7 | 3 | 3 | the RTT ratio, the least and mean queueing delay over 960 ms, the most sending ratio over 960 ms, the window, the flow's highest arrival rate over 240 ms |
| Width 7 seed 487 | +0.19 (+0.04 to +0.32) | +0.09 (-0.05 to +0.22) | 6 of 7 | 6 | 6 | the least RTT ratio over 240 ms, the flow's arrival rate, the mean queueing delay over 240 ms, the highest standing queue over 960 ms, the mean capacity over 960 ms, the window |
| Width 7 seed 614 | +0.25 (+0.17 to +0.33) | +0.07 (-0.07 to +0.20) | 5 of 7 | 5 | 5 | the RTT ratio, the flow's highest arrival rate over 960 ms, the most normalized power over 960 ms, the mean queueing delay over 240 ms, the window |
| Width 10 seed 624 | +0.25 (+0.16 to +0.35) | +0.07 (-0.07 to +0.22) | 7 of 10 | 7 | 5 | the flow's arrival rate, the least and mean queueing delay over 960 ms, the most normalized power over 240 ms |
| Width 7 seed 732 | +0.23 (+0.13 to +0.32) | +0.07 (-0.07 to +0.19) | 7 of 7 | 7 | 4 | the highest receive rate over 960 ms, the mean queueing delay over 240 ms, the least queueing delay over 960 ms, the mean standing queue over 960 ms, the least random loss rate over 960 ms, the mean free buffer over 960 ms, the buffer size, the window |
| Width 7 seed 745 | +0.19 (+0.07 to +0.30) | +0.08 (-0.06 to +0.21) | 3 of 7 | 3 | 3 | the queueing delay, the ACK path's mean queueing delay over 240 ms, the flow's mean queue over 960 ms, the window |
| Width 7 seed 779 | +0.21 (+0.08 to +0.32) | +0.10 (-0.04 to +0.24) | 4 of 7 | 4 | 4 | the queueing delay, the flow's arrival rate, the drop fraction, the mean queueing delay over 960 ms, the least RTT ratio over 960 ms, the window |
| Width 7 seed 818 | +0.18 (+0.05 to +0.29) | +0.11 (-0.02 to +0.23) | 4 of 7 | 4 | 4 | the flow's arrival rate, the mean RTT ratio over 240 ms, the ACK path's mean queueing delay over 960 ms, the mean drop fraction over 240 ms, the least random loss rate over 240 ms, the window |

- The frozen decoder fed latents rebuilt from the formulas, reported and
  deciding nothing: R^2 of the decision's change -0.76 for seed 128, -0.67
  for seed 133, -1.71 for seed 368, -0.57 for seed 419, -1.56 for seed
  487, -1.64 for seed 614, -0.23 for seed 624, -1.27 for seed 732, -0.95
  for seed 745, -1.79 for seed 779 and -1.13 for seed 818, against -0.74,
  -0.53, -1.51, -0.46, -1.43, -1.46, -0.22, -0.78, -0.85, -1.33 and -1.23
  with the window alone.
- Seed 368's four directions reach R^2 0.52, 0.25, 0.38 and 0.32 of
  ceilings 0.61, 0.25, 0.24 and 0.37. Two of its formulas read the
  window. After varimax it recovers 2 of its 6 directions.
- Seed 419's three directions reach R^2 0.56, 0.21 and 0.14 of ceilings
  0.61, 0.15 and 0.12. One of its formulas reads the window. After
  varimax it recovers 1 of its 5 directions.
- Seed 487's six directions reach R^2 0.46, 0.48, 0.22, 0.44, 0.33 and
  0.12 of ceilings 0.56, 0.56, 0.18, 0.22, 0.31 and 0.13; its seventh
  has a ceiling of 0, so the path's features explain none of it. Two
  of its formulas read the window, and one is a straight line in the
  mean queueing delay over 240 ms. After varimax it recovers none of its
  4 directions.
- Seed 614's five directions reach R^2 0.22, 0.50, 0.22, 0.61 and 0.23
  of ceilings 0.10, 0.39, 0.11, 0.72 and 0.14. Three of the five have
  ceilings of 0.10 to 0.14, so the path's features explain little of
  them; the two strong ones read the RTT ratio, the mean queueing delay
  over 240 ms, the flow's highest arrival rate and the most normalized
  power over 960 ms. One of its formulas reads the window. After
  varimax it recovers 2 of its 5 directions.
- Seed 624, the first hit at width 10, has seven directions that reach
  R^2 0.18, 0.20, 0.49, 0.20, 0.45, 0.20 and 0.41 of ceilings 0.12,
  0.24, 0.53, 0.21, 0.38, 0.25 and 0.48; its other three have ceilings
  below 0.1. Its seven formulas are 5 distinct ones, and none reads the
  window. After varimax it recovers 3 of its 6 directions.
- Seed 732's seven directions reach R^2 0.47, 0.40, 0.37, 0.29, 0.20, 0.11
  and 0.32 of ceilings 0.31, 0.42, 0.29, 0.26, 0.16, 0.13 and 0.19, every
  direction it has. The sixth clears its bar narrowly: R^2 0.111 where
  0.106 is needed. Its seven formulas are 4 distinct ones; every one reads
  the highest receive rate over 960 ms, and three read the window. After
  varimax it recovers 3 of its 5 directions.
- Seed 745's three directions reach R^2 0.37, 0.22 and 0.32 of ceilings
  0.37, 0.16 and 0.39; its other four have ceilings below 0.1. The third
  clears its bar narrowly: R^2 0.321 where 0.311 is needed. Its three
  formulas are 3 distinct ones, the fewest the rule allows. Each reads the
  queueing delay; two read the flow's mean queue over 960 ms, one the ACK
  path's mean queueing delay over 240 ms and one the window. After varimax
  it recovers 2 of its 4 directions.
- Seed 779's four directions reach R^2 0.46, 0.67, 0.45 and 0.47 of
  ceilings 0.28, 0.75, 0.36 and 0.36; its other three have ceilings below
  0.1. Its four formulas are 4 distinct ones. Three read the queueing
  delay, two the flow's arrival rate, two the drop fraction and two the
  window, and one reads the mean queueing delay and the least RTT ratio
  over 960 ms. After varimax it recovers 2 of its 6 directions.
- Seed 818's four directions reach R^2 0.33, 0.53, 0.23 and 0.16 of
  ceilings 0.21, 0.60, 0.13 and 0.16; its other three have ceilings below
  0.1. Its four formulas are 4 distinct ones. Every one reads the flow's
  arrival rate and the mean RTT ratio over 240 ms; two read the window,
  one the ACK path's mean queueing delay over 960 ms and one the mean drop
  fraction and the least random loss rate over 240 ms. After varimax it
  recovers 2 of its 5 directions.
- Every formula of the first four hits reads a feature taken over past
  steps (a mean, least or most over 240 or 960 ms), and so do five of seed
  487's six, whose other reads only the flow's arrival rate and the
  window, and all five of seed 614's, all seven of seed 624's, all seven
  of seed 732's, all three of seed 745's and all four of seed 818's, but
  only one of seed 779's four; its other three read only the present
  queueing delay, flow's arrival rate, drop fraction and window. A
  campaign keeps those features beside its strided steps, so net1 can
  learn the formulas ([architecture.md](architecture.md#fitted-formulas)).
- Trained well but not decomposed: in the first batch, BBRv3's width 7
  seed 104; in the second, width 10 seeds 111, 115, 116 and 122 and width
  7 seeds 115, 116 and 121; in the third, width 10 seed 138 and width 7
  seeds 129 and 138; in the fourth, width 7 seed 147, which recovers 3
  of its 7 directions along its axes; in the fifth, width 10 seeds 157
  and 171 and width 7 seeds 157, 162 and 164. Along its axes, width 10
  seed 171 has one direction to recover (ceiling 0.28), recovered by one
  formula (R^2 0.26), too few formulas to decompose. In the sixth, width
  10 seeds 174, 175, 176, 181 and 182 and width 7 seeds 175 and 182.
  Along its axes, width 7 seed 182 has two directions to recover: one is
  recovered (R^2 0.50 of a ceiling of 0.51), the other falls just short
  (0.137 where 0.138 is needed, of a ceiling of 0.17), and two formulas
  would be too few to decompose. In the seventh, width 10 seeds 191,
  193, 199 and 201 and width 7 seeds 199 and 200. Along its axes, width
  7 seed 200 recovers 3 of its 5 directions with 3 formulas; the other
  two reach R^2 0.02 and 0.16 of ceilings 0.12 and 0.26. In the eighth,
  width 10 seeds 206, 209, 210 and 220. Along its axes, width 10 seed
  206 has 4 directions to recover and recovers 3 with 3 formulas (R^2
  0.20, 0.20 and 0.69 of ceilings 0.12, 0.13 and 0.58); the fourth
  reaches 0.15 where 0.20 is needed, of a ceiling of 0.25. Its formulas
  read the mean queueing delay over 240 ms, the least RTT ratio, the
  least receive rate and the most capacity over 960 ms, and the window.
  In the ninth, width 10 seed 235 and width 7 seed 227. In the tenth,
  width 10 seeds 242, 247 and 252 and width 7 seeds 242, 245, 247, 250
  and 252. After varimax, width 7 seed 245 has two directions to
  recover: one is recovered (R^2 0.37 of a ceiling of 0.42), the other
  reaches 0.27 where 0.50 is needed, of a ceiling of 0.63, and two
  formulas would be too few to decompose. In the eleventh, width 10
  seed 256 and width 7 seeds 256, 257, 260 and 261. In the twelfth,
  width 10 seed 278 and width 7 seed 283. In the thirteenth, width 10
  seeds 289 and 298 and width 7 seeds 292, 296 and 300. Along its axes,
  width 7 seed 296 recovers 3 of its 4 directions with 3 formulas (R^2
  0.32, 0.37 and 0.15 of ceilings 0.36, 0.25 and 0.18); the fourth
  reaches 0.34 where 0.49 is needed, of a ceiling of 0.62. Its formulas
  read the flow's highest arrival rate over 240 ms, the queueing delay,
  and the least buffer fill, mean normalized power and least drop
  fraction over 960 ms. In the fourteenth, width 10 seeds 310 and 315
  and width 7 seeds 308 and 315. Along its axes, width 7 seed 315
  recovers 5 of its 6 directions with 3 formulas (R^2 0.43, 0.39, 0.17,
  0.22 and 0.38 of ceilings 0.38, 0.20, 0.14, 0.24 and 0.37); the sixth
  reaches 0.25 where 0.35 is needed, of a ceiling of 0.44. Its formulas
  read the queueing delay on the ACK path, the flow's arrival rate, the
  window, the drop fraction, and the least RTT ratio and the flow's
  mean queue over 960 ms. After varimax, width 7 seed 308 recovers 3 of
  its 4 directions with 3 formulas (R^2 0.14, 0.28 and 0.35 of ceilings
  0.17, 0.34 and 0.34); the fourth reaches 0.25 where 0.37 is needed, of
  a ceiling of 0.46. Its formulas read the RTT ratio and its mean over
  960 ms, the flow's mean arrival rate over 960 ms, the mean queueing
  delay over 240 ms and the window. In the fifteenth, width 10 seeds
  317, 320 and 321 and width 7 seeds 323 and 325. In the sixteenth,
  width 10 seeds 340, 342, 343 and 346 and width 7 seeds 336, 342 and
  343. After varimax, width 10 seed 340 recovers 3 of its 5 directions
  with 3 formulas, and width 7 seed 342 recovers 1 of its 2 (R^2 0.34
  of a ceiling of 0.34; the other reaches 0.06 of 0.12). In the
  seventeenth, width 10 seeds 352, 353, 355, 358 and 364 and width 7
  seeds 352, 355 and 357. Along its axes, width 10 seed 355 recovers 3
  of its 5 directions with 3 formulas (R^2 0.35, 0.28 and 0.53 of
  ceilings 0.38, 0.16 and 0.61); the other two reach 0.22 and 0.31 of
  0.37 and 0.45. Width 7 seed 357 recovers both of its directions along
  its axes (R^2 0.25 and 0.45 of ceilings 0.11 and 0.49) with 2
  formulas, 1 of them distinct, too few to decompose. In the
  eighteenth, width 10 seeds 366 and 370 and width 7 seed 374. In the
  nineteenth, width 10 seeds 381, 386 and 396 and width 7 seeds 383,
  384, 394 and 396. Along its axes, width 7 seed 394 recovers 3 of its 4
  directions with 3 formulas, 2 of them distinct (R^2 0.53, 0.42 and
  0.55 of ceilings 0.62, 0.48 and 0.60); the fourth reaches 0.10 where
  0.25 is needed, of a ceiling of 0.31. Its formulas read the queueing
  delay, the window, the most load factor over 960 ms, the flow's
  arrival rate and the mean capacity over 960 ms. The twentieth has
  none; its width 7 seed 400 comes closest, at +0.07 (-0.102 to +0.22)
  with a competing flow. In the twenty-first, width 10 seed 419, which
  recovers 2 of its 9 directions along its axes. In the twenty-second,
  width 10 seed 435 and width 7 seeds 431, 441 and 442. After varimax,
  width 7 seed 441 recovers 3 of its 6 directions with 3 formulas. In
  the twenty-third, width 10 seeds 445, 451 and 458 and width 7 seed
  460. Width 7 seed 460 (+0.17, +0.03 to +0.29 alone; +0.09, -0.05 to
  +0.22 with a competing flow) recovers all 3 of its directions along
  its axes (R^2 0.44, 0.56 and 0.40 of ceilings 0.46, 0.64 and 0.48)
  with 3 formulas, 2 of them distinct (two correlate above 0.9), one
  too few. They read the mean drop fraction over 960 ms, the mean
  queueing delay over 240 ms, the receive rate, the highest arrival rate
  of all flows over 960 ms and the least RTT ratio over 960 ms; none
  reads the window. In the twenty-fourth, width 10 seeds 462, 468, 472
  and 474 and width 7 seeds 466, 468 and 476. Width 7 seed 468 (+0.21,
  +0.06 to +0.32 alone; +0.09, -0.04 to +0.21 with a competing flow)
  recovers 3 of its 4 directions along its axes (R^2 0.24, 0.55 and
  0.65 of ceilings 0.24, 0.65 and 0.71) with 3 formulas, 2 of them
  distinct; the fourth reaches 0.06 where 0.09 is needed, of a ceiling
  of 0.11. The three read the mean queueing delay over 240 ms, the least
  queueing delay over 960 ms and the highest receive rate over 960 ms;
  none reads the window. After varimax it recovers 4 of its 6
  directions with 4 formulas. In the twenty-fifth, width 10 seeds 477,
  478, 480 and 482 and width 7 seeds 477 and 480, beside the hit. Width
  10 seed 478 (+0.19, +0.02 to +0.31 alone; +0.10, -0.04 to +0.23 with a
  competing flow) recovers 3 of its 4 directions along its axes (R^2
  0.44, 0.43 and 0.24 of ceilings 0.37, 0.47 and 0.25) with 3 formulas;
  the fourth reaches 0.13 where 0.16 is needed, of a ceiling of 0.20.
  The three read the RTT ratio, the window, the flow's arrival rate, the
  least BDP over 960 ms, the least free buffer over 240 ms and the
  highest flow queue over 960 ms. In the twenty-sixth, width 10 seed 508
  and width 7 seed 497; along their axes they recover 2 and 3 of their 5
  directions. In the twenty-seventh, width 10 seed 512, which recovers
  none of its 10 directions on either basis, and width 7 seed 513
  (+0.24, +0.16 to +0.32 alone; +0.06, -0.09 to +0.20 with a competing
  flow), which recovers all 3 of its directions along its axes (R^2
  0.50, 0.50 and 0.55 of ceilings 0.41, 0.44 and 0.56) with 3 formulas,
  2 of them distinct, one too few, and 2 of its 3 after varimax. Its
  formulas read the mean queueing delay over 240 ms, the least RTT ratio
  over 960 ms, the window, the highest arrival rate of all flows over
  960 ms and the mean receive rate over 960 ms. In the twenty-eighth,
  width 10 seeds 525, 533 and 535 and width 7 seeds 525, 529 and 535.
  Width 7 seed 535 (+0.27, +0.19 to +0.35 alone; +0.05, -0.06 to +0.16
  with a competing flow) recovers 4 of its 5 directions along its axes
  with 4 formulas, 3 of them distinct (R^2 0.19, 0.24, 0.39 and 0.23 of
  ceilings 0.23, 0.16, 0.48 and 0.16); the fifth reaches 0.09 where 0.18
  is needed, of a ceiling of 0.23. Its formulas read the flow's arrival
  rate, the window, the mean Little's-law delay over 240 ms, the least
  RTT ratio over 960 ms and the mean least queue over 960 ms. Width 10
  seed 535 recovers 4 of its 8 directions along its axes, and width 10
  seed 533 3 of its 7 after varimax. In the twenty-ninth, width 10 seed
  543 and width 7 seeds 542 and 555; along their axes they recover 2 of
  10, none of 6 and 1 of 5 of their directions. In the thirtieth, width
  10 seeds 567 and 572 and width 7 seeds 562 and 572; along their axes
  they recover 5 of 9, 5 of 9, none of 7 and 1 of 7 of their
  directions, and after varimax 3 of 7, 2 of 6, 1 of 6 and none of 7.
  In the thirty-first, width 7 seed 576 (+0.24, +0.14 to +0.34 alone;
  +0.07, -0.07 to +0.20 with a competing flow) recovers 1 of its 4
  directions along its axes and 5 of its 6 after varimax, with 5
  distinct formulas (R^2 0.36, 0.20, 0.44, 0.11 and 0.13 of ceilings
  0.43, 0.25, 0.44, 0.14 and 0.16); the sixth reaches 0.09 where 0.22 is
  needed, of a ceiling of 0.27. Its formulas read the flow's arrival
  rate, the mean RTT ratio over 960 ms, the window, the mean normalized
  power over 960 ms and the least capacity over 960 ms. In the
  thirty-second, width 10 seeds 594, 596 and 600 and width 7 seeds 590,
  596 and 599; along their axes they recover 1 of 10, 4 of 9, 1 of 9, 1
  of 7, 2 of 6 and 1 of 3 of their directions, and after varimax 1 of 8,
  3 of 8, 1 of 10, 1 of 7, 2 of 6 and 1 of 6. In the thirty-third,
  width 10 seeds 615 and 619 and width 7 seed 619, beside the hit; along
  their axes they recover none of 10, 2 of 6 and none of 7 of their
  directions, and after varimax 1 of 10, 1 of 8 and none of 7. In the
  thirty-fourth, width 7 seed 629 and width 10 seed 636, beside the hit;
  along their axes they recover none of 7 and 2 of 10 of their
  directions, and after varimax none of 5 and 1 of 8. In the
  thirty-fifth, width 7 seeds 645 and 651 and width 10 seeds 638 and
  647; along their axes they recover 3 of 6, 3 of 7, 1 of 9 and 3 of 4
  of their directions, and after varimax none of 6, 1 of 7, none of 8
  and 2 of 5. Width 10 seed 647 (+0.17, +0.02 to +0.29 alone; +0.12,
  -0.04 to +0.27 with a competing flow) falls one direction short along
  its axes: it recovers 3 of its 4 (R^2 0.24, 0.68 and 0.33 of ceilings
  0.25, 0.68 and 0.30) with 2 distinct formulas, and the fourth reaches
  0.26 where 0.29 is needed, of a ceiling of 0.36. Its formulas read the
  RTT ratio, the highest BDP over 960 ms, the mean free buffer over
  960 ms, the flow's highest arrival rate over 960 ms, the mean queueing
  delay over 240 ms and the window. In the thirty-sixth, width 7 seeds
  655 and 667 and width 10 seeds 655, 661 and 666; along their axes
  they recover 1 of 5, 3 of 7, none of 9, 1 of 6 and 5 of 9 of their
  directions, and after varimax 3 of 4, none of 6, none of 9, 1 of 8
  and 1 of 9. Width 7 seed 655 (+0.14, +0.00 to +0.27 alone; +0.12,
  -0.02 to +0.24 with a competing flow) falls one direction short after
  varimax: it recovers 3 of its 4 (R^2 0.42, 0.12 and 0.45 of ceilings
  0.13, 0.13 and 0.49) with 3 distinct formulas, and the fourth reaches
  0.13 where 0.46 is needed, of a ceiling of 0.58. Its three formulas
  read the flow's arrival rate, the mean queueing delay over 240 ms,
  the least RTT ratio over 960 ms, the flow's mean queue over 960 ms
  and the window. The thirty-seventh has none; its width 10 seed 670 comes
  closest, at +0.06 (-0.1001 to +0.21) with a competing flow. The
  thirty-eighth's one, width 10 seed 694 (+0.25, +0.19 to +0.31 alone;
  +0.06, -0.09 to +0.20 with a competing flow), recovers 4 of its 10
  directions along its axes and 2 of its 8 after varimax. The
  thirty-ninth's one, width 10 seed 704 (+0.23, +0.13 to +0.33 alone;
  +0.04, -0.09 to +0.16 with a competing flow), recovers 1 of its 10
  directions along its axes and none of its 10 after varimax. In the
  fortieth, width 7 seeds 719 and 724 and width 10 seeds 717, 722 and 724,
  beside the hit; along their axes they recover 2 of 7, none of 7, none of
  10, 2 of 5 and 2 of 7 of their directions, and after varimax none of 7,
  none of 6, none of 9, 1 of 4 and 2 of 9. In the forty-first, width 7
  seed 735 (+0.19, +0.04 to +0.31 alone; +0.05, -0.09 to +0.18 with a
  competing flow), beside the hit, recovers none of its 6 directions along
  its axes and 3 of its 5 after varimax. In the forty-second, width 7
  seeds 753, 759 and 763 and width 10 seed 753; along their axes they
  recover 1 of 6, 3 of 5, 1 of 7 and 2 of 9 of their directions, and after
  varimax none of 6, 2 of 4, none of 6 and none of 9. In the forty-third,
  width 7 seed 770 and width 10 seeds 766, 774 and 777, beside the hit;
  along their axes they recover none of 4, none of 10, 5 of 9 and 2 of 4
  of their directions, and after varimax none of 6, none of 10, 2 of 8 and
  2 of 7. In the forty-fourth, only width 7 seed 786; along its axes it
  recovers 3 of its 7 directions, and after varimax none of its 4. In the
  forty-fifth, width 7 seed 798 and width 10 seeds 797, 799, 803, 805 and
  806; along their axes they recover 1 of 7, 2 of 4, none of 10, 3 of 10,
  2 of 10 and 2 of 7 of their directions, and after varimax 2 of 4, 1 of
  8, none of 10, 1 of 10, none of 10 and 3 of 7. In the forty-sixth, width
  10 seeds 815 and 818, beside the hit; along their axes they recover 1 of
  3 and 2 of 10 of their directions, and after varimax 1 of 5 and 1 of 10.
- Neither, but close: the eighth batch's width 7 seed 211 (+0.03, -0.14
  to +0.19 with a competing flow) recovers 4 of its 5 directions along
  its axes with 3 formulas; the fifth reaches R^2 0.47 where 0.49 is
  needed, of a ceiling of 0.62. The tenth's width 7 seed 246 (-0.21,
  -0.45 to +0.02 with a competing flow) recovers 3 of its 4 directions
  after varimax with 3 formulas (R^2 0.31, 0.32 and 0.54 of ceilings
  0.20, 0.23 and 0.65); the fourth reaches 0.130 where 0.146 is needed,
  of a ceiling of 0.18. Its formulas read the most RTT ratio over
  240 ms, the window and the flow's arrival rate. The twelfth's width 7
  seed 284 misses on both by a little: with a competing flow it reaches
  +0.03 (-0.11 to +0.16), and along its axes it recovers both of its
  directions (R^2 0.09 and 0.23 of ceilings 0.11 and 0.21) with 2
  formulas, one too few. They read the window, the flow's and all flows'
  highest arrival rate over 960 ms, and the least normalized power and
  Little's-law delay over 240 ms. Along their axes, the twelfth's width
  7 seeds 271 and 279 each recover all but one direction (2 of 3 with 2
  formulas, 1 of 2 with 1); the last reaches R^2 0.03 of a ceiling of
  0.29, and 0.21 of 0.34. Along its axes, the thirteenth's width 10 seed
  288 (-0.02, -0.22 to +0.17 with a competing flow) recovers 4 of its 5
  directions with 4 formulas (R^2 0.24, 0.24, 0.35 and 0.19 of ceilings
  0.19, 0.20, 0.19 and 0.11); the fifth reaches 0.15 where 0.25 is
  needed, of a ceiling of 0.31. Its formulas read the window, the least
  Little's-law delay over 960 ms, the flow's least arrival rate over
  240 ms, the mean queueing delay over 960 ms and the drop fraction.
  The thirteenth's width 7 seed 293 (+0.02, -0.13 to +0.17 with a
  competing flow) recovers all 3 of its directions along its axes (R^2
  0.32, 0.38 and 0.35 of ceilings 0.37, 0.28 and 0.17) with 2 formulas,
  one too few; they read the least queueing delay over 960 ms, the most
  Little's-law delay and BDP over 240 ms and the flow's arrival rate.
  Along its axes, the fourteenth's width 10 seed 306 (-0.17, -0.37 to
  +0.03 with a competing flow) recovers 5 of its 6 directions with 4
  formulas (R^2 0.51, 0.49, 0.19, 0.22 and 0.56 of ceilings 0.62, 0.61,
  0.23, 0.22 and 0.59); the sixth reaches 0.09 where 0.15 is needed, of
  a ceiling of 0.19. Its formulas read the mean Little's-law delay over
  960 ms, the mean RTT ratio over 240 and 960 ms, the least receive rate
  over 240 ms, the window and the mean drop fraction over 240 ms. The
  fourteenth's width 7 seed 307 (+0.06, -0.10 to +0.20 with a competing
  flow) recovers both of its directions along its axes (R^2 0.65 and
  0.15 of ceilings 0.75 and 0.11) with 2 formulas, one too few; they
  read the mean normalized in-flight data over 240 ms, the mean queueing
  delay over 960 ms and the window. The fifteenth's width 7 seed 321
  (-0.08, -0.29 to +0.10 with a competing flow) recovers 6 of its 7
  directions along its axes with 6 formulas (R^2 0.19, 0.41, 0.32,
  0.41, 0.18 and 0.28 of ceilings 0.20, 0.44, 0.37, 0.38, 0.13 and
  0.34); the seventh reaches 0.01 where 0.09 is needed, of a ceiling of
  0.11. Its formulas read the RTT ratio, its least and most over 960 ms,
  the receive rate, the window and the flow's mean queue over 960 ms.
  The fifteenth's width 7 seed 332 (-0.01, -0.17 to +0.14 with a
  competing flow) recovers its one direction along its axes with one
  formula, and 2 of its 3 after varimax with 2; the third reaches R^2
  -0.01 of a ceiling of 0.13. The sixteenth's width 7 seed 347 (-0.04,
  -0.21 to +0.13 with a competing flow) recovers 4 of its 5 directions
  along its axes with 4 formulas (R^2 0.24, 0.37, 0.52 and 0.43 of
  ceilings 0.15, 0.18, 0.58 and 0.44); the fifth reaches 0.085 where
  0.092 is needed, of a ceiling of 0.115. Its formulas read the flow's
  arrival rate, the least queueing delay over 960 ms, the window, the
  mean RTT ratio over 960 ms, the mean least queue over 960 ms and the
  highest arrival rate of all flows over 960 ms. Along their axes, the
  sixteenth's width 7 seed 339 recovers 2 of its 3 directions with 2
  formulas (the third reaches R^2 0.07 of a ceiling of 0.10), and its
  width 10 seed 337 and width 7 seed 334 each recover their one
  direction with one formula, too few to decompose. The seventeenth's
  width 7 seed 364 (+0.05, -0.102 to +0.21 with a competing flow)
  recovers 3 of its 4 directions along its axes with 3 formulas, 2 of
  them distinct (R^2 0.29, 0.38 and 0.28 of ceilings 0.35, 0.27 and
  0.28); the fourth reaches 0.17 where 0.24 is needed, of a ceiling of
  0.30. They read the least Little's-law delay over 240 ms, the flow's
  mean arrival rate over 240 ms, the least share of cross traffic over
  240 ms, the window and the buffer. The seventeenth's width 7 seed 354
  (-0.04, -0.23 to +0.14 with a competing flow) recovers both of its
  directions along its axes (R^2 0.37 and 0.45 of ceilings 0.36 and
  0.48) with 2 formulas, one too few; they read the least queueing delay
  over 960 ms, the mean queueing delay over 240 ms, the window and the
  flow's arrival rate. Along its axes, the eighteenth's width 10 seed
  371 (-0.02, -0.18 to +0.12 with a competing flow) recovers 6 of its 7
  directions with 5 distinct formulas (R^2 0.33, 0.12, 0.44, 0.28, 0.33
  and 0.51 of ceilings 0.26, 0.13, 0.34, 0.22, 0.40 and 0.53); the
  seventh reaches 0.088 where 0.094 is needed, of a ceiling of 0.12. Its
  formulas read the mean and least queueing delay over 960 ms, the
  highest arrival rate of all flows over 960 ms, the least RTT ratio,
  BDP, free buffer and random drop fraction over 960 ms, and the window.
  Along their axes, the eighteenth's width 10 seed 372 (+0.00, -0.16 to
  +0.16) recovers 3 of its 4 directions with 3 formulas (the fourth
  reaches 0.088 where 0.093 is needed, of 0.12), and its width 7 seeds
  377 (-0.08, -0.26 to +0.09) and 380 (-0.20, -0.41 to +0.00) each
  recover 4 of their 5 with 3 distinct formulas (the fifth reaches 0.19
  of 0.34, and 0.01 of 0.24). Along its axes, the nineteenth's width 7
  seed 381 (-0.13, -0.31 to +0.05 with a competing flow) recovers 3 of
  its 4 directions with 3 formulas, 2 of them distinct (R^2 0.46, 0.50
  and 0.19 of ceilings 0.33, 0.32 and 0.12); the fourth reaches 0.17
  where 0.29 is needed, of a ceiling of 0.36. Its formulas read the
  queueing delay, the receive rate and the window. Along its axes, the
  twentieth's width 7 seed 407 (-0.02, -0.19 to +0.14 with a competing
  flow) recovers 3 of its 4 directions with 3 formulas (R^2 0.11, 0.35
  and 0.22 of ceilings 0.13, 0.35 and 0.22); the fourth reaches 0.03
  where 0.08 is needed, of a ceiling of 0.10. Its formulas read the mean
  queueing delay over 240 and 960 ms, the drop fraction, the flow's
  arrival rate and the window. The twenty-first's width 7 seed 428
  (-0.04, -0.22 to +0.13 with a competing flow) recovers all 3 of its
  directions along its axes (R^2 0.26, 0.24 and 0.21 of ceilings 0.13,
  0.16 and 0.21) with 3 formulas, 2 of them distinct, one too few. They
  read the mean Little's-law delay over 240 ms, the window, the least
  RTT ratio over 960 ms and the flow's arrival rate. The
  twenty-second's width 7 seed 433 (-0.02, -0.15 to +0.10 with a
  competing flow) recovers 4 of its 5 directions along its axes with 4
  formulas (R^2 0.27, 0.18, 0.68 and 0.30 of ceilings 0.20, 0.16, 0.69
  and 0.30); the fifth reaches 0.09 where 0.14 is needed, of a ceiling
  of 0.17. Its formulas read the mean queueing delay over 240 ms, the
  flow's arrival rate, the window, the most fair share over 960 ms and
  the least RTT ratio over 960 ms. The twenty-third's width 10 seed 450
  (+0.04, -0.12 to +0.18 with a competing flow) recovers 3 of its 4
  directions along its axes with 3 formulas (R^2 0.31, 0.14 and 0.44 of
  ceilings 0.38, 0.14 and 0.51); the fourth reaches 0.15 where 0.26 is
  needed, of a ceiling of 0.32. Its formulas read the window, the
  flow's most arrival rate over 240 ms, the most RTT ratio over 960 ms
  and the RTT ratio. The twenty-fourth's width 7 seed 463 (-0.09, -0.29
  to +0.10 with a competing flow) recovers 3 of its 4 directions along
  its axes (R^2 0.36, 0.35 and 0.44 of ceilings 0.39, 0.29 and 0.45)
  with 3 formulas, all correlated above 0.9 and so 1 distinct; the
  fourth reaches 0.37 where 0.41 is needed, of a ceiling of 0.52. Its
  formulas read the RTT ratio and its mean over 960 ms, the window and
  the mean capacity and fair share over 240 ms. The twenty-fifth's width
  10 seed 490 (+0.02, -0.13 to +0.15 with a competing flow) recovers 4
  of its 5 directions along its axes (R^2 0.57, 0.51, 0.26 and 0.22 of
  ceilings 0.65, 0.35, 0.17 and 0.11) with 4 formulas, 3 of them
  distinct; the fifth reaches 0.31 where 0.39 is needed, of a ceiling of
  0.49. Its formulas read the highest receive rate over 960 ms, the mean
  queueing delay over 240 ms, the window, the mean buffer fill and flow
  queue over 960 ms and the BDP. The twenty-sixth's width 10 seed 499
  (+0.00, -0.16 to +0.16 with a competing flow) recovers 6 of its 7
  directions along its axes with 6 formulas (R^2 0.44, 0.34, 0.27, 0.55,
  0.53 and 0.33 of ceilings 0.40, 0.24, 0.14, 0.50, 0.48 and 0.35); the
  seventh reaches 0.04 where 0.29 is needed, of a ceiling of 0.37. Its
  formulas read the flow's highest arrival rate over 240 ms, the RTT
  ratio and its mean over 960 ms, the least queueing delay on the ACK
  path over 240 ms, the least sending ratio over 960 ms and the window.
  The twenty-sixth's width 7 seed 507 (-0.03, -0.21 to +0.13 with a
  competing flow) recovers 4 of its 5 directions along its axes (R^2
  0.45, 0.43, 0.43 and 0.11 of ceilings 0.53, 0.37, 0.32 and 0.14) with
  4 formulas, 3 of them distinct; the fifth reaches 0.15 where 0.20 is
  needed, of a ceiling of 0.25. Its formulas read the RTT ratio, its
  least over 240 ms and most over 960 ms, the receive rate and the
  window. After varimax, the twenty-sixth's width 7 seed 500 (-0.00,
  -0.21 to +0.18 with a competing flow) recovers 3 of its 4 directions
  with 3 formulas (R^2 0.36, 0.29 and 0.49 of ceilings 0.11, 0.25 and
  0.56); the fourth reaches 0.22 where 0.25 is needed, of a ceiling of
  0.31. Its formulas read the flow's arrival rate and its least over
  960 ms, the least RTT ratio over 960 ms, the window, the highest
  arrival rate of all flows over 960 ms and the mean RTT ratio over
  240 ms. The twenty-seventh's width 10 seed 511 (+0.04, -0.13 to +0.20
  with a competing flow) recovers 4 of its 5 directions along its axes
  with 4 formulas (R^2 0.43, 0.44, 0.47 and 0.31 of ceilings 0.50, 0.45,
  0.15 and 0.33); the fifth reaches 0.21 where 0.26 is needed, of a
  ceiling of 0.32. Its formulas read the most free buffer over 960 ms,
  the mean queueing delay over 240 ms, the least RTT ratio over 960 ms
  and the window. The twenty-seventh's width 7 seed 516 (-0.02, -0.17
  to +0.13) recovers 4 of its 5 directions along its axes with 4
  formulas (R^2 0.36, 0.21, 0.15 and 0.10 of ceilings 0.40, 0.15, 0.14
  and 0.11); the fifth reaches 0.45 where 0.53 is needed, of a ceiling
  of 0.66. Its formulas read the flow's arrival rate, the RTT ratio and
  the window. Along their axes, the twenty-seventh's width 10 seed 523
  (-0.15, -0.34 to +0.02) recovers 3 of its 4 directions with 3
  formulas (the fourth reaches 0.25 where 0.27 is needed, of 0.34), and
  its width 7 seed 520 (-0.02, -0.21 to +0.13) 2 of its 3 with 2 (the
  third reaches 0.05 of 0.11). The thirtieth's width 7 seed 566 (-0.01,
  -0.18 to +0.15 with a competing flow) recovers 2 of its 3 directions
  on either basis: along its axes with 2 formulas, correlated above 0.9
  and so 1 distinct (R^2 0.51 and 0.55 of ceilings 0.38 and 0.55), the
  third reaching 0.04 where 0.11 is needed, of a ceiling of 0.14; after
  varimax with 2 formulas (R^2 0.38 and 0.38 of ceilings 0.30 and
  0.38), the third reaching 0.09 where 0.10 is needed, of 0.13. The
  recovered formulas read the mean queueing delay over 240 and 960 ms
  and the mean queueing delay on the ACK path over 240 ms. The
  thirtieth's width 7 seed 557 (-0.12, -0.31 to +0.06 with a competing
  flow) recovers both of its directions along its axes (R^2 0.38 and
  0.36 of ceilings 0.39 and 0.34) with 2 formulas, one too few; they
  read the RTT ratio, the window, the receive rate and the highest
  arrival rate of all flows over 960 ms. The thirty-first's width 7
  seed 577 (+0.04, -0.11 to +0.17 with a competing flow) recovers both
  of its directions after varimax (R^2 0.48 and 0.44 of ceilings 0.46
  and 0.51) with 2 formulas, one too few; they read the RTT ratio, the
  flow's arrival rate and the window. The thirty-third's width 7 seed
  611 (-0.23, -0.50 to +0.02 with a competing flow) recovers 2 of its 3
  directions after varimax with 2 formulas (R^2 0.11 and 0.40 of
  ceilings 0.10 and 0.47); the third reaches 0.11 where 0.27 is needed,
  of a ceiling of 0.34. Its formulas read the mean arrival rate of all
  flows over 240 ms, the mean BDP and fair share over 960 ms, the least
  and mean queueing delay over 960 ms and the window. The
  thirty-fourth's width 10 seed 635 (-0.04, -0.22 to +0.13 with a
  competing flow) recovers 6 of its 7 directions along its axes with 6
  distinct formulas (R^2 0.35, 0.22, 0.35, 0.13, 0.17 and 0.24 of
  ceilings 0.31, 0.26, 0.26, 0.11, 0.18 and 0.11); the seventh reaches
  0.21 where 0.42 is needed, of a ceiling of 0.52. Its formulas read the
  highest departure rate over 960 ms, the mean queueing delay over
  240 ms, the least queueing delay over 960 ms, the flow's arrival rate,
  the mean drop fraction over 240 ms, the mean standing queue over
  960 ms and the window. The thirty-fourth's width 7 seed 633 (+0.00,
  -0.16 to +0.16 with a competing flow) recovers all 4 of its directions
  along its axes (R^2 0.24, 0.19, 0.22 and 0.19 of ceilings 0.20, 0.18,
  0.17 and 0.14) with 2 distinct formulas, one too few; they read the
  flow's highest arrival rate over 240 ms and the most RTT ratio over
  960 ms. The thirty-fifth's width 7 seed 637 (-0.04, -0.24 to +0.14
  with a competing flow) recovers 3 of its 4 directions along its axes
  with 2 distinct formulas (R^2 0.54, 0.27 and 0.23 of ceilings 0.60,
  0.12 and 0.26); the fourth reaches 0.10 where 0.12 is needed, of a
  ceiling of 0.15. Its formulas read the RTT ratio, the highest
  queueing delay over 960 ms, the mean queueing delay over 240 ms, the
  highest arrival rate of all flows over 960 ms and the least sending
  ratio over 240 ms. Its width 7 seed 652 (-0.17, -0.37 to +0.02)
  recovers 1 of its 2 (the second reaches 0.01 of 0.13), and its width
  10 seed 644 (-0.02, -0.17 to +0.12) its one direction (R^2 0.48 of a
  ceiling of 0.50) with one formula, too few. The thirty-sixth's width
  10 seed 659 (-0.26, -0.53 to -0.01 with a competing flow) recovers 4
  of its 5 directions along its axes with 4 distinct formulas (R^2
  0.36, 0.42, 0.19 and 0.19 of ceilings 0.24, 0.25, 0.22 and 0.13); the
  fifth reaches 0.18 where 0.28 is needed, of a ceiling of 0.35. Its
  formulas read the flow's arrival rate, the ACK path's mean queueing
  delay over 960 ms, the flow's mean queue over 960 ms, the highest BDP
  over 240 ms, the highest departure rate over 960 ms and the window.
  Its width 7 seed 661 (-0.06, -0.23 to +0.10) recovers both of its
  directions along its axes (R^2 0.31 and 0.39 of ceilings 0.17 and
  0.13) with one distinct formula, too few. The thirty-seventh's width 10
  seed 669 (+0.02, -0.15 to +0.17 with a competing flow) recovers 6 of its
  7 directions along its axes with 6 distinct formulas (R^2 0.37, 0.16,
  0.35, 0.39, 0.17 and 0.19 of ceilings 0.45, 0.16, 0.38, 0.32, 0.18 and
  0.24); the seventh reaches 0.31 where 0.33 is needed, of a ceiling of
  0.42. Its formulas read the flow's highest arrival rate over 240 ms, the
  mean queueing delay over 960 ms, the window, the base RTT, the RTT ratio
  and the highest arrival rate of all flows over 960 ms. Its width 7 seed
  679 (+0.04, -0.14 to +0.20) recovers 3 of its 4 directions along its
  axes with 3 distinct formulas (R^2 0.20, 0.20 and 0.58 of ceilings 0.21,
  0.17 and 0.59); the fourth reaches 0.05 where 0.17 is needed, of a
  ceiling of 0.21. Its width 7 seed 677 (-0.08, -0.30 to +0.12) recovers 3
  of its 4 directions after varimax with 3 distinct formulas (R^2 0.49,
  0.20 and 0.35 of ceilings 0.39, 0.18 and 0.42); the fourth reaches 0.06
  where 0.09 is needed, of a ceiling of 0.11. Its width 7 seed 671 (-0.01,
  -0.19 to +0.16) recovers its one direction along its axes (R^2 0.49 of a
  ceiling of 0.48) with one formula, too few. The thirty-eighth's width 7
  seed 690 (+0.03, -0.14 to +0.19 with a competing flow) recovers 2 of its
  3 directions along its axes with 2 distinct formulas (R^2 0.42 and 0.19
  of ceilings 0.40 and 0.12); the third reaches 0.02 where 0.21 is needed,
  of a ceiling of 0.26. The thirty-ninth's width 7 seed 704 (-0.06, -0.25
  to +0.11 with a competing flow) recovers 2 of its 3 directions along its
  axes with 2 distinct formulas (R^2 0.48 and 0.41 of ceilings 0.47 and
  0.39); the third reaches 0.31 where 0.32 is needed, of a ceiling of
  0.40. The forty-second's width 7 seed 752 (-0.01, -0.19 to +0.16 with a
  competing flow) recovers 2 of its 3 directions after varimax with 2
  distinct formulas (R^2 0.19 and 0.27 of ceilings 0.23 and 0.29); the
  third reaches 0.40 where 0.43 is needed, of a ceiling of 0.53. Its
  formulas read the mean normalized in-flight data and receive rate over
  240 ms, the highest departure rate, least queueing delay and most RTT
  ratio over 960 ms, and the window. Along its axes it recovers 4 of its 6
  directions with 3 distinct formulas. The forty-fourth's width 7 seed 791
  (-0.04, -0.25 to +0.15 with a competing flow) recovers 2 of its 3
  directions along its axes with 2 distinct formulas (R^2 0.17 and 0.38 of
  ceilings 0.14 and 0.25); the third reaches 0.07 where 0.09 is needed, of
  a ceiling of 0.12. They read the queueing delay, the window and the most
  Little's-law delay over 960 ms. Its width 10 seed 792 (-0.05, -0.21 to
  +0.11) recovers all 3 of its directions along its axes (R^2 0.47, 0.42
  and 0.13 of ceilings 0.40, 0.11 and 0.10) with 2 distinct formulas, one
  too few, and 3 of its 5 after varimax with 3. Its width 7 seed 796
  (+0.03, -0.13 to +0.19) recovers 1 of its 2 directions along its axes;
  the second reaches R^2 0.04 of a ceiling of 0.14. The forty-fifth's
  width 7 seed 802 (-0.17, -0.40 to +0.05 with a competing flow) recovers
  4 of its 5 directions along its axes with 4 distinct formulas (R^2 0.19,
  0.39, 0.20 and 0.49 of ceilings 0.15, 0.29, 0.17 and 0.44); the fifth
  reaches 0.11 where 0.20 is needed, of a ceiling of 0.25. They read the
  flow's arrival rate, the flow's highest queue over 240 ms and the
  window. Its width 7 seed 801 (+0.03, -0.12 to +0.16) recovers 2 of its 3
  directions along its axes with 2 distinct formulas (R^2 0.18 and 0.56 of
  ceilings 0.11 and 0.70); the third reaches 0.42 where 0.47 is needed, of
  a ceiling of 0.59. Its width 7 seed 803 (+0.05, -0.15 to +0.23) recovers
  3 of its 4 directions along its axes (R^2 0.31, 0.21 and 0.31 of
  ceilings 0.37, 0.11 and 0.35) with 2 distinct formulas; the fourth
  reaches 0.08 where 0.13 is needed, of a ceiling of 0.16. The
  forty-sixth's width 7 seed 817 (+0.03, -0.14 to +0.19 with a competing
  flow) recovers 4 of its 5 directions after varimax with 4 distinct
  formulas (R^2 0.42, 0.43, 0.19 and 0.23 of ceilings 0.42, 0.36, 0.19 and
  0.29); the fifth reaches 0.151 where 0.153 is needed, of a ceiling of
  0.19. They read the queueing delay, the window, the highest arrival rate
  of all flows over 240 ms, the ACK path's highest queueing delay over 960
  ms, the mean drop fraction over 240 ms and the mean RTT ratio over 240
  and 960 ms.
- Decomposed but not trained well, all unresolved with a competing flow:
  the second batch's width 7 seed 109 (-0.09, -0.28 to +0.10), the
  third's width 10 seed 131 (-0.01, -0.20 to +0.16), which recovers all 6
  of its directions with 6 formulas, the fourth's width 7 seed 152
  (-0.03, -0.20 to +0.13), which recovers all 4 after varimax with 4
  formulas, and the sixth's width 7 seed 173 (+0.04, -0.104 to +0.17),
  which recovers all 3 after varimax with 3 formulas (R^2 0.43, 0.42
  and 0.15 of ceilings 0.52, 0.45 and 0.10). Its formulas read the mean
  queueing delay over 240 ms, the flow's highest arrival rate over 240 ms
  and the mean queueing delay on the ACK path over 960 ms. The
  twenty-second's width 10 seed 429 (-0.05, -0.28 to +0.14) recovers all
  4 of its directions along its axes with 3 distinct formulas (R^2 0.52,
  0.37, 0.43 and 0.64 of ceilings 0.48, 0.36, 0.35 and 0.78). They read
  the window, the RTT ratio, the most Little's-law delay over 240 ms,
  the flow's arrival rate, the drop fraction and the highest arrival
  rate of all flows over 960 ms. The twenty-sixth's width 7 seed 502
  (-0.01, -0.17 to +0.14) recovers all 3 of its directions along its
  axes with 3 formulas (R^2 0.15, 0.44 and 0.45 of ceilings 0.16, 0.42
  and 0.21). They read the most load factor over 960 ms, the RTT ratio
  and its mean over 960 ms, the mean receive rate over 960 ms and the
  window. The thirty-first's width 10 seed 581 (-0.17, -0.36 to +0.00)
  recovers all 3 of its directions along its axes with 3 formulas (R^2
  0.20, 0.19 and 0.29 of ceilings 0.18, 0.12 and 0.21). They read the
  flow's arrival rate, the most normalized power over 240 ms, the least
  queueing delay over 960 ms and the window. The forty-third's width 10
  seed 778 (+0.00, -0.16 to +0.15) recovers all 5 of its directions along
  its axes with 4 distinct formulas (R^2 0.23, 0.23, 0.58, 0.49 and 0.26
  of ceilings 0.28, 0.26, 0.65, 0.51 and 0.25). They read the mean
  queueing delay over 240 ms, the mean and least RTT ratio over 960 ms,
  the highest capacity over 960 ms and the mean least queue over 240 ms;
  none reads the window. The forty-fourth's width 10 seed 785 (+0.03,
  -0.14 to +0.18) recovers all 5 of its directions along its axes with 3
  distinct formulas (R^2 0.21, 0.27, 0.19, 0.55 and 0.28 of ceilings 0.16,
  0.14, 0.12, 0.65 and 0.34); the fifth clears its bar narrowly, R^2 0.275
  where 0.272 is needed. They read the mean RTT ratio over 960 ms, the
  mean queueing delay over 240 ms, the least normalized power over 240 ms
  and the flow's highest queue over 960 ms; none reads the window.
- Seed 229 of the ninth batch decomposes at both widths, along its axes,
  and neither is trained well. Width 10 (+0.24, +0.13 to +0.35 alone;
  +0.03, -0.14 to +0.18 with a competing flow) recovers all 4 of its
  directions with 4 formulas (R^2 0.15, 0.43, 0.20 and 0.32 of ceilings
  0.14, 0.43, 0.20 and 0.31). They read the queueing delay and its mean
  over 960 ms, the least BDP over 960 ms, the highest arrival rate of
  all flows at the bottleneck and the mean queueing delay on the ACK path
  over 240 ms, the random loss rate and the drop fraction; none reads the
  window. Width 7 (+0.29, +0.20 to +0.37 alone; -0.06, -0.25 to +0.13
  with a competing flow) recovers all 4 with 4 formulas (R^2 0.24, 0.35,
  0.54 and 0.09 of ceilings 0.20, 0.34, 0.51 and 0.10), three of which
  read the window.
- Seed 711 of the thirty-ninth batch also decomposes at both widths, along
  its axes, and neither is trained well. Width 7 (+0.27, +0.17 to +0.36
  alone; -0.08, -0.30 to +0.12 with a competing flow) recovers all 3 of
  its directions with 3 formulas (R^2 0.35, 0.44 and 0.26 of ceilings
  0.32, 0.41 and 0.23). They read the RTT ratio and its mean over 960 ms,
  the flow's highest arrival rate over 240 ms and the window. Width 10
  (+0.24, +0.16 to +0.32 alone; -0.01, -0.19 to +0.16 with a competing
  flow) recovers all 3 of its directions with 3 formulas (R^2 0.29, 0.29
  and 0.35 of ceilings 0.23, 0.13 and 0.24). They read the queueing delay,
  the mean queueing delay on the ACK path over 960 ms, the flow's mean
  queue over 960 ms and the window.
- Width 7 seed 251 of the tenth batch decomposes along its axes and
  falls below the margin with a competing flow (+0.32, +0.23 to +0.40
  alone; -0.34, -0.56 to -0.12 with a competing flow). It recovers all
  5 of its directions (R^2 0.66, 0.47, 0.54, 0.65 and 0.34 of ceilings
  0.19, 0.23, 0.19, 0.21 and 0.25) with 5 formulas, 3 of them distinct.
  They read the most load factor (the arrivals of all flows over the
  capacity), RTT ratio and receive rate over 960 ms and the RTT ratio;
  none reads the window.
- Alone, every draw is within the margin of BBRv3 but Cubic's width 7 seed
  106 and width 10 seed 108, which are unresolved. With a competing flow,
  4 of Cubic's draws, BBRv3's width 10 seeds 109, 168, 202, 253, 363, 380,
  392, 449 and 718 and its width 7 seeds 186, 202, 251, 255, 411, 429,
  481, 485, 493, 508, 588, 746 and 820 fall below the margin. The draws
  not named here as trained well are unresolved.
- Over BBRv3's 1465 networks with the window hidden (9 earlier, 1456 of
  the forty-six batches), 3198 of 20784 directions are recovered
  (0.15), with a median of 7 to recover per network and basis.
- How often a draw decomposes, over BBRv3's 1456 draws of the forty-six
  batches, with Clopper-Pearson 95% intervals: 25 decompose (0.017, 0.011
  to 0.025) and 11 are hits (0.008, 0.004 to 0.013). At width 7, 17 of 728
  decompose (0.023, 0.014 to 0.037) and 10 of the 11 hits are width 7; at
  width 10, 8 of 728 (0.011, 0.005 to 0.022), Fisher's exact test p =
  0.10. Of the 186 draws trained well, 11 decompose (0.059, 0.030 to
  0.103); of the other 1270, 14 (0.011, 0.006 to 0.018), p = 0.0001. Were
  the two independent, about 3.2 hits were expected where 11 were found.
  Width 7 has fewer directions to recover, which may be all of its edge.

The owner kept mining for a better hit, since the third batch found two
hits where the pooled share of recovered directions, taken as
independent, predicted almost none, and seed 128's concepts did not
work in step 4.
The fourth to the seventeenth found none; the ninth's width 10 seed 229
decomposes fully and misses training well only with a competing flow,
and the tenth's width 7 seed 251 decomposes fully and falls below the
margin with a competing flow. The eighteenth found width 7 seed 368,
trained well and decomposed along its axes. The nineteenth and
twentieth found none. The twenty-first found width 7 seed 419, trained
well and decomposed along its axes. The twenty-second found none; its
width 10 seed 429 decomposes along its axes and is not trained well.
The twenty-third found none; its width 7 seed 460 is trained well and
recovers all 3 of its directions along its axes, with 2 distinct
formulas where 3 are needed. The twenty-fourth found none; its width 7
seed 468 is trained well and recovers 3 of its 4 directions along its
axes. The twenty-fifth found
width 7 seed 487, trained well and decomposed along its axes: all 6 of
its directions that have a ceiling, with 6 distinct formulas, the most
of any hit, and by the owner's choice it went to step 4, where its
concepts do not work ([below](#retraining-seed-487)). The twentieth
to the twenty-third trained 10 of their 128 draws well, which at the
rate of the second to the nineteenth (92 of 576) has a chance of about
0.005; the twenty-fourth and twenty-fifth trained 7
of 32 each, near that rate, and the twenty-sixth 2 of 32, which at that
rate has a chance of about 0.10. The twenty-seventh
(`exp-controller-seed-search-81`,
`experiments/controller-seed-search.json` at commit `32245663a`) trained
BBRv3's seeds 509 to 524 in the same way, 2 of 32 well. The
twenty-sixth and twenty-seventh together trained 4 of 64 well, a chance
of about 0.02 at that rate. The twenty-eighth trained 6 of 32 well,
near that rate, the twenty-ninth 3 of 32, a chance of about 0.2, the
thirtieth 4 of 32, near that rate, the thirty-first 1 of 32, a chance
of about 0.03, the thirty-second 6 of 32, near that rate, the
thirty-third 4 of 32, near that rate, the thirty-fourth 3 of 32, a
chance of about 0.2, the thirty-fifth 4 of 32, near that rate, the
thirty-sixth 5 of 32, near that rate, the thirty-seventh none of 32,
a chance of about 0.004, the thirty-eighth 1 of 32, a chance of about
0.03, the thirty-ninth 1 of 32, a chance of about 0.03, the fortieth 6
of 32, near that rate, the forty-first 2 of 32, a chance of about 0.10,
the forty-second 4 of 32, near that rate, the forty-third 5 of 32, near
that rate, the forty-fourth 1 of 32, a chance of about 0.03, the
forty-fifth 6 of 32, near that rate, and the forty-sixth 3 of 32, a
chance of about 0.2; the twenty-sixth to the forty-sixth trained 69 of
672 well, a chance of about 0.00001, and the twentieth to the
forty-sixth 93 of 864, a chance of about 0.000007. Only
the seeds changed between them, and whether the dip is a change on the
runners is open. The
twenty-sixth found none; its width 7 seed 502 decomposes along its axes
and is not trained well. The twenty-seventh found none; its width 7
seed 513 is trained well and recovers all 3 of its directions along its
axes, with 2 distinct formulas where 3 are needed. The twenty-eighth
found none; its width 7 seed 535 is trained well and recovers 4 of its
5 directions along its axes. The twenty-ninth found none and came no
closer: no draw falls one direction short on either basis, and the
nearest, width 10 seed 550, which is not trained well, recovers 4 of
its 6 directions along its axes. The thirtieth found none; its width 7
seed 566, which is not trained well, recovers 2 of its 3 directions on
either basis, and its width 7 seed 557, not trained well, recovers
both of its directions along its axes with 2 distinct formulas where 3
are needed. The thirty-first found none; its width 7 seed 576 is
trained well and recovers 5 of its 6 directions after varimax, and its
width 10 seed 581 decomposes along its axes and is not trained well.
The thirty-second found none and came no closer: no draw falls one
direction short on either basis. The nearest, width 7 seed 591 along
its axes and width 7 seed 603 after varimax, recover 3 of their 5
directions and are not trained well, and width 7 seed 597, not trained
well, recovers its one direction along its axes with one formula, too
few. The thirty-third found width 7 seed 614, trained well and
decomposed along its axes: all 5 of its directions that have a
ceiling, with 5 distinct formulas, though three of those directions
have ceilings of only 0.10 to 0.14. Its width 7 seed 611, not trained
well, recovers 2 of its 3 directions after varimax. The thirty-fourth
found width 10 seed 624, the first hit at width 10, trained well and
decomposed along its axes: all 7 of its directions that have a
ceiling, with 5 distinct formulas, none of which reads the window. Its
width 10 seed 635, not trained well, recovers 6 of its 7 directions
along its axes, and its width 7 seed 633, not trained well, recovers
all 4 of its directions along its axes with 2 distinct formulas where
3 are needed. The thirty-fifth found none; its width 10 seed 647 is
trained well and recovers 3 of its 4 directions along its axes with 2
distinct formulas, and its width 7 seed 637, not trained well,
recovers 3 of its 4 directions along its axes. The thirty-sixth found
none; its width 7 seed 655 is trained well and recovers 3 of its 4
directions after varimax with 3 distinct formulas, and its width 10
seed 659, not trained well, recovers 4 of its 5 directions along its
axes. The thirty-seventh found none and trained no draw well: every draw
is within the margin alone and unresolved with a competing flow, and
none falls below it. Its width 10 seed 669 recovers 6 of its 7
directions along its axes with 6 distinct formulas, and its width 7
seeds 679 and 677 recover 3 of their 4, along their axes and after
varimax. The thirty-eighth found none; its width 10 seed 694, its one
draw trained well, recovers 4 of its 10 directions along its axes, and
its width 7 seed 690, not trained well, recovers 2 of its 3 directions
along its axes. The thirty-ninth found none: its seed 711 decomposes
along its axes at both widths, and neither draw is trained well. Its
width 7 seed 704, not trained well, recovers 2 of its 3 directions along
its axes, and its one draw trained well, width 10 seed 704, recovers 1
of its 10. The fortieth found width 7 seed 732, trained well and
decomposed along its axes: all 7 of its directions, with 4 distinct
formulas, every one of which reads the highest receive rate over 960 ms;
its sixth direction clears its bar by 0.005. Its width 10 seed 730, not
trained well, recovers 6 of its 8 directions along its axes with 5
distinct formulas. The forty-first found width 7 seed 745, trained well
and decomposed along its axes: all 3 of its directions that have a
ceiling of at least 0.1, with 3 distinct formulas, the fewest the rule
allows; its other four directions have ceilings below 0.1. Its width 10
seed 747, within the margin alone and unresolved with a competing flow,
recovers 5 of its 7 directions along its axes with 3 distinct formulas.
The forty-second found none. Of its 4 draws trained well, width 7 seed
759 comes closest, recovering 3 of its 5 directions along its axes with
3 distinct formulas; its width 7 seed 752, within the margin alone and
unresolved with a competing flow, recovers 2 of its 3 directions after
varimax. The forty-third found width 7 seed 779, trained well and
decomposed along its axes: all 4 of its directions that have a ceiling
of at least 0.1, with 4 distinct formulas, three of which read only
present values. Its width 10 seed 778, within the margin alone and
unresolved with a competing flow, also decomposes along its axes: all 5
of its directions, with 4 distinct formulas. The forty-fourth found
none: only its width 7 seed 786 is trained well, and along its axes it
recovers 3 of its 7 directions. Its width 10 seed 785, within the margin
alone and unresolved with a competing flow, decomposes along its axes:
all 5 of its directions, with 3 distinct formulas. The forty-fifth found
none: 6 of its draws are trained well and none decomposes. Its width 7
seed 802, within the margin alone and unresolved with a competing flow,
comes closest, with 4 of its 5 directions along its axes. The
forty-sixth found width 7 seed 818, trained well and decomposed along
its axes: all 4 of its directions that have a ceiling of at least 0.1,
with 4 distinct formulas, each of which reads the flow's arrival rate
and the mean RTT ratio over 240 ms. Its width 7 seed 817, within the
margin alone and unresolved with a competing flow, recovers 4 of its 5
directions after varimax, and the fifth misses its bar by 0.002. Its
width 7 seed 820 falls below the margin with a competing flow. Mining
continues, by the owner's choice, to estimate how often a draw
decomposes from more draws.

The twenty-seventh's decomposition was scored twice. Commit `7f975c5b1`
gave fitted formulas the window in force for step 4 by storing it with
the steps, and `ground.py` then took it into the path's library, so the
scores in the twenty-seventh's release read the sender's own window and
its history as path features. Commit `42550b244` leaves it out again, as
for the first twenty-six batches. The twenty-seventh's 32 draws were
then decomposed again from its release on the session's machine, at
that commit, one at a time and each within the cells' 40 minutes
(`controller-seed-search-81-rescored`). The table and the counts above
use these scores. The twenty-eighth batch's first run was cancelled
four minutes in for the same reason; its second
(`exp-controller-seed-search-83`,
`experiments/controller-seed-search.json` at commit `e90ab0190`) ran on
the fixed library, and every one of its paths holds the window once, as
does every path of the twenty-ninth (`exp-controller-seed-search-84`,
the same file at commit `00df58a7a`), the thirtieth
(`exp-controller-seed-search-85`, at commit `725e616e9`), the
thirty-first (`exp-controller-seed-search-86`, at commit `af80db87a`),
the thirty-second (`exp-controller-seed-search-87`, at commit
`c01a27772`), the thirty-third (`exp-controller-seed-search-88`, at
commit `916064033`), the thirty-fourth (`exp-controller-seed-search-89`,
at commit `a5650ace2`), the thirty-fifth
(`exp-controller-seed-search-90`, at commit `8d2ad47e4`), the
thirty-sixth (`exp-controller-seed-search-91`, at commit `c7f46671b`),
the thirty-seventh (`exp-controller-seed-search-92`, at commit
`5cb9b3ae6`), the thirty-eighth (`exp-controller-seed-search-93`, at
commit `d3ebf757d`), the thirty-ninth (`exp-controller-seed-search-94`,
at commit `8b270dd8b`), the fortieth (`exp-controller-seed-search-95`,
at commit `f4952271e`), the forty-first
(`exp-controller-seed-search-96`, at commit `685dc204d`), the
forty-second (`exp-controller-seed-search-97`, at commit `340eabadf`),
the forty-third (`exp-controller-seed-search-98`, at commit
`b2087b387`), the forty-fourth (`exp-controller-seed-search-99`, at
commit `23de51cf2`), the forty-fifth (`exp-controller-seed-search-100`,
at commit `ef8eab600`) and the forty-sixth
(`exp-controller-seed-search-101`, at commit `dab1988f7`). The
forty-seventh batch (`exp-controller-seed-search-102`, the same file at
commit `821c30458`) trains BBRv3's seeds 829 to 844 at widths 7 and 10,
in the same way. UNRUN: the forty-seventh batch, which is training,
seeds 614, 624, 732, 745, 779 and 818 through step 4, which is the
owner's choice, seed 487 in the closed loop on its formulas, and a
release of the first batch's scores.

`ground.py decompose` on the 18 confirmed controllers
(`exp-ground-rl-confirm-32`, the window seen) and the 18 with the window
hidden (`exp-controller-hidden-window-44`), run on the session's machine
at commit `9eddfc365` on 65,000 to 93,000 decisions of 126 validation
episodes per network. Its release is UNRUN: the outputs are too large to
carry inline, so it waits for a rerun in Actions within the search's five
runners.

| Controllers | Directions with a ceiling of 0.1 or more, per network (axes, varimax) | Recovered along the axes | Recovered after varimax | With 3 distinct formulas or more (axes, varimax) |
|---|---|---|---|---|
| BBRv3, window seen | 2.4, 7.4 | 7 of 22 | 11 of 67 | 1, 1 |
| BBRv3, window hidden | 9.0, 8.7 | 12 of 81 | 8 of 78 | 1, 1 |
| Cubic, window seen | 7.8, 8.8 | 3 of 70 | 4 of 79 | 0, 0 |
| Cubic, window hidden | 9.1, 8.6 | 4 of 82 | 1 of 77 | 0, 0 |

- No network decomposes, along either basis.
- BBRv3's networks recover 10% to 32% of their directions, Cubic's 1% to
  5%. Every network with 3 distinct formulas or more is BBRv3's.
- The closest are BBRv3's width 10 seed 1 with the window seen, along its
  axes (4 of 8 directions recovered, 4 distinct formulas), and BBRv3's
  width 16 seed 2 with the window hidden (3 of 9 along its axes, 3 of 11
  after varimax, 3 distinct formulas each).
- The strong directions are recovered less often than the weak: of
  BBRv3's directions with a ceiling of 0.4 or more, 9 of 81; of 0.1 to
  0.2, 17 of 57. With a floor of 0.2 or 0.3 in place of 0.1, still no
  network decomposes.
- Varimax recovers a smaller share than the axes in 3 of the 4 groups.
- PySR's search is not the limit. On BBRv3's width 16 seed 2 with the
  window hidden, along its axes, five times the iterations (300) recovers
  the same 3 directions; the others gain 0.00 to 0.12 and stay below
  0.8 of the ceiling.
  Nor are PySR's inputs: a network on the window in force and the path
  explains each direction about as well as the ceiling, which also sees
  the window's history. The unrecovered directions are weak (most have a
  ceiling of 0.12 to 0.20) and have no formula of 20 nodes or fewer.

The decoder fed rebuilt latents is no test. On BBRv3's width 10 seed 3
with the window hidden, the decision's change has a standard deviation
of 0.129. Latents rebuilt by the window's network give an error in u of
0.191 (R^2 of the change -1.21), and by a network on the whole library
0.253 (-2.90). The decoder on its own latents gives 1.0, and against the
recorded decisions 0.97, so the code is right: the frozen decoder turns
the rebuilt latents' small errors into errors larger than the change.
Over the 36 networks, no rebuild of BBRv3's scores above 0, and none
with the window seen above 0.001. In Cubic's with the window hidden, 25
of 54 score above 0, at most 0.41, and the window's network alone does
as well as the formulas.

## Retraining seed 487

By the owner's choice seed 487 is the second hit through step 4. Its
concepts are its six recovered formulas along its own axes, all
distinct ([above](#the-seed-search)). Two of them read the window in
force. net1's step data and net2's rollouts had no window column, so
labels for such a formula raised an error and step 4 could not run on
seeds 368, 419 or 487; both now take it from each step's cwnd, as
`decompose` read it ([architecture.md](architecture.md#fitted-formulas)).
Its step data is net1 v5's training set, every 6th step, with the four
features its formulas read over past steps (the least RTT ratio and the
mean queueing delay over 240 ms, the highest standing queue and the
mean capacity over 960 ms) kept beside the steps:
`exp-concepts-data-78` (`experiments/concepts-data.json` at commit
`67b330350`). All 14,400 planned episodes were recorded, none failed,
in 20 shards over about an hour.

net1 learns the formulas: `exp-concepts-net1-79`
(`experiments/concepts-net1.json` at commit `470f87675`), 1,791,376
training rows, 54 minutes to train. Its 90% intervals hold 0.90 to 0.94
of the test links' values and 0.87 to 0.91 of the held-out
controllers'. On the test links five directions reach R^2 0.80 to 0.98
and CRPS skill 0.85 to 0.90; the direction that reads the window and
the flow's arrival rate is the weakest of them, at R^2 0.56 on the
validation links. Direction 0 reaches R^2 0.00 on the test links and
0.51 on the held-out controllers, with CRPS skill 0.74 and 0.88. Its
formula divides by a sum that can reach zero, so rare values near the
pole may set its variance, as with seed 128's directions 0 and 3; that
reading is UNRUN.

net2 trains on that net1: `exp-concepts-controller-80`
(`experiments/concepts-controller.json` at commit `85b0b59b0`), eight
seeds (201 to 208) at the recipe of seed 128's step 4, against BBRv3.
The same recipe on the seven hand-picked LCFs is
`exp-concepts-controller-54`'s, measured in
`exp-concepts-versus-bbr3-55`; training has not changed since, so it is
not run again. Every cell used up its 8,100 s of reinforcement learning
after 40 to 71 of the 120 iterations, in about 3 h 40 min per cell.

The trainer's evaluations on the validation links, as log utility minus
the fixed rule's, range over the eight seeds:

| net2 reads | After cloning | Best evaluation | Last evaluation | Last, Cubic from 0 s |
|---|---|---|---|---|
| Seed 487's formulas | -0.58 to -0.35 | -0.58 to -0.35 | -0.77 to -0.54 | -1.83 to -1.57 |
| Seed 128's formulas | -0.60 to -0.50 | -0.53 to -0.47 | -0.66 to -0.53 | -1.65 to -1.32 |
| The seven LCFs | -1.85 to -0.87 | -0.27 to -0.15 | -0.27 to -0.15 | -0.82 to -0.24 |

- Reinforcement learning gains nothing on seed 487's formulas. Each
  seed's best evaluation is its start, or within 0.001 of it, and every
  later evaluation is lower. A cell keeps its best evaluated policy by
  log utility minus BBRv3's, so seven of the eight draws are the cloned
  policy, and seed 201's is its iteration 19, which scores the same.
- Cloning's own evaluations move by up to 0.27 between its checkpoints,
  against BBRv3 (seed 204: -0.06 at iteration 29, -0.29 at 39), and
  reinforcement learning starts from cloning's last checkpoint.

Each draw's kept policy against BBRv3 on the validation episodes of
`exp-teachers-val-35`, log utility minus BBRv3's, paired by link, with
a bootstrap 95% interval over the 21 links (`versus-bbr3` in the
release):

| net2 reads | Alone, minus BBRv3 | Within | With a competing flow | Within | Share with a competing flow | Trained well |
|---|---|---|---|---|---|---|
| Seed 487's formulas | -0.22 to +0.16 | 1 of 8, 7 unresolved | -0.62 to -0.09 | 0 of 8; 5 unresolved, 3 below | 0.35 to 0.57 | 0 of 8 |
| Seed 128's formulas | +0.09 to +0.20 | 8 of 8 | -0.66 to -0.52 | 0 of 8, all below | 0.35 to 0.40 | 0 of 8 |
| The seven LCFs | +0.22 to +0.32 | 8 of 8 | -0.25 to +0.02 | 0 of 8, all unresolved | 0.47 to 0.57 | 0 of 8 |
| Seed 487 itself | +0.19 | yes | +0.09 | yes | 0.62 | yes |

BBRv3's own share is 0.53.

- No draw is trained well. By the rule fixed in the experiment before
  any draw was scored, seed 487's concepts do not work at m = all at
  this recipe, and the test links are not read.
- With a competing flow, seeds 201, 204 and 207 are below the margin
  (-0.47, -0.62 and -0.40), the first two taking shares of 0.38 and
  0.35; seed 201 is the one draw within alone (+0.16, +0.04 to +0.28).
  The other five take 0.53 to 0.57 and are unresolved in both
  conditions.
- The closest draw, seed 202, is -0.05 (-0.29 to +0.14) alone and -0.09
  (-0.26 to +0.06) with a competing flow.
- Against seed 128's formulas, seed 487's draws do worse alone and
  better with a competing flow, where they come near the seven LCFs'
  draws.

UNRUN: the test links, which the rule leaves unread, and any recipe but
the hit's.

## Retraining seed 128

Step 4 runs any hit by naming it in one input
([training.md](training.md#retraining-a-hit)); seed 128 is the first.
Its concepts are its five recovered formulas along its own axes (four
distinct), which `ground.py spec` reads from its `decompose` output in
`exp-controller-seed-search-49`. net1 learns them with the estimator's
settings ([methodology.md](methodology.md#retraining)). Its data is net1
v5's training set, every 6th step, with the three features the formulas
read over past steps (the mean queueing delay over 240 ms, the mean
capacity and the highest buffer fill over 960 ms) kept beside the steps:
`exp-concepts-data-52` (`experiments/concepts-data.json`). All 14,400
planned episodes were recorded, in 20 shards of about 10 minutes each.
Run 51 was cancelled before it started: it was written for seed 128
alone.

On a smoke campaign the formulas computed from the kept features equal
those computed from every step (largest difference 6e-8), and formulas 1
and 4 correlate at 0.90, the pair `decompose` counted as one.

net1 learns the formulas: `exp-concepts-net1-53`
(`experiments/concepts-net1.json`), 1,791,376 training rows, 39 minutes
to train. Its 90% intervals hold 0.90 to 0.92 of the test links' values
and 0.82 to 0.92 of the held-out controllers'. Directions 1 and 6 reach
R^2 0.99 and 0.98 on the test links. Direction 2 reaches 0.63: it is
nearly binary, 1 while the buffer stayed empty for 960 ms and near 0
otherwise, and 88% of rows lie in its end bins.

The release reports R^2 of -5,182 and -4.2 for directions 0 and 3. That
was the report's reading, not net1's. Both formulas divide by a sum that
can reach zero, and the end bins of a signed quantity reached the
training data's extremes: direction 0's last bin ran to 1,813 against
inner bins from -0.21 to 1.75. A mean over the bins gave that bin its
midpoint, so a probability of 0.001 there moved the estimate by 0.9. The
end bins now span one bin width (`fit._bin_bounds`). Only the inner
boundaries sort targets into bins, and net2 reads the bin probabilities,
so neither training changes. Re-read this way on the test links of two
of the 20 shards (45,349 rows), directions 0 and 3 reach R^2 0.75 and
0.91 and CRPS skill 0.86 and 0.81, and carry 3.0 and 2.7 bits beyond the
training base rate.

net2 trained on that net1 and, at the same recipe, on the estimator of
the seven hand-picked LCFs, eight seeds each: `exp-concepts-controller-54`
(`experiments/concepts-controller.json`). Every cell used up its 8,100 s
of reinforcement learning after 40 to 77 of the 120 iterations. With
net1 in the loop an iteration takes about 2 minutes; the discovery
controller takes 33 s, and seed 128 ran all 120 in 75 minutes.

The trainer's evaluations on the validation links, as log utility minus
the fixed rule's (the rule's own is -0.72), range over the eight seeds:

| net2 reads | After cloning | Best evaluation | Last evaluation | Last, Cubic from 0 s |
|---|---|---|---|---|
| Seed 128's formulas | -0.60 to -0.50 | -0.53 to -0.47 | -0.66 to -0.53 | -1.65 to -1.32 |
| The seven LCFs | -1.85 to -0.87 | -0.27 to -0.15 | -0.27 to -0.15 | -0.82 to -0.24 |
| Seed 128 itself, at iteration 119 | | | -0.14 | -0.08 |

- Cloning BBRv3 comes closer to the rule on the formulas than on the
  seven LCFs.
- Reinforcement learning then gains 0.02 to 0.09 on the formulas, all of
  it by iteration 19; every later evaluation of every seed is lower. On
  the seven LCFs it gains 0.72 to 1.58, and 5 of the 8 seeds still
  improve at their last evaluation.
- Each cell keeps its best evaluated policy.

The release's own `versus-bbr3` measures none of the draws: its cells
did not run their policies on the validation episodes, so it lists every
draw as not trained well with nothing to compare. The cells now run
them, and `versus_reference.py` refuses a run without rollouts.
`exp-concepts-versus-bbr3-55` (`experiments/concepts-versus-bbr3.json`)
makes the comparison: each draw's kept policy, from the release's own
setup, on the validation episodes of `exp-teachers-val-35`. Log utility
minus BBRv3's, paired by link, with a bootstrap 95% interval over the 21
links, ranges over the eight seeds:

| net2 reads | Alone, minus BBRv3 | Within | With a competing flow | Within | Share with a competing flow | Trained well |
|---|---|---|---|---|---|---|
| Seed 128's formulas | +0.09 to +0.20 | 8 of 8 | -0.66 to -0.52 | 0 of 8, all below | 0.35 to 0.40 | 0 of 8 |
| The seven LCFs | +0.22 to +0.32 | 8 of 8 | -0.25 to +0.02 | 0 of 8, all unresolved | 0.47 to 0.57 | 0 of 8 |
| Seed 128 itself | +0.22 | yes | +0.08 | yes | | yes |

BBRv3's own share is 0.53.

- No draw is trained well. By the rule fixed in the experiment before
  any draw was scored, seed 128's concepts do not work at m = all at
  this recipe, and the test links are not read.
- With a competing flow, every draw on the formulas is below the margin:
  the top of its interval lies at -0.43 to -0.30.
- With a competing flow, every draw on the seven LCFs is unresolved: each
  interval spans -0.1, with means from -0.25 to +0.02.

Step 4 rests here by the owner's choice until the seed search finds a
network that decomposes fully or nearly. Not taken: reinforcement
learning continued to the full 120 iterations, and seed 133 through
step 4.

UNRUN: the count over m, and the other comparisons.

## Releases

| Release | What it holds |
|---|---|
| `exp-estimator-seven-20` | The estimator of the seven LCFs, as copied and converted to the current spec. Input of the bootstrap. |
| `exp-steps-behaviour-rule-8` | The fixed rule as an ONNX graph. Input of the bootstrap. |
| `exp-controller-clone-21` | The start taught from the fixed rule. |
| `exp-controller-teachers-22` | The bootstrap from Cubic and BBRv3. |
| `exp-ground-stress-23` | The stress test of the fitter. |
| `exp-controller-rl-24` | Reinforcement learning at one untuned point. |
| `exp-ground-teachers-26`, `exp-ground-rl-27` | Grounding without the window held; superseded. |
| `exp-controller-rl-search-29` | The settings search at width 10. |
| `exp-ground-rl-30` | Grounding of `exp-controller-rl-24` with the window held. |
| `exp-controller-rl-confirm-31` | The confirmation of the settings. |
| `exp-ground-rl-confirm-32` | Grounding of the confirmed controllers, the references' rollouts and the comparison with them. |
| `exp-probe-memory-33`, `exp-probe-memory-34` | The decision's change from the step's latents and window. |
| `exp-teachers-val-35` | Cubic and BBRv3 on the grounding's validation episodes. |
| `exp-versus-teachers-36` | Each controller against its teacher. |
| `exp-controller-rl-scheduled-39` | The confirmed controllers trained 240 iterations more with a falling rate, keeping the best policy. |
| `exp-versus-bbr3-41` | Every controller, the fixed rule and the teachers against BBRv3. |
| `exp-concepts-confirm-42` | PySR on the best confirmed controllers' latents, the window an input. |
| `exp-concepts-beyond-window-43` | PySR on what those latents hold beyond the window. |
| `exp-controller-hidden-window-44` | The controllers trained with the window hidden from the encoder, against BBRv3, their grounding and PySR beyond the window. |
| `exp-controller-rl-cubic-slow-45` | Cubic's controllers continued from their best policies at a tenth of the rate. |
| `exp-concepts-units-46` | The concepts fitted with and without units, and the test of their constants. |
| `exp-controller-seed-search-47` | The first batch of the seed search: seeds 101 to 108, both teachers, widths 7 and 10. Its `versus-bbr3` averages the seeds of each teacher and width. |
| `exp-controller-seed-search-48` | The second batch: BBRv3's seeds 109 to 124, widths 7 and 10. Each draw's `decompose-*` scores and its own row in `versus-bbr3`. |
| `exp-controller-seed-search-49` | The third batch: BBRv3's seeds 125 to 140, widths 7 and 10, as the second. Holds the two hits. |
| `exp-controller-seed-search-50` | The fourth batch: BBRv3's seeds 141 to 156, widths 7 and 10, as the second. No hit. |
| `exp-concepts-data-52` | Step data for net1 on seed 128's concepts: net1 v5's training set with the features the formulas read, and net1's spec on them. |
| `exp-concepts-net1-53` | net1 on seed 128's concepts. Its R^2 for directions 0 and 3 is read with end bins that reach a pole; see above. |
| `exp-concepts-controller-54` | net2 on that net1 and on the seven LCFs, eight seeds each: the kept policies and the training report. Its `versus-bbr3` measures none of the draws; see above. |
| `exp-concepts-versus-bbr3-55` | Each draw of `exp-concepts-controller-54` against BBRv3 on the validation episodes, with the rollouts. |
| `exp-concepts-data-78` | Step data for net1 on seed 487's concepts, as `exp-concepts-data-52`: all 14,400 episodes. |
| `exp-concepts-net1-79` | net1 on seed 487's concepts. |
| `exp-concepts-controller-80` | net2 on that net1, eight seeds, and each draw against BBRv3 on the validation episodes. No draw is trained well. |
| `exp-controller-seed-search-56` | The fifth batch: BBRv3's seeds 157 to 172, widths 7 and 10, as the second. No hit. |
| `exp-controller-seed-search-57` | The sixth batch: BBRv3's seeds 173 to 188, widths 7 and 10, as the second. No hit. |
| `exp-controller-seed-search-58` | The seventh batch: BBRv3's seeds 189 to 204, widths 7 and 10, as the second. No hit. |
| `exp-controller-seed-search-59` | The eighth batch: BBRv3's seeds 205 to 220, widths 7 and 10, as the second. No hit. |
| `exp-controller-seed-search-60` | The ninth batch: BBRv3's seeds 221 to 236, widths 7 and 10, as the second. No hit; seed 229 decomposes at both widths and is not trained well. |
| `exp-controller-seed-search-61` | The tenth batch: BBRv3's seeds 237 to 252, widths 7 and 10, as the second. No hit; width 7 seed 251 decomposes and falls below the margin with a competing flow. |
| `exp-controller-seed-search-62` | The eleventh batch: BBRv3's seeds 253 to 268, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-63` | The twelfth batch: BBRv3's seeds 269 to 284, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-64` | The thirteenth batch: BBRv3's seeds 285 to 300, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-65` | The fourteenth batch: BBRv3's seeds 301 to 316, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-66` | The fifteenth batch: BBRv3's seeds 317 to 332, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-67` | The sixteenth batch: BBRv3's seeds 333 to 348, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-68` | The seventeenth batch: BBRv3's seeds 349 to 364, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-69` | The eighteenth batch: BBRv3's seeds 365 to 380, widths 7 and 10, as the second. One hit, width 7 seed 368, along its axes. |
| `exp-controller-seed-search-70` | The nineteenth batch: BBRv3's seeds 381 to 396, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-71` | The twentieth batch: BBRv3's seeds 397 to 412, widths 7 and 10, as the second. No hit; none is trained well and none decomposes. |
| `exp-controller-seed-search-72` | The twenty-first batch: BBRv3's seeds 413 to 428, widths 7 and 10, as the second. One hit, width 7 seed 419, along its axes. |
| `exp-controller-seed-search-73` | The twenty-second batch: BBRv3's seeds 429 to 444, widths 7 and 10, as the second. No hit; width 10 seed 429 decomposes along its axes and is not trained well. |
| `exp-controller-seed-search-74` | The twenty-third batch: BBRv3's seeds 445 to 460, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-75` | The twenty-fourth batch: BBRv3's seeds 461 to 476, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-76` | The twenty-fifth batch: BBRv3's seeds 477 to 492, widths 7 and 10, as the second. One hit: width 7 seed 487, which recovers all 6 of its directions with 6 distinct formulas. |
| `exp-controller-seed-search-77` | The twenty-sixth batch: BBRv3's seeds 493 to 508, widths 7 and 10, as the second. No hit; width 7 seed 502 decomposes along its axes and is not trained well. |
| `exp-controller-seed-search-81` | The twenty-seventh batch: BBRv3's seeds 509 to 524, widths 7 and 10, as the second. 2 of 32 trained well. Its decompose scores read the sender's window as a path feature; `controller-seed-search-81-rescored` supersedes them. |
| `controller-seed-search-81-rescored` | The twenty-seventh batch's 32 draws decomposed again at commit `42550b244`, on the session's machine. No hit; none decomposes. |
| `exp-controller-seed-search-83` | The twenty-eighth batch: BBRv3's seeds 525 to 540, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-84` | The twenty-ninth batch: BBRv3's seeds 541 to 556, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-85` | The thirtieth batch: BBRv3's seeds 557 to 572, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-86` | The thirty-first batch: BBRv3's seeds 573 to 588, widths 7 and 10, as the second. No hit; width 10 seed 581 decomposes along its axes and is not trained well. |
| `exp-controller-seed-search-87` | The thirty-second batch: BBRv3's seeds 589 to 604, widths 7 and 10, as the second. No hit; none decomposes. |
| `exp-controller-seed-search-88` | The thirty-third batch: BBRv3's seeds 605 to 620, widths 7 and 10, as the second. One hit: width 7 seed 614, which recovers all 5 of its directions with 5 distinct formulas. |
| `exp-controller-seed-search-89` | The thirty-fourth batch: BBRv3's seeds 621 to 636, widths 7 and 10, as the second. One hit: width 10 seed 624, the first at width 10, which recovers all 7 of its directions with 5 distinct formulas. |
| `exp-controller-seed-search-90` | The thirty-fifth batch: BBRv3's seeds 637 to 652, widths 7 and 10, as the second. No hit; width 10 seed 647, trained well, recovers 3 of its 4 directions along its axes. |
| `exp-controller-seed-search-91` | The thirty-sixth batch: BBRv3's seeds 653 to 668, widths 7 and 10, as the second. No hit; width 7 seed 655, trained well, recovers 3 of its 4 directions after varimax. |
| `exp-controller-seed-search-92` | The thirty-seventh batch: BBRv3's seeds 669 to 684, widths 7 and 10, as the second. No hit and none trained well; width 10 seed 669 recovers 6 of its 7 directions along its axes. |
| `exp-controller-seed-search-93` | The thirty-eighth batch: BBRv3's seeds 685 to 700, widths 7 and 10, as the second. No hit; width 10 seed 694, the one draw trained well, recovers 4 of its 10 directions along its axes. |
| `exp-controller-seed-search-94` | The thirty-ninth batch: BBRv3's seeds 701 to 716, widths 7 and 10, as the second. No hit; seed 711 decomposes along its axes at both widths and is not trained well. |
| `exp-controller-seed-search-95` | The fortieth batch: BBRv3's seeds 717 to 732, widths 7 and 10, as the second. One hit: width 7 seed 732, which recovers all 7 of its directions with 4 distinct formulas. |
| `exp-controller-seed-search-96` | The forty-first batch: BBRv3's seeds 733 to 748, widths 7 and 10, as the second. One hit: width 7 seed 745, which recovers all 3 of its directions that have a ceiling of at least 0.1, with 3 distinct formulas. |
| `exp-controller-seed-search-97` | The forty-second batch: BBRv3's seeds 749 to 764, widths 7 and 10, as the second. No hit; of its 4 draws trained well, width 7 seed 759 recovers 3 of its 5 directions along its axes. |
| `exp-controller-seed-search-98` | The forty-third batch: BBRv3's seeds 765 to 780, widths 7 and 10, as the second. One hit: width 7 seed 779, which recovers all 4 of its directions that have a ceiling of at least 0.1, with 4 distinct formulas; width 10 seed 778 decomposes along its axes and is not trained well. |
| `exp-controller-seed-search-99` | The forty-fourth batch: BBRv3's seeds 781 to 796, widths 7 and 10, as the second. No hit; only width 7 seed 786 is trained well, and it recovers 3 of its 7 directions along its axes; width 10 seed 785 decomposes along its axes and is not trained well. |
| `exp-controller-seed-search-100` | The forty-fifth batch: BBRv3's seeds 797 to 812, widths 7 and 10, as the second. No hit; 6 draws are trained well and none decomposes; width 7 seed 802, not trained well, recovers 4 of its 5 directions along its axes. |
| `exp-controller-seed-search-101` | The forty-sixth batch: BBRv3's seeds 813 to 828, widths 7 and 10, as the second. One hit: width 7 seed 818, which recovers all 4 of its directions that have a ceiling of at least 0.1, with 4 distinct formulas; width 7 seed 817, not trained well, recovers 4 of its 5 directions after varimax. |
| `exp-controller-seed-search-102` | The forty-seventh batch: BBRv3's seeds 829 to 844, widths 7 and 10, as the second. Running. |
| `exp-steps-broad-30s-9`, `exp-phase0-teachers-1`, `exp-phase0-steps-2` | Old guest; not used. |

## A fault in earlier episodes

The guest let a stopped TCP cross flow keep sending and could start a
cross flow late, so the active-flow count was not always right. Commit
`a26b711a1` fixes it (result version 6). Releases made before it carry
the fault in episodes with cross flows.

## Withdrawn work

- Predictors fitted to logged steps (`exp-codec-*`, `exp-student-*`,
  `exp-ground-probe-10`, `exp-ground-select-12`, `exp-ground-knee-13`,
  `exp-actions-knee-14`): none is a controller. Their code is removed;
  the split by link and the selection method remain.
- Counting concepts by the width of the latents: one latent can carry the
  decision itself, so the count is read in retraining.
- Claims, failure predictions and cross-seed checks: dropped by the
  owner. One set of concepts that works is enough.
- Pooling formulas over networks: dropped by the owner. A set of
  concepts is not expected to recur across seeds; it comes from one
  network.
- The frozen decoder as the test of a hit: the first batch's file asked
  for R^2 of 0.8 on the decisions' change from latents rebuilt from the
  formulas. It was dropped before any draw was scored, since no rebuild
  comes near it: the best is 0.41 ([above](#the-seed-search)).

## Open questions

| Question | Note |
|---|---|
| Which path orders the concepts in retraining | The decision's change comes mostly from the decoder's memory, while the latents are explained to 0.80 to 0.86. The latents' path, or ground truth over a longer history, are the candidates. |
| An oracle on the concepts | Every formula of the hits reads past steps, which the live truth does not hold ([architecture.md](architecture.md#known-limits)). |

## Checks

ruff and pyright pass. The last full `uv run pytest -q` passed (231
passed, 61 skipped); later changes ran the tests they touch. CI runs the
tests that boot the guest.
