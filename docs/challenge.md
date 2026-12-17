# Would your partner have moved differently?

An agent moving past you can feel exactly like a recording of the same agent.
To find out whether your partner responds to you, change your movement and ask
what happens next. This small exercise uses a simulation to make that comparison
repeatable. Both players are software.

## Try it

Run the following command from the repository root with Node.js. No packages,
hardware or training data are needed.

```sh
node scripts/challenge.cjs --seeds 9 --blind
```

The [script](../scripts/challenge.cjs) prints JSON and saves nothing. It uses
seeds 1 through N, defaulting to three and accepting up to 50. Omit `--blind`
to skip the second exercise. Counts refer to whole trials.

## Change one player's direction

For each seed and each bundled partner, the program runs four trials.

1. Player 1 sweeps clockwise at a constant speed, ignoring contact. Player 2
   runs the simple rule or the [LSTM](model.md). Keep Player 2's movements
   and clicks.
2. Repeat the sweep against a replay of those actions. Recompute contact in the
   simulator. The entire record and both decision sequences must match the
   first trial exactly. The program stops if this check fails.
3. Reverse Player 1's sweep from the start and run Player 2 live again with the
   same seeds and layout.
4. Repeat the reversed sweep with the original recording. The comparison of
   interest is **trial 3 against trial 4**. Both now have the same reversed sweep.

| JSON field | What it counts |
| --- | --- |
| `exactReplays` | Baselines reproduced exactly in trial 2 |
| `pathChanged` | Pairs where Player 2's position differed at any 2 ms sample |
| `feedbackChanged` | Pairs where Player 1 received a different contact fraction at any 20 ms decision |

For seeds 1–9, both bundled partners reproduce all nine baselines, then change
their paths and the probe's input in all nine comparisons. A constant-velocity
partner that ignores contact gives zero changes in the [control test](../test/challenge.test.cjs).

A path difference can be imperceptible to the probe. Even a single changed
sample counts here, regardless of size or duration. The probe ignores feedback,
so the comparison tests one direction of responsiveness. It cannot establish
what a player perceived or whether two agents coordinated.

## Can a blind controller get a hit?

The optional second exercise holds Player 2 still. Player 1 ignores contact,
moves clockwise at 9.375 units per decision and clicks at decision 33. By then
it has completed 32 moves, covering exactly 300 units on a 600-unit ring. That
is where the standard layout always places Player 2.

| Seeds 1–9 | Partner present at press | Partner credited | Credited only using the grace window |
| --- | ---: | ---: | ---: |
| Standard start | 9 | 9 | 0 |
| Varied start | 3 | 4 | 1 |

The varied layout changes Player 2's starting position while excluding initial
contact. `partnerAtPress` counts any partner contact at the instant of the press.
`partnerTarget` uses the simulator's scoring rule, which can credit the last
contact within 500 ms. `gracePartnerTarget` counts those delayed partner credits.
Changing the start reveals a strategy that relied on the initial separation.
The additional delayed credit shows why the scoring window matters.

## A challenge for physical AI and world models

For a controller acting through a sensor, reproducing yesterday's trajectory is
a weak test of its ability to predict the consequences of a new action. Can a
model trained on clockwise sweeps predict **when the next contact will occur**
after a change of direction? Compare its prediction with what the reversed live
trial and the replay actually produce. A simple rule can also be responsive, so
these examples give no evidence that either agent learned a world model.

Try a slower sweep or a single reversal halfway through the trial. Keep the
recording fixed for each matched comparison, hold out seeds before tuning, and
report the timing and size of changes as well as whether a change occurred.
Share the simulator version, controller code, mode, seeds and aggregate results
so someone else can repeat the exercise. Keep examples synthetic.
