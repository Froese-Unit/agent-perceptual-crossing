# Simulation and trial records

This is a simplified perceptual crossing task. The world runs on a simulated clock. A keyboard trial records decisions on that clock. The log alone cannot establish display, motor or audio latency, or how a participant experienced contact.

## Repeat an example offline

Run the following in Node.js from the repository root. No packages or participant data are needed.

```js
const PCE = require("./src/pce_sim.js");
require("./agents/simple_rule.js");
const rule = PCE.agents[0];
const trial = new PCE.Trial(rule, rule, 42).run();
const text = JSON.stringify(trial.log({ agents: ["simple_rule.js", "simple_rule.js"] }));
const replay = PCE.replay(JSON.parse(text));
console.log(replay.csv() === trial.csv()); // true
console.log(replay.click);
```

To check a saved JSON trial in a fresh Node session, substitute its path below. Only the simulator is needed. Replay uses recorded actions and never loads code named by the log.

```js
const PCE = require("./src/pce_sim.js");
const fs = require("node:fs");
const trial = PCE.replay(JSON.parse(fs.readFileSync("trial.json", "utf8")));
console.log(trial.labels, trial.click, trial.contacts(0));
```

Keep the exact simulator revision, [agent files](agents.md), model identifiers, parameters, runtime version, seed and side assignment with your analysis. Store these in the optional JSON metadata when creating a log. Keep human recordings and identifying information private.

## World and starting conditions

Positions are measured clockwise on a 600-unit ring. Each avatar, shadow and fixed object is 20 units wide. Contact includes a center separation of exactly 20, using the shorter distance around the ring. Each player senses the other avatar, the other player's shadow 150 units clockwise from that avatar, and only their own fixed object. All sources produce the same binary signal.

In the standard layout, players 0 and 1 start at 0 and 300. The first object's position is a seeded integer from 50 through 250 inclusive. The other object is 300 units farther around the ring. To vary the initial separation, use `new PCE.Trial(a, b, seed, { layout: "varied" })`. This keeps both objects and player 0 fixed for a given seed. It draws player 1 uniformly from integer positions other than 300 that give neither player any contact at the start.

Positions interpolate from the start of each 20 ms movement. A tolerance of 0.000000001 ring units at the contact boundary absorbs floating point round-off. Encoder rounding happens only on CSV export.

## Time and action order

A 60 s trial contains 30,000 samples at 2 ms intervals, indexed from 0 to 29,999. Sample time in seconds equals the index divided by 500. Each side has 3,000 decisions at indices 9, 19, 29 and so on through 29,999. The avatars start at rest.

1. At decision index `i`, the controller receives its previous clipped move and the fraction of samples with contact from `i - 10` through `i - 1`. Before sample 0 the signal is zero.
2. Both avatars finish their current movements. The controller's new move is clipped to ±9.375 ring units and applied over samples `i + 1` through `i + 10`. The final decision has no remaining movement samples.
3. Both current positions determine contact for sample `i`. A press is recorded and scored at this sample. A new contact can therefore coincide with the press before the controller has received a signal about it.
4. The button state persists until the next decision or the end of the trial. The first press counts. Later presses remain in the log. The trial continues even after both players click.

For example, the decision at 38 ms uses the signals at 18 through 36 ms. Averaging the CSV in disjoint blocks starting at row index 0 shifts the model input by one sample.

## Interpret a click

`trial.click[p]` is null if player `p` did not press. Otherwise it records the first press. Scoring assigns the most recent contact at the press or up to 500 ms before it, inclusive. The descriptive label alone is weak evidence of live partner detection.

| Field | Interpretation |
| --- | --- |
| `i`, `t`, `pos` | Zero-based sample, time in seconds and unrounded avatar position at the first press |
| `atPress`, `grace`, `lagMs` | Contact now, assignment to an earlier contact, and elapsed time since the scored sample. Without an eligible contact, both flags are false and lag is null. |
| `pressMask`, `mask` | Sources present at the press and at the scored sample, respectively. Zero means none. |
| `sources`, `ambiguous` | Names of all sources at the scored sample and whether more than one was present |
| `target` | Compatibility label in priority order partner, shadow, object, then nothing |
| `inputBuzz`, `inputMask` | Fraction given to the controller and union of sources in those ten samples. The controller only receives the fraction. |
| `newContact` | At least one source present at the press was absent on the immediately preceding sample. An older contact with that source can still be in the input window. |

Masks combine bits by addition. Partner is 1, shadow is 2 and object is 4. For instance, 5 means simultaneous contact with the partner and fixed object. An unambiguous partner contact at the press requires `pressMask === PCE.CONTACT.partner`. Report such contacts separately from ambiguous and grace assignments. Always account for trials with no click.

An episode joins contacts separated by fewer than 15 consecutive silent samples. It counts in `trial.contacts(p)` when the first and last contact samples span at least 30 ms. The episode mask combines all sources encountered. Multiple sources, whether simultaneous or successive, put the episode in the mixed category. For time in contact, count samples with buzz. A short contact can score even if it never becomes a counted episode.

## Exchange and verification

`trial.csv()` preserves the controller-style columns. Timestamps are in seconds. Positions are in ring units rounded to the nearest encoder tick of 0.46875 units and wrapped to the ring. The vibration columns reflect contact before rounding. This can prevent exact reconstruction from CSV positions. Check each downstream reader's expected names, geometry and event definitions before combining sources.

`trial.log(metadata)` returns a JSON-compatible snapshot of a completed trial. Format `pce-trial/1` contains the trial seed, layout and legacy switch, stream seeds, initial and fixed positions, labels and supplied metadata. All paired arrays use player order 0, 1.

- `record.pos`, `record.mask`, `record.buzz` and `record.button` each hold two arrays of 30,000 samples. Positions keep the simulator's precision.
- `decisions[p]` records index `i`, inputs `moved` and `buzz`, action `requestedMove`, clipped command `move`, and boolean `click`. For keyboard control these entries are sampled decisions. Browser exports also contain [game key events and relative timing](records.md) in metadata. Treat both as behavioral data.
- `click` holds the first press per side. `episodes` includes even short episodes, with inclusive start and end indices.

`PCE.replay(log)` feeds the recorded requests and clicks through a fresh simulation, then checks derived fields and samples against the log. It returns the completed trial or throws on inconsistency. JSON key order is immaterial. This checks internal consistency only. It cannot authenticate the metadata, identify the originating model, or detect changes to a request that produce exactly the same recorded consequences. Archive the original file with a checksum for independent integrity checks.

## Reproduce previous behavior

Use an integer seed from 0 through 4,294,967,295. The default engine mixes the seed and five identifiers into separate Mulberry32 streams for layout, movements 0 and 1, and clicks 0 and 1. The derived seeds appear in `trial.seeds.layout`, `trial.seeds.move` and `trial.seeds.click`. A custom controller chooses whether to use them. Seed-based regeneration requires the same deterministic controller and environment.

For the original standard protocol, use `new PCE.Trial(a, b, seed, { legacy: true })`. This restores repeated substep addition, the original exact comparison, first-source episode labels, offsets of 12,345 for placement and 1,000 and 2,000 for players, and the bundled model's shared movement and click stream. Legacy mode accepts omitted click flags as false. Custom agents using the old zero-to-one seed mapping should call `PCE.random(seed, options)` with the factory's second argument. The varied layout is unavailable in this mode. Record the mode explicitly when comparing trials.

Run `node --test test/engine.test.cjs` for the boundary, geometry, timing, CSV and replay checks. Run `node --test test/legacy.test.cjs` to verify the original LSTM self-play CSV against its historical checksum.
