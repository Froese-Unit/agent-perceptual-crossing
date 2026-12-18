# Training an agent for real-time perceptual crossing

**A practical guide to Perceptual Crossing v1.0.0 · Embodied Cognitive Science Unit, OIST**

An agent gets a contact signal and presses its button. Was the partner still there? Did the agent have time to sense it? In the [worked example](#measure-a-live-pair), the bundled LSTM played a rule-based partner from varied starting positions. Across 18 games it received five partner credits. **All five were for earlier contact.**

The training walkthrough fits a new model. The rehearsal uses artificial data, and the live example uses the original bundled model. Each stage answers a different question. Can a model predict an action on an unseen pair’s recording? Does its JavaScript export make the same prediction? What happens when the agent’s own movements change what it will sense next?

| I want to… | Start here | What I need |
| --- | --- | --- |
| Check the timing and scoring example | [Measure a live pair](#measure-a-live-pair) | Node.js 24 or 26 and the [v1.0.0 ZIP](https://github.com/Froese-Unit/agent-perceptual-crossing/releases/download/v1.0.0/agent-perceptual-crossing-1.0.0.zip) |
| Test training without participant files | [Run a rehearsal](#run-a-rehearsal) | Add Python 3.12 and the locked packages |
| Fit a new agent to recorded behavior | [Prepare the trajectories](#prepare-the-trajectories) | Add the behavioral archive, a notebook runner and a private working copy |

The examples use the [archived simulator](https://doi.org/10.5281/zenodo.25320264). This companion guide was written after that release. The measurement example below runs on the original ZIP. Extract the entire folder. Run shell commands beside `index.html` unless indicated otherwise.

## Run a rehearsal

Use the [environment instructions](../training/README.md#try-a-complete-run-with-generated-data) to create and activate an isolated Python 3.12 environment. Then run these commands with Node on your path.

```sh
python -m pip install --require-hashes --only-binary=":all:" -r training/requirements.lock
python -m unittest discover -s training -p "test_*.py"
python training/smoke.py
```

[The rehearsal](../training/smoke.py) generates ten two-second games, one per artificial pair. It runs the notebook cells, fits three epochs, reloads the best checkpoint, checks conversion on 451 inputs and plays a full minute of simulated self-play. Replaying the actions must reproduce the CSV exactly. The temporary directory is discarded.

**What to look for.** The split is 7/2/1 pairs. The training array has shape `(14, 99, 2)` because seven pairs give 14 player histories, 100 time bins give 99 predictions, and each input has two features. The two test histories contain 198 movement targets, 158 eligible press decisions and just one first press.

In one reference run (macOS arm64, Python 3.12.13, TensorFlow 2.20.0, Keras 3.16.0, seed 0), the checkpoint’s movement loss was **3.714** nats per target against **0.721** for a training-frequency baseline. Lower is better. The conversion and replay both passed. This is a useful example of why a working pipeline alone tells us little about imitation quality. Expect some numerical variation across environments.

## Prepare the trajectories

For a study with human trajectories use the [behavioral component](https://osf.io/7hfec/) of the [ECSU-PCE project](https://osf.io/47n3p/). See [Lerique and colleagues’ data descriptor](https://doi.org/10.31219/osf.io/6hjfy). The notebooks use behavioral records only. Follow the data source’s terms. Keep participant files, pair identifiers, derived arrays, outputs and new checkpoints in private storage. The software license covers the distributed software and bundled coefficients.

1. **Freeze the inputs.** Record the source version, file digest, extraction date and inclusion rules. Use a notebook application with the locked kernel and `training/` as the working directory. The lock supplies the libraries used by the cells. Install a notebook interface separately if needed. Open [1_preprocessing.ipynb](../training/1_preprocessing.ipynb). Set `DATA` to the directory above `pce*/trials/pair_*_trial_*.csv`. Keep simulator outputs separate.
2. **Check both players.** For each game check timestamps in seconds, start and end coverage, duplicate files, long gaps and trial counts. Keep the original vibration and button columns. The required fields are `timestamp` and, for each player i (0 or 1), `pos{i}`, `button{i}`, `motor_{i}_vibrate_software`, `shadow_delta{i}` and `static_object_{i}`. Compare vibration with contact reconstructed from positions, shadows and fixed objects. A game drops out for both players if either agrees on fewer than 95% of samples. Check the beginning of the first trial separately. A short stuck signal can pass a whole-trial threshold. Record omissions and repeat the analysis with suspect trials removed.
3. **Decide exclusions before splitting.** The default `EXCLUDE_PAIRS = ()` starts with every pair. Set `EXCLUDE_PAIRS` to your protocol’s explicit list of omitted pair tokens before running the preprocessing cells. For one exclusion, use a one-element tuple with a trailing comma. Keep modality-specific exclusions distinct from failures of the behavioral checks. Do not infer a historical selection from this setting.
4. **Audit the split.** Both people and every game from a pair stay together. Verify that a person does not reappear under another pair token. If they do, group all connected pairs before splitting. The notebook shuffles sorted pair strings with NumPy seed 0, rounds 70% and 15% of pairs for training and validation, and assigns the rest to test. Changing exclusions can change the test set even at the same seed. Save the assignments privately. Compare candidates on the same partition.
5. **Retain the audit trail.** Review rejected files, empty bins, first-bin presses and lengths before accepting `data_2023.npz`. The notebook requires a common number of bins. Check endpoints before trimming or padding. A sample at exactly 60.000 s starts bin 3000. The later `archive_sha256` identifies the processed array file. Save a separate digest for the source archive.

### What one training example means

Use actual timestamps. Bin samples into intervals of 20 ms starting at zero. The nominal 50 Hz prediction rate is a design choice. Inspect the observed timestamp differences before assigning a sampling rate to the human records. Raw intervals can vary. The notebook keeps the last position in each bin and averages the recorded binary vibration samples. This average weights samples equally, so irregular sampling can affect it. Empty bins carry forward the last position and vibration fraction, initialized from the first position and zero vibration.

| Quantity | Definition at step `k` |
| --- | --- |
| Inputs | Shortest signed displacement around the 600-unit ring in bin `k`, divided by 2.5, and the vibration fraction in that bin |
| Movement target | Displacement in bin `k+1`, divided by 0.46875, rounded to the nearest tick, clipped to ±20 and offset by 20 to give a class from 0 to 40 |
| Press target | First press in bin `k+1`, conditional on no earlier press |

For example, moving from 599 to 1 gives displacement +2. The network receives +0.8 for that movement. If the following bin has displacement +0.9375, the movement target is two ticks, or class 22. Check how often rounding would put the target outside ±20 ticks before clipping. Frequent clipping is a reason to revisit units or timing.

With four bins and a first press in bin 2 (zero-based), the click labels are `[0, 1, 0]` with weights `[1, 1, 0]`. A first press in bin 0 has no preceding prediction, so all click weights are zero. A trial without a press gives three eligible negatives. Movement training continues in every case. See the [preprocessing tests](../training/test_preprocessing.py).

## Choose a controller and fit it

Contact feels the same for an avatar, its moving shadow and a fixed object. A previous reversal and the time to renewed contact may help distinguish them. A forward long short-term memory network (LSTM) can use that history while taking one decision at a time. The player only gets its own displacement and contact. Partner position, partner actions and source labels belong in the analysis, outside the controller.

| Choice | Question it answers | What to check |
| --- | --- | --- |
| Training frequencies | How far can we get from action prevalence alone? | Compare held-out losses against this baseline before interpreting accuracy. |
| [Simple rule](../agents/simple_rule.js) | Can a small amount of memory produce repeated crossings? | It reverses after losing contact and clicks on the third loss. Test whether a fixed object also sustains the behavior. |
| [Two-head LSTM](model.md) | Does a shared movement history help predict motion and the first press? | Compare smaller and larger widths on the same validation pairs. Check each head and the time to run a decision. |
| A different learning objective | Does optimizing a task score change how a player searches? | Reinforcement learning would require a separate training loop. Include a blind control because the score can reward a shortcut. |

The 64-unit model provides a starting point. We have no evidence that 64 units are optimal. At width H the two-head network has `4H(H + 3) + 42(H + 1)` parameters. Reducing the width from 64 to 32 takes it from 19,882 to 5,866 parameters. To test whether that saving matters, use identical inputs, partitions, stopping rules and training seeds. Choose your validation criterion in advance. If both perform similarly across pairs, prefer the smaller model when it leaves more time for other work in each 20 ms interval. Feeding the partner’s current movement to only one candidate would change the information available to the player.

Open [2_training.ipynb](../training/2_training.ipynb) in a fresh kernel. Use a new `run_name` per candidate. Keep `layers=1` for the current exporter. The example uses Adam at 0.001, batch size 32, seed 0, up to 1,000 epochs and patience 300. It predicts a categorical distribution over 41 movements and a conditional probability of pressing. The initial click bias of −7 gives a low starting probability for a rare event.

**Stop at section 4 while developing.** Sections 0–4 load and validate the arrays, fit the model, save the checkpoint with the lowest total validation loss and plot the curves. “Run All” also evaluates the test set. Keep each candidate in its own kernel. Once the model choice is fixed, run section 5 once in the selected kernel. Verify that `out` and `checkpoint` point to that run. Reusing the last active kernel can test the wrong model. Check `pair_disjointness_checked` in `metadata.json`. Keep the configuration, history, curves, checkpoint, metrics, package versions and complete preprocessing record together.

**A small architecture check.** We ran the rehearsal’s synthetic split with `units=32` and `units=64` for three epochs each, holding the other settings fixed. Both exported models passed the 451-input check and completed the 36 games in the measurement example. This is a quick way to rule out an incompatible architecture before spending hours on a fit. Deciding which width better approximates human play requires the validation comparisons above.

### Read the losses

The two training losses have equal nominal weights. The click term includes zeros for masked steps in its training average. A small click loss may coexist with many missed presses. Select by the recorded total validation objective. Averaging component curves over unequal batches can give a different sum.

In `metrics.json`, compare the saved model with the add-one-smoothed training frequencies. Report movement negative log likelihood per target, top-choice accuracy and click negative log likelihood per **eligible** step, with target, event and eligible-step counts. A model that never presses can look accurate when nearly every step is negative. Check predicted press probabilities against observed frequencies on held-out histories. Estimate uncertainty across pairs, keeping both players and all their games together. Calibration and pair-level uncertainty require separate analysis beyond the notebook’s pooled metrics.

## Export and verify a new agent

From the project root, replace `RUN` with the chosen run folder. Only load checkpoints and scripts you trust.

```sh
python training/export_model.py training/runs/RUN/model.keras --check-only
python training/export_model.py training/runs/RUN/model.keras --name my_lstm
```

The [exporter](../training/export_model.py) expects one forward LSTM returning a sequence with direct dense heads. It checks Keras against the rounded JavaScript weights using 11 fresh sequences of 41 steps. The movement-only export option `--no-click` disables presses. It does not retrain the movement head. Inspect the source checkpoint digest and parity errors before using the export.

For a 64-unit model with both heads, compare your export with the original agent. Other hidden widths can run in the simulator and in the measurement example, but this comparison assumes the reference tensor shapes.

```sh
node scripts/compare.cjs agents/my_lstm.js
```

This comparison holds the inputs fixed across 12,000 decisions from the bundled agent’s seed-1 self-play in two modes. It compares coefficients once and movement distributions at every decision. The click comparison ends with each reference player’s first press or trial end. A new fit can pass conversion while differing from the bundled agent. A large difference in the predicted probabilities is informative even if the most likely move agrees. Conversely, a tiny change in sampling can send two live trajectories in different directions. The original training checkpoint, exact split and environment are unverified. For the bundled coefficients alone, `python scripts/check_model.py` independently checks the model and sampled actions.

For browser use, follow the [registration instructions](../training/README.md#run-the-notebooks-on-authorized-recordings) in a private copy. Register the new script in `index.html`, run `node scripts/manifest.cjs` and then `node scripts/manifest.cjs --check`. Reload and select the agent by its label. The trial CLI accepts only its built-in aliases. The [example below](#measurement-code) can use a local export directly.

## Manage latency

Keep three measurements separate. A simulation can reproduce every action even on a computer that falls behind real time.

| Clock | How to measure it | What to do if it fails |
| --- | --- | --- |
| Simulated time | Check the decision inputs and first press in replay JSON against the [protocol](protocol.md#time-and-action-order). | Correct the indexing or units before evaluating a model. |
| Compute time | Time ten world updates including one decision by each player. Check the tail and the number of blocks exceeding the 20 ms interval. | Profile both controllers. Keep model loading out of the loop. Test a smaller network or reduce competing work, then repeat on the target machine. |
| End-to-end time | At 1× review browser frame gaps, input eligibility, pauses and cue events. For equipment, timestamp the physical input and actual cue onset with a common independent clock. | Investigate rendering, input polling, audio or actuator delay separately. Define timing tolerances and interruption rules before collecting data. |

**One decision in detail.** Each simulated minute has 30,000 samples at 2 ms intervals and 3,000 decisions per player. The decision at 38 ms uses contact at 18, 20, …, 36 ms. A contact that begins at 38 ms can already earn credit for a press at 38 ms. The player can first act on that signal at 58 ms. The first possible position change in response appears at 60 ms. The new movement spans ten updates. The last decision of a trial can produce a press but has no remaining movement samples. A notebook bin spanning `[20, 40)` ms would include 38 ms on this grid. Use the logged inputs to reconstruct what the agent sensed.

Training predicts a press in the next bin. The simulator samples the output at the current decision and records the press there, with no extra bin of delay. Document this convention when comparing times with human records. The [engine test at sample 569](../test/engine.test.cjs) demonstrates a credited press with zero input contact. Rounding the positions in CSV also changes the apparent contact in that example.

In the browser, `step` must return synchronously. Frame gaps over 100 ms pause keyboard play. Review `longestFrameMs`, `interruptions`, `assisted` and the event history in the [trial record](records.md). Keep interrupted and practice runs identifiable. Event timestamps alone cannot establish physical input-to-cue latency. The Node timing example excludes rendering, physical devices and startup. Measure those separately before drawing conclusions about the [experimental apparatus](https://doi.org/10.1371/journal.pone.0305283).

## Measure a live pair

Save the [measurement code](#measurement-code) as `measure.cjs` next to `index.html`. Run both commands in a clean copy.

```sh
node measure.cjs
node scripts/challenge.cjs --seeds 9 --blind
```

The first command prints four lines of JSON. Each summarizes nine games of the bundled LSTM against the rule. Seat 0 is the first player. Each group uses seeds 1–9, the current simulator and a fresh state for each controller in each trial. Swapping seats changes the random streams. The same seeds across conditions provide matched comparisons.

**Reference results for the LSTM.** Count all nine games in each row, including omissions. The last two columns describe subsets of the credited presses.

| Start | Seat | No press | Partner alone at press | Partner credited | Earlier contact only | Ambiguous credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 0 | 0 | 1 | 3 | 2 | 0 |
| Standard | 1 | 0 | 3 | 3 | 0 | 0 |
| Varied | 0 | 2 | 0 | 2 | 2 | 0 |
| Varied | 1 | 2 | 0 | 3 | 3 | 0 |

The simulator can credit the most recent contact up to and including 500 ms before the first press. With varied starts, the LSTM never pressed in four games and all five of its partner credits used that allowance. Report the rule you used alongside the result. These deliberately small examples illustrate scoring sensitivity. Reserve different seeds for a new evaluation.

**Timing example.** On one macOS arm64 run with Node 26.3.1, standard layout and seat 0, the median block took 0.023 ms, the 99th percentile 0.032 ms and the maximum 0.627 ms. Zero of 27,000 blocks exceeded 20 ms. This measures unpaced simulation work after warm-up. Report your own distribution, machine and runtime. Timing values vary with load.

**Test a shortcut.** The second command runs the [live-versus-replay exercise](challenge.md). Repeating the original sweep against recorded actions must reproduce the original interaction. Now reverse the sweep against a live partner and against the same recording. Compare the probe’s contact signal in these two reversed trials. For each bundled partner, the probe’s feedback differed in all nine comparisons. Even one changed observation counts. The probe ignores contact. This demonstrates that a cue is available. Recognition would require a separate test of how an agent uses the cue.

A second probe moves blindly toward the standard starting position of a stationary partner. It touches the partner at the press in 9/9 standard trials and 3/9 varied trials. One delayed credit brings the varied score to 4/9. Here the exercise counts any partner presence, including a possible simultaneous source. The table above requires the partner alone at the press. Always specify the mask rule.

## Evaluate behavioral fidelity

Holding a recording fixed tests prediction. In a live game the model’s errors change the partner’s behavior and therefore the next input. A plausible next move can lead to an implausible encounter. Compare entire interactions with a held-out human reference using matched definitions, trial duration, task instructions and feedback. Report differences in apparatus, starts and sample timing. Preserve trials without responses.

| Question | Practical comparison |
| --- | --- |
| When and where do players press? | Show time to first press with omissions through trial end, source at the press, delayed credit and mixed sources. Give rates per trial and per press with denominators. |
| Do players take turns? | Define a turn and a minimum movement or pause duration before counting. For example, join consecutive active bins into bouts, then count changes of player between successive nonoverlapping bouts. Specify how ties, overlap and pauses are handled. Report alternations per minute. |
| How are movements coordinated? | Compare signed displacements on a common time grid across prespecified positive and negative lags. State the sign convention, report flat traces separately and compare with time-shifted or mismatched pairs. |
| Do both players find each other? | As one operational measure, count games in which both first presses occur during partner-only contact. Divide by all games. Also count games where both first presses have `target === "partner"`, allowing mixed sources and delayed credit. These measures are proxies for mutual detection. |

These are analysis choices to document before comparison. Use the published benchmark’s definitions when reproducing its results. The code below reports press outcomes, including the stricter joint measure, and contact episodes. It does not compute turn-taking or lag profiles. A contact episode can contain multiple sources. Counting episodes as turns would answer a different question.

For a human comparison, first define which differences would matter in practice. For example, choose an acceptable range for the difference in omission rates before inspecting the test pairs. Estimate the difference and its uncertainty. A wide interval spanning both acceptable and unacceptable differences leaves fidelity unresolved. Resample whole human dyads. For software contrasts, resample matched seed groups across conditions. Keep model-training seeds distinct from simulation seeds. Show individual distributions and uncertainty, identify any tuning on those data and repeat with varied starts, swapped seats and alternative partners. A technical check cannot establish a participant’s experience of shared presence.

### Record with each experiment

- Software revision and [version DOI](https://doi.org/10.5281/zenodo.25320264), environment, data version, selection rules, preprocessing settings, partition and training seeds.
- Architecture, validation criterion, selected epoch, checkpoint and export digests, conversion errors and held-out losses with baselines.
- Both controllers, seats, layout, simulator mode, evaluation seeds, first-press definition, omissions, timing distribution, equipment and interruption handling.
- Which findings came from fixed inputs, closed-loop simulations or human observations. Share code and synthetic examples. Keep participant traces, identifiers and private run files out of public issues.

## Measurement code

Copy the entire block into `measure.cjs`. For your own trusted export, change only `./agents/lstm_imitation.js` to `./agents/my_lstm.js` and rerun in a fresh process. The script loads local JavaScript, so review any added controller first. It writes no trial files. All block durations are in milliseconds.

```js
// Save as measure.cjs next to index.html. Run with node measure.cjs.
const P = require("./src/pce_sim.js");
require("./agents/lstm_imitation.js");
require("./agents/simple_rule.js");
const [model, rule] = P.agents;
const { performance } = require("node:perf_hooks");

const warm = new P.Trial(model, rule, 0).run(); // Exclude one warm-up trial.
if (!warm.done) throw Error("Incomplete warm-up");
for (const layout of ["standard", "varied"]) {
  for (const seat of [0, 1]) {
    const pair = seat === 0 ? [model, rule] : [rule, model];
    const ms = [];
    const rows = [];
    for (let seed = 1; seed <= 9; seed++) {
      const t = new P.Trial(...pair, seed, { layout });
      while (!t.done) {
        const start = performance.now();
        for (let j = 0; j < P.SUBSTEPS; j++) t.step();
        ms.push(performance.now() - start);
      }
      const c = t.click[seat];
      rows.push({
        seed, pressSeconds: c?.t ?? null,
        partnerOnly: c?.pressMask === P.CONTACT.partner,
        credited: c?.target === "partner",
        graceCredit: c?.target === "partner" && c.grace,
        ambiguousCredit: c?.target === "partner" && c.ambiguous,
        bothPartnerOnly: t.click.every(x => x?.pressMask === P.CONTACT.partner),
        episodes: t.contacts(seat)
      });
    }
    ms.sort((a, b) => a - b);
    const q = p => ms[Math.ceil(ms.length * p) - 1];
    console.log(JSON.stringify({
      model: model.label, layout, seat, rows,
      blocks: ms.length, p50: q(.5), p95: q(.95), p99: q(.99), max: q(1),
      over20ms: ms.filter(x => x > 20).length
    }));
  }
}
```

## Credits and sources

Aleksandra Psyllos developed the original simulator and imitation agent. The Embodied Cognitive Science Unit at the Okinawa Institute of Science and Technology developed the release and reproducibility materials. This work was supported by MEXT Supporting Pioneering Research through AI for 1,000 Discovery challenges Program (SPReAD) Japan Grant Number JPMXP1726281281.

AI assisted in drafting this guide and its measurement example. The reported software checks used generated trials and the public release. No participant recordings were used for those checks.

- [Perceptual Crossing 1.0.0, Psyllos and the Embodied Cognitive Science Unit](https://doi.org/10.5281/zenodo.25320264). Cite the software and identify the revision of this guide separately.
- [ECSU-PCE dataset description, Lerique et al.](https://doi.org/10.31219/osf.io/6hjfy) and [behavioral files](https://osf.io/7hfec/).
- [Experimental device, Estelle et al. (2024)](https://doi.org/10.1371/journal.pone.0305283) and [human perceptual crossing, Froese, Iizuka and Ikegami (2014)](https://doi.org/10.1038/srep03672).
