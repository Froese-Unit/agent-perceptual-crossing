# LSTM imitation agent

Choose **LSTM (imitation)** in a player menu to try the bundled recurrent agent.
Use it to study how a controller responds to contact, or as a worked example for
[a new agent](agents.md). It runs locally. It makes a fresh state for each player
at the start of each trial. Its weights stay fixed.

## What the example establishes

The original implementation describes a Keras model trained for imitation of
human play. This package reproduces **inference from the included coefficients**.
The [supplied training code](../training/README.md) identifies the ECSU-PCE
2023 behavioral archive and provides a pair-level split, preprocessing,
training and evaluation. The original checkpoint, exact run settings, exclusions
and held-out performance corresponding to the embedded coefficients remain
unverified. The name describes the intended behavior. No human equivalence,
social perception, or accuracy on new participants has been established.

The example contains weights as JSON embedded in the [agent](../agents/lstm_imitation.js).
The checks require no participant records. The model runs locally without a
download from a model provider. See the [availability note](../README.md#credit-and-availability)
for the license covering these coefficients. If you add a model, document its source and the
license covering its weights.

## Inputs and outputs

At each 20 ms decision the two inputs are the player's displacement in ring units
divided by 2.5 and the fraction of the previous interval spent in contact. A new
trial starts at zero displacement and zero contact. The contact input does not
distinguish the other avatar, its shadow and a fixed object.

A forward LSTM has 64 units and starts with zero hidden and cell states. For each
step the implementation projects the inputs and previous hidden state, adds a bias
and splits the result into four blocks in Keras order. The input, forget and output
gates use sigmoid. The candidate uses tanh. With elementwise products, the new cell
is the forget gate times the old cell plus the input gate times the candidate. The
new hidden state is the output gate times tanh of the new cell.

- **Movement.** A linear head gives 41 scores. Softmax at temperature 1 defines a
  categorical draw. Class 0 is −20 ticks, class 20 is stationary, and class 40 is
  +20 ticks. One tick is 0.46875 ring units.
- **Click.** The training target is a first press in the next 20 ms bin,
  conditional on no earlier press. The agent applies sigmoid to the second
  linear head and takes a Bernoulli draw until the first success. The simulator
  records a success at the [current decision sample](protocol.md#time-and-action-order),
  with no further 20 ms delay. This distinction matters when comparing press
  timing to recordings. A trial can end without a click.

The simulator normally supplies separate movement and click seeds. This lets two
controllers see the same movement draws even if their click times differ, provided
the seeds and inputs match. The original sampling order used a single stream,
drawing the move first, then a click only until the first success. For a historical
comparison, run a trial with `{legacy: true}` as its fourth argument. Record the
mode, seeds, layout, agent versions and input trace alongside any results.

## Verify inference

From the repository root, run these checks with Node.js and Python 3.9 or newer.
On Windows, `py -3` can replace `python3`. Both use only standard libraries.

```sh
node --test test/model.test.cjs
python3 scripts/check_model.py
```

The Node tests pin both original action sequences for trial seed 1, check fresh
copies against interleaved copies, and vary the click seed while holding the
movement seed and inputs fixed. The independent Python calculation compares
41 scores and one probability at each step using double precision and a
maximum absolute error of `1e-8`. It checks all 451 combinations of 41 movement
values and 11 contact fractions in one recurrent sequence. It also checks
12,000 sampled actions exactly across both sides of a 60 s trial in each mode.
It uses the same inputs as JavaScript, so a mismatch can be located at its first
step. This checks the model and sampler. Separate simulator tests cover the world.

## Reference conversion format

The historical converter stored these arrays in row-major order, rounding each
coefficient to nine decimal places. Each row of this table follows the preceding
one in the checksum. Encode each numeric value as an IEEE 754 little-endian
64-bit float, with no separators or metadata.

| Field | Shape before flattening | Meaning |
| --- | --- | --- |
| `kernel` | 2 × 256 | Two inputs to four gates |
| `recurrent` | 64 × 256 | Previous hidden state to gates |
| `bias` | 256 | Gate biases |
| `moveKernel` | 64 × 41 | Movement projection |
| `moveBias` | 41 | Movement offsets |
| `clickKernel` | 64 × 1 | Click projection |
| `clickBias` | Scalar | Click offset |

The 19,882 coefficients have SHA-256
`849095846b8b2402e31eed0342b7395dae9bd0f469a3d0f285b1415f7c215fd8`.
This identifies the numeric payload. It does not authenticate its training source.

## Train a new model

The [training and methods guide](training-methods.md) explains how to choose an architecture, test timing and compare a new controller with the bundled agent in live trials.

The [preprocessor](../training/1_preprocessing.ipynb) checks both players’ contact
signals and groups games by pair for the train, validation and test partitions.
The [training notebook](../training/2_training.ipynb) allows up to 1,000 epochs with patience 300,
seed 0, a batch size of 32 and Adam at 0.001. It optimizes next-movement
categorical and first-click binary cross-entropies with equal loss weights.
Only steps up to the first click are eligible for the click loss. It selects the
lowest validation loss and reports held-out prediction metrics against training
frequencies. The author supplied these settings as an example. The exact settings and data used for the historical model remain unverified.

Use the [exporter](../training/export_model.py) on a trusted locally trained
checkpoint. It checks the rounded coefficients against the bundled example and tests 451 input pairs in 11 fresh sequences. Both [export commands](../training/README.md) also support other hidden widths and movement-only models. The comparison uses absolute tolerance 0.00005 plus relative tolerance
0.00001 for float32 Keras versus rounded weights in double precision. The
independent Python reference above tests the same embedded coefficients with a
tighter tolerance.

## Comparing a source model

After exporting your own 64-unit two-head model, run this from the project root.

```sh
node scripts/compare.cjs agents/my_lstm.js
```

This command reads only the literal weight object in the candidate script. It compares the digest and every coefficient at export precision. It then feeds both networks the same recorded observations from seed 1 reference self-play in both modes and both seats. Each of the four sequences starts from zero state. The 12,000 steps are correlated. They cover two example interactions.

- Movement total variation averages half the sum of the absolute differences between the 41 class probabilities. Zero indicates agreement. Mode agreement compares the most probable classes.
- Click probability differences are averaged through each reference player's first press, inclusive, or through the end if the player never presses.
- Matching coefficients establish equivalence at nine decimal places. They cannot identify the original checkpoint uniquely. Similar predictions can arise from different weights. A free-running controller also changes its future inputs, so evaluate closed-loop behavior separately.

### Verifying provenance

1. Record the checkpoint hash, software versions, data identifier, permitted uses,
   cohort exclusions, split by dyad before windowing, signal alignment and scaling,
   time binning and first-click labels. Obtain the training and evaluation commands.
2. Confirm the two heads attach directly to the LSTM output. Check activation
   choices, feature order and state reset explicitly. Compare flattened parameters
   after conversion against the digest above. Never run unknown checkpoints.
3. Starting at zero state, feed identical synthetic sequences to both implementations.
   Compare per-step scores before softmax, or probabilities with probabilities when
   only normalized outputs are available. Apply sigmoid to click logits once.
   Match the first differing step before comparing free-running trajectories.
   Document precision and a tolerance appropriate to the source runtime.
4. Compare sampled actions with identical uniform draws, including the first click
   and later movements. Assess imitation separately on authorized held-out dyads,
   reporting uncertainty and no-click rates. Keep participant records out of
   plugins, tests and issue reports.
