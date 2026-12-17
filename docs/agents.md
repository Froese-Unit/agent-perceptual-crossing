# Add a local agent

Start with the [template](../agents/template.js). It stands still until you set a speed. The [rule agent](../agents/simple_rule.js) uses contact loss to reverse direction. The [LSTM](../agents/lstm_imitation.js) samples movements and clicks from a recurrent network.

**Run only code you trust.** A plug-in is ordinary JavaScript running on the same page as both players. It can inspect or change shared state, observe keyboard input, use browser capabilities or stall the page. The two sensor arguments describe the intended experiment. The page cannot enforce blindness or isolate untrusted code. Review scripts before loading them, especially before a keyboard trial. Use a fresh copy of the simulator for development. Keep any human recordings private.

## First run

Use a plain-text code editor. On macOS, avoid saving rich text. On Windows, show file name extensions and check that the file ends in `.js` exactly. Match the case in the script path, especially on Linux. The player label `You (keyboard)` is reserved.

1. Copy `agents/template.js` to `agents/my_agent.js`. Give `NAME` a unique label and change `SPEED` from `0` to `2`.
2. Open `index.html` in a text editor. Near the bottom, uncomment the line for your file. It should read `<script src="agents/my_agent.js"></script>`. Keep it after the simulator and UI scripts.
3. Reload `index.html` in your browser. Select your agent on one side and the simple rule on the other. At speed 2 your avatar moves at 100 ring units per simulated second and clicks when contact starts. That first contact can be with a fixed object or a shadow.
4. Try your agent on both sides to check that each copy has its own memory. Then choose the keyboard on one side to try it yourself.

Before recording a reproducible trial, run `node scripts/manifest.cjs` from the project root, then `node scripts/manifest.cjs --check` and reload the page. The build record includes extra agents registered with the exact script tag shown above. Use a plain filename such as `my_agent.js` directly in `agents/`. Check that your file appears in `src/build.js`. For other ways of loading scripts, record their hashes separately. Keep the resulting build record private if it identifies a private agent.

## Write the decision rule

Each file calls `PCE.addAgent(label, factory, description)` once. The description is optional. For example, this agent slows down while in contact and clicks once after three consecutive decisions with some contact.

```js
PCE.addAgent("Slow on contact", function (moveSeed, options) {
  const random = PCE.random(moveSeed, options);
  const direction = random() < 0.5 ? -1 : 1;
  let streak = 0;
  let clicked = false;

  return function step(moved, buzz) {
    streak = buzz > 0 ? streak + 1 : 0;
    const click = !clicked && streak >= 3;
    if (click) clicked = true;
    return { move: direction * (buzz > 0 ? 1 : 3), click };
  };
}, "Slows down on contact and clicks after three positive readings.");
```

The simulator calls the factory separately for each player at the start of every trial. Keep memory, network state and random generators inside the factory. Share only immutable constants between instances. Avoid `this`, global state, wall time, `Math.random()` and knowledge of the other player. Keep each call fast and synchronous. Promises and asynchronous models cannot run inside `step`.

| Value | Meaning |
| --- | --- |
| `moved` | Your previous move after clipping, in ring units. Positive is clockwise. Initially zero. |
| `buzz` | Fraction of the ten preceding 2 ms samples with any contact, from 0 to 1. Multiple simultaneous sources give one buzz. |
| `move` | One finite number for the next 20 ms, clipped to ±9.375 ring units. One encoder tick is 0.46875 units. The ring has 600 units. |
| `click` | A boolean at every decision. Use `false` for a movement-only model. The first true decision scores. Later presses still appear in the recording. |

A 60-second trial has 3,000 decisions. With zero-based sample indices, the first decision is at index 9 (18 ms), then 19, 29 and so on. At index `i`, the agent sees buzz from `i - 10` through `i - 1`, with zero before the first sample. A press is recorded at `i`. Scoring uses the most recent contact at that sample or within the preceding 500 ms. Check the recorded source mask for simultaneous contacts before interpreting a click. Movement begins on the next sample, so the last decision can register a click but has no remaining time to move. Match this ordering when aligning model inputs with a recording.

## Randomness and replay

Use `PCE.random(seed)` to get a repeatable function returning values in `[0, 1)`. The factory receives a movement seed and an options object with `clickSeed` and `legacy`. In the default mode, use `PCE.random(moveSeed)` for movement and `PCE.random(options.clickSeed)` for stochastic clicks. Separate streams let you change a click policy without changing which random numbers drive movement. A one-argument factory that only needs the movement seed still works.

For comparisons, record the simulator version, agent files and parameters, layout, trial seed and side assignment. Swap sides and use multiple seeds. A fixed start can reward strategies based on timing alone. Compare the standard and varied layouts before attributing success to responsiveness. Repeating the same agent code and seed on the same runtime checks reproducibility. A human trial additionally requires the recorded actions.

The supplied LSTM uses the original shared random stream for legacy trials and calls made without a click seed. It draws movement first, then a click only until the first click occurs. In Node, `new PCE.Trial(a, b, seed, { legacy: true })` selects the legacy rules. Preserve the original agent code and draw order when reproducing an older trial.

## Use a trained model

Convert inputs to the scale and time step used during training. The supplied LSTM receives `[moved / 2.5, buzz]`. Its 41 movement scores correspond to −20 through +20 ticks. See the [model card](model.md) for limits on interpreting this example.

**`PCE.sample(logits, random)` takes scores before softmax.** It returns one zero-based index. Use `-Infinity` to mask a class, leaving at least one finite score. If you already have probabilities, take the natural logarithm of each probability first. Zero maps to `-Infinity`. Check that probabilities are finite, nonnegative and sum to one before conversion.

```js
const logits = [0.25, 0, 0.75].map(Math.log);
const moves = [-2, 0, 2];
const move = moves[PCE.sample(logits, random)];
```

Call `PCE.lstm(weights)` once per player per trial. It validates and copies the weights and returns a stateful function. Pass that function one input vector per decision to get `{ moveLogits, clickChance }`. The click chance is already a probability. Omit both click parameters for a network that never clicks.

Use flat, row-major arrays or typed arrays of finite numbers. For `I` inputs, `U` units and `M` move classes, all positive, the helper expects a single forward Keras-style LSTM with sigmoid gates, tanh activation and gate order input, forget, candidate, output.

| Field | Shape before flattening |
| --- | --- |
| `kernel` | I × 4U |
| `recurrent` | U × 4U |
| `bias` | 4U |
| `moveKernel` | U × M |
| `moveBias` | M |
| `clickKernel` | U |
| `clickBias` | One scalar |

For another architecture, implement its forward pass inside your own factory. Check a fixed sequence against the original model, including its reset state, logits and click probabilities, before comparing simulated trials.

## Troubleshooting

- **Missing from a list** — Check the script path, unique name and browser console. Reload after editing.
- **Trial stops** — Check that the factory returns a function and every call returns both a finite number and a boolean. Verify weight dimensions and input length before changing the model.
- **Unexpected behavior** — Run the stationary template, then the rule, then your own agent with the same opponent. Check units, input scaling and whether you supplied logits or probabilities.
- **Developer check** — With Node installed, run `node --test test/plugins.test.cjs` from the repository root. This exercises all nine ordered pairings of the three supplied examples, replay, malformed returns and numerical validation. Add your agent explicitly to a separate test to check it.
