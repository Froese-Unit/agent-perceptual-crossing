"""Check a trusted local Keras checkpoint and write a new offline PCE agent.

From the repository root, with the training environment and Node on PATH:
  python training/export_model.py training/runs/example/model.keras --check-only
  python training/export_model.py training/runs/example/model.keras --name my_lstm

The source must be a stateless forward LSTM acting on [moved / 2.5, buzz]
at each step. Feed its sequence to a 41-way movement head and optionally
a first-click head. Only load checkpoints whose provenance you trust.
Keras safe mode is an additional precaution. It cannot isolate custom code.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
N_MOVES = 41

# Only the repository's simulator receives input, as JSON, through stdin.
NODE_REFERENCE = """
const {lstm} = require("./src/pce_sim.js");
const {weights, sequences} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const results = sequences.map(rows => {
  const step = lstm(weights);
  return rows.map(inputs => {
    const {moveLogits, clickChance} = step(inputs);
    return [...moveLogits, clickChance];
  });
});
process.stdout.write(JSON.stringify(results));
"""


class ExportError(ValueError):
    """A user-facing diagnostic containing no checkpoint paths or model names."""


def require(condition, message):
    if not condition:
        raise ExportError(message)


def graph(model):
    """Identify the two roles by width. Reject hidden transforms and extra outputs."""
    import keras

    layers = keras.layers
    require(len(model.inputs) == 1 and tuple(model.inputs[0].shape) == (None, None, 2),
            "Expected a variable-length sequence with two input features.")
    recurrent = [layer for layer in model.layers if type(layer) is layers.LSTM]
    heads = [layer for layer in model.layers if type(layer) is layers.Dense]
    inputs = [layer for layer in model.layers if type(layer) is layers.InputLayer]
    require(len(recurrent) == len(inputs) == 1 and len(model.layers) == 2 + len(heads),
            "Expected one input, one LSTM and only direct Dense heads.")
    lstm = recurrent[0]
    expected = dict(return_sequences=True, return_state=False, go_backwards=False,
                    stateful=False, use_bias=True, activation="tanh", recurrent_activation="sigmoid")
    config = lstm.get_config()
    for key, value in expected.items():
        require(config.get(key) == value, f"Expected LSTM {key}={value}.")
    require(lstm.input is model.inputs[0], "The LSTM must read the input directly.")
    require(sorted(h.units for h in heads) in ([N_MOVES], [1, N_MOVES]),
            "Expected a 41-class movement head and optionally one click head.")
    require(len(model.outputs) == len(heads), "Unexpected number of outputs.")
    for head in heads:
        require(head.input is lstm.output and any(head.output is out for out in model.outputs),
                "Each head must read the LSTM sequence directly and be a model output.")
        allowed = ("linear", "softmax") if head.units == N_MOVES else ("linear", "sigmoid")
        require(head.use_bias and head.get_config()["activation"] in allowed,
                f"Dense({head.units}) must have a bias and a {allowed[0]} or {allowed[1]} activation.")
    move = next(h for h in heads if h.units == N_MOVES)
    click = next((h for h in heads if h.units == 1), None)
    return lstm, move, click


def weights_for(model, *, no_click=False):
    """Flatten the three LSTM arrays and each direct head in Keras row order."""
    import numpy as np

    lstm, move, click = graph(model)
    n = lstm.units
    shapes = {
        "kernel": (2, 4*n), "recurrent": (n, 4*n), "bias": (4*n,),
        "moveKernel": (n, N_MOVES), "moveBias": (N_MOVES,)
    }
    params = lstm.get_weights() + move.get_weights()
    if click is not None:
        shapes.update(clickKernel=(n, 1), clickBias=(1,))
        params += click.get_weights()
    require(len(params) == len(shapes), "Unexpected number of weight arrays.")
    weights = {}
    for (key, shape), array in zip(shapes.items(), params):
        require(array.shape == shape and np.issubdtype(array.dtype, np.floating)
                and np.isfinite(array).all(), f"Expected finite floating-point {key} of shape {shape}.")
        if no_click and key in ("clickKernel", "clickBias"):
            continue
        values = [round(float(x), 9) for x in array.ravel(order="C")]
        weights[key] = values[0] if key == "clickBias" else values
    return weights


def compare_inference(model, weights, *, no_click=False):
    """Compare the recorded graph with the simulator, including head activations."""
    import keras
    import numpy as np

    _, move, click = graph(model)
    has_click = click is not None and not no_click
    require(("clickKernel" in weights) == ("clickBias" in weights) == has_click,
            "Source and export disagree about the click head.")

    # Cross all 41 moves and 11 contact levels in 11 sequences with fresh memory.
    j = np.arange(451)
    x = np.column_stack((((j % 41) - 20) * 0.46875 / 2.5, (j % 11) / 10))
    x = x.reshape(11, 41, 2).astype("float32")
    predictions = keras.tree.flatten(model(x, training=False))

    def result(head):
        index = next(i for i, tensor in enumerate(model.outputs) if tensor is head.output)
        y = np.asarray(predictions[index], dtype="float64")
        require(y.shape == (11, 41, head.units) and np.isfinite(y).all(), "Invalid source predictions.")
        return y

    movement = result(move)
    probability = np.zeros((11, 41, 1))
    if has_click:
        probability = result(click)
        if click.get_config()["activation"] == "linear":
            probability = 0.5 + 0.5 * np.tanh(probability / 2)
    expected = np.concatenate([movement, probability], axis=-1)

    request = json.dumps({"weights": weights, "sequences": x.tolist()}, allow_nan=False)
    reply = subprocess.check_output(["node", "-e", NODE_REFERENCE], cwd=ROOT,
                                    input=request, text=True, timeout=30, stderr=subprocess.PIPE)
    actual = np.asarray(json.loads(reply), dtype="float64")
    require(actual.shape == expected.shape and np.isfinite(actual).all(), "Invalid simulator predictions.")
    # The JS helper emits movement logits and a click probability. A Dense
    # softmax in Keras needs one normalization on the JS side only.
    quantity = "logits"
    if move.get_config()["activation"] == "softmax":
        scores = actual[..., :-1]
        ratios = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores[:] = ratios / ratios.sum(axis=-1, keepdims=True)
        quantity = "probabilities"
    delta = np.abs(actual - expected)
    # Keras generally runs in float32. The simulator uses doubles.
    require(np.allclose(actual, expected, rtol=1e-5, atol=5e-5),
            f"Source and simulator disagree. Largest absolute difference {delta.max():.6g}.")
    click_note = (f"click probability error {delta[..., -1].max():.6g}"
                  if has_click else "clicks disabled, zero probability verified")
    print(f"451 steps matched. Maximum movement {quantity} error {delta[..., :-1].max():.6g}, {click_note}.")


def render(weights, name, label=None):
    """Generate an agent without embedding filesystem paths, run IDs or model names."""
    label = f"Trained LSTM ({name})" if label is None else label
    require(isinstance(label, str) and label.strip() and label.isprintable(),
            "Choose a nonempty, printable one-line label.")
    require(label.strip() != "You (keyboard)", "Choose a label other than the reserved keyboard name.")
    label_js = json.dumps(label, ensure_ascii=True).replace("<", "\\u003c")
    payload = json.dumps(weights, allow_nan=False, separators=(",", ":"))
    units = len(weights["bias"]) // 4
    has_click = "clickKernel" in weights
    click_init = """
    const clicks = separate ? PCE.random(options.clickSeed) : movement;
    let clicked = false;""" if has_click else ""
    click_action = """const click = !clicked && clicks() < result.clickChance;
      if (click) clicked = true;""" if has_click else "const click = false;"
    description = f"LSTM, {units} units, " + ("first-click head" if has_click else "movement only")
    return f"""// PCE imitation agent. Movement is in ring units per 20 ms.
(function () {{
  "use strict";
  PCE.addAgent({label_js}, function (moveSeed, options) {{
    const net = PCE.lstm(WEIGHTS);
    const separate = options && !options.legacy && options.clickSeed !== undefined;
    const movement = PCE.random(moveSeed, {{ legacy: !separate }});{click_init}
    return function step(moved, buzz) {{
      const result = net([moved / 2.5, buzz]);
      const move = (PCE.sample(result.moveLogits, movement) - 20) * 0.46875;
      {click_action}
      return {{ move, click }};
    }};
  }}, "{description}");
  const WEIGHTS = {payload};
}})();
"""


def export(path, name, check_only=False, *, label=None, no_click=False, out_dir=None):
    require(path.is_file() and path.suffix == ".keras", "Supply a trusted local .keras file.")
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name)
            and not re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]|template|simple_rule|lstm_imitation",
                                 name, flags=re.IGNORECASE),
            "Choose a new unreserved filename using letters, digits, underscores or hyphens.")
    directory = ROOT / "agents" if out_dir is None else Path(out_dir)
    target = directory / (name + ".js")
    if not check_only:
        require(directory.is_dir(), "Choose an existing output directory.")
        require(not target.exists() and not target.is_symlink(), "Agent already exists. Choose a new --name.")
    import keras

    try:
        model = keras.models.load_model(path, compile=False, safe_mode=True)
    except Exception:
        raise ExportError("Cannot open the checkpoint. Check its Keras format and environment.") from None
    weights = weights_for(model, no_click=no_click)
    text = render(weights, name, label)
    compare_inference(model, weights, no_click=no_click)
    example = ROOT / "agents/lstm_imitation.js"
    if example.is_file():
        declaration = re.search(r"const WEIGHTS = (\{[^;]+\});", example.read_text(encoding="utf-8"))
        if declaration:
            print("Coefficients equal to bundled example after rounding:", json.loads(declaration.group(1)) == weights)
    with path.open("rb") as source:
        print("Source checkpoint SHA-256", hashlib.file_digest(source, "sha256").hexdigest())
    if not check_only:
        # Exclusive creation remains decisive even if another writer races the preflight.
        with target.open("x", encoding="utf-8", newline="\n") as output:
            output.write(text)
        print(f"Created {target.name}.")
        if directory.resolve() == (ROOT / "agents").resolve():
            print(f'Register it in index.html with <script src="agents/{target.name}"></script>.')
        else:
            print("Copy the agent to agents/ before registering its script in index.html.")


def main(*, original_label=False):
    parser = argparse.ArgumentParser(description="Check and export a trusted locally trained PCE LSTM.")
    parser.add_argument("checkpoint", type=Path, help="A trusted .keras file")
    parser.add_argument("--name", help="New agent filename without .js, e.g. my_lstm")
    parser.add_argument("--label", help="One-line name shown in the player menus")
    parser.add_argument("--no-click", action="store_true", help="Omit click weights and never click")
    parser.add_argument("--out-dir", type=Path, help="Existing directory for the new agent, default agents/")
    parser.add_argument("--check-only", action="store_true", help="Run parity checks without writing an agent")
    args = parser.parse_args()
    if not args.name and not args.check_only:
        parser.error("--name is required to create a new agent")
    label = args.label if args.label is not None else (args.name if original_label else None)
    export(args.checkpoint, args.name or "check", args.check_only,
           label=label, no_click=args.no_click, out_dir=args.out_dir)


def cli(*, original_label=False):
    try:
        main(original_label=original_label)
    except ExportError as error:
        sys.exit(f"Export failed: {error}")
    except ImportError:
        sys.exit("Export failed: install the training dependencies.")
    except subprocess.SubprocessError:
        sys.exit("Export failed: check Node and the local simulator.")
    except OSError:
        sys.exit("Export failed: check local files, Node and the output directory.")
    except (ValueError, TypeError, RuntimeError):
        sys.exit("Export failed: unsupported graph, parameters or output.")


if __name__ == "__main__":
    cli()
