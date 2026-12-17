"""Synthetic checks for the two export commands. No participant data needed."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import keras
import numpy as np

import export_model as converter


def synthetic_model(units=64, move_activation="linear", click_activation="linear",
                    reverse=False, backwards=False, indirect=False, stateful=False):
    inputs = keras.Input(shape=(None, 2), batch_size=1 if stateful else None, name="features")
    state = keras.layers.LSTM(units, return_sequences=True, go_backwards=backwards,
                              stateful=stateful, name="lstm_1")(inputs)
    if indirect:
        state = keras.layers.Activation("tanh")(state)
    move = keras.layers.Dense(41, activation=move_activation, name="directions")(state)
    if click_activation is None:
        return keras.Model(inputs, move)
    click = keras.layers.Dense(1, activation=click_activation, name="press")(state)
    return keras.Model(inputs, [click, move] if reverse else [move, click])


class ExportTest(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(5)

    def test_keyboard_label_is_reserved(self):
        with self.assertRaisesRegex(ValueError, "reserved keyboard"):
            converter.render({}, "example", " You (keyboard) ")

    def test_local_checkpoint_to_new_agent(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "agents").mkdir()
            for name in ("src/pce_sim.js",):
                target = root / name
                target.parent.mkdir()
                target.write_bytes((converter.ROOT / name).read_bytes())
            path = root / "my_local_checkpoint.keras"
            synthetic_model().save(path)
            with patch.object(converter, "ROOT", root):
                converter.export(path, "example", check_only=True)
                agent = root / "agents/example.js"
                self.assertFalse(agent.exists())
                converter.export(path, "example")
                text = agent.read_text(encoding="utf-8")
                self.assertIn('PCE.addAgent("Trained LSTM (example)"', text)
                self.assertNotIn(str(root), text)
                self.assertNotIn(path.name, text)
                for invalid in ("example", "lstm_imitation", "../bad", "NuL", "template", "SiMPLE_RULE"):
                    with self.assertRaises(ValueError):
                        converter.export(path, invalid)
                self.assertEqual(agent.read_text(encoding="utf-8"), text)

    def test_original_command_and_movement_only_option(self):
        # The original entry point accepts a label, mixed-case filename and output directory.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "local_run_name.keras"
            model = synthetic_model(units=7, move_activation="softmax",
                                    click_activation="sigmoid", reverse=True)
            # Force a first-step click so that a shared random stream would shift future moves.
            model.get_layer("press").set_weights([np.zeros((7, 1)), np.array([60.0])])
            model.save(path)
            label = 'Study "B" · 試行'
            result = subprocess.run([
                sys.executable, str(converter.ROOT / "tools/export_model.py"), str(path),
                "--name", "Run-B", "--label", label, "--out-dir", str(root), "--no-click"
            ], capture_output=True, text=True, check=True, timeout=90)
            agent = root / "Run-B.js"
            text = agent.read_text(encoding="utf-8")
            for term in (str(root), path.name):
                self.assertNotIn(term, text)
                self.assertNotIn(term, result.stdout)
            self.assertNotIn("clickKernel", text)
            self.assertNotIn("clickBias", text)
            converter.export(path, "with_click", out_dir=root)
            # Execute only the two files generated from the synthetic graph above.
            check = """
const P = require("./src/pce_sim.js");
const assert = require("node:assert/strict");
require(process.argv[1]);
require(process.argv[2]);
const [silent, both] = P.agents;
const options = {clickSeed: 11, legacy: false};
const a = silent.factory(13, options), b = both.factory(13, options);
const old = both.factory(13, {legacy:true, clickSeed:13});
let diverged = false;
for (let i = 0; i < 100; i++) {
  const x = a(0, 0), y = b(0, 0), legacy = old(0, 0);
  assert.equal(x.move, y.move);
  assert.equal(x.click, false);
  assert.equal(y.click, i === 0);
  diverged ||= legacy.move !== y.move;
}
assert.ok(diverged);
const trial = new P.Trial(silent, both, 3).run();
assert.equal(trial.click[0], null);
assert.equal(trial.click[1].i, 9);
assert.equal(P.replay(trial.log()).csv(), trial.csv());
process.stdout.write(JSON.stringify(silent.label));
"""
            raw = subprocess.check_output(["node", "-e", check, str(agent), str(root / "with_click.js")],
                                          cwd=converter.ROOT, timeout=30)
            self.assertEqual(json.loads(raw), label)

    def test_nonstandard_units_single_head_and_activated_outputs(self):
        for kwargs in [
            dict(units=63), dict(units=1, click_activation=None),
            dict(units=3, move_activation="softmax", click_activation=None),
            dict(units=8, click_activation="sigmoid", reverse=True),
            dict(units=5, move_activation="softmax", click_activation="sigmoid"),
        ]:
            with self.subTest(kwargs=kwargs):
                model = synthetic_model(**kwargs)
                weights = converter.weights_for(model)
                self.assertEqual(len(weights["bias"]), 4 * kwargs["units"])
                self.assertEqual("clickKernel" in weights, kwargs.get("click_activation", "linear") is not None)
                converter.compare_inference(model, weights)

    def test_wrong_architecture_or_nonfinite_parameters(self):
        for kwargs in (dict(move_activation="sigmoid"), dict(click_activation="softmax"),
                       dict(backwards=True), dict(indirect=True), dict(stateful=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                converter.weights_for(synthetic_model(**kwargs))
        model = synthetic_model()
        click = model.get_layer("press")
        kernel, bias = click.get_weights()
        bias[0] = np.nan
        click.set_weights([kernel, bias])
        with self.assertRaisesRegex(ValueError, "clickBias"):
            converter.weights_for(model)

    def test_shape_compatible_wrong_wiring_rejected(self):
        x = keras.Input(shape=(None, 2))
        h = keras.layers.LSTM(3, return_sequences=True)(x)
        movement = keras.layers.Dense(41)(h)
        other = keras.layers.Dense(1)(x)
        with self.assertRaisesRegex(ValueError, "directly"):
            converter.weights_for(keras.Model(x, [movement, other]))
        with self.assertRaises(ValueError):
            converter.weights_for(keras.Model(x, keras.ops.softmax(movement)))

    def test_parity_detects_changed_output(self):
        for move, click in [("linear", "linear"), ("softmax", "sigmoid")]:
            with self.subTest(move=move, click=click):
                model = synthetic_model(move_activation=move, click_activation=click)
                weights = converter.weights_for(model)
                weights["moveBias"][0] += 1
                with self.assertRaisesRegex(ValueError, "disagree"):
                    converter.compare_inference(model, weights)
                weights = converter.weights_for(model)
                weights["clickBias"] += 1
                with self.assertRaisesRegex(ValueError, "disagree"):
                    converter.compare_inference(model, weights)


if __name__ == "__main__":
    unittest.main()
