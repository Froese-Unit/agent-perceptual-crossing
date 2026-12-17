#!/usr/bin/env python3
"""Compare packaged JavaScript inference with an independent Python reference.

Run with Python 3.9+ and Node on PATH. No external packages or training files.
The checker reads the built-in model only and does not write any data.
"""
import hashlib
import json
import math
import operator
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UNITS = 64
MOVES = 41
TICK = 0.46875
TOLERANCE = 1e-8  # Absolute, for double precision inference on identical inputs.
WEIGHT_DIGEST = "849095846b8b2402e31eed0342b7395dae9bd0f469a3d0f285b1415f7c215fd8"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def check_weights(weights):
    """Hash the parameter values, independent of JSON formatting and newlines."""
    shapes = {
        "kernel": 2 * 4 * UNITS,
        "recurrent": UNITS * 4 * UNITS,
        "bias": 4 * UNITS,
        "moveKernel": UNITS * MOVES,
        "moveBias": MOVES,
        "clickKernel": UNITS,
        "clickBias": 1,
    }
    check(weights.keys() == shapes.keys(), "Unexpected parameter names")
    digest = hashlib.sha256()
    for key, count in shapes.items():
        values = [weights[key]] if key == "clickBias" else weights[key]
        check(isinstance(values, list) and len(values) == count, f"Bad shape for {key}")
        check(all(map(finite, values)), f"Nonfinite or nonnumeric value in {key}")
        digest.update(struct.pack(f"<{count}d", *values))
    check(digest.hexdigest() == WEIGHT_DIGEST, "Coefficients differ from the reference model")
    print(f"{sum(shapes.values()):,} finite parameters. SHA-256 {digest.hexdigest()}")


def dot(x, y):
    # Independent reduction order and compensated sum, unlike the JS inner loop.
    return math.fsum(map(operator.mul, x, y))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def predict(w, rows):
    """Column-wise Python reference for the stated gate and head layout."""
    width = 4 * UNITS
    recurrent = [w["recurrent"][j::width] for j in range(width)]
    move_head = [w["moveKernel"][j::MOVES] for j in range(MOVES)]
    h = [0.0] * UNITS
    c = [0.0] * UNITS
    for row in rows:
        x = row["moved"] / 2.5
        y = row["buzz"]
        z = [dot(h, column) + x * w["kernel"][j] + y * w["kernel"][j + width] + w["bias"][j]
             for j, column in enumerate(recurrent)]
        inputs, forget, update, output = (z[j:j + UNITS] for j in range(0, width, UNITS))
        c = [sigmoid(f) * old + sigmoid(i) * math.tanh(g)
             for old, i, f, g in zip(c, inputs, forget, update)]
        h = [sigmoid(o) * math.tanh(cell) for o, cell in zip(output, c)]
        logits = [dot(h, column) + bias for column, bias in zip(move_head, w["moveBias"])]
        yield logits, sigmoid(dot(h, w["clickKernel"]) + w["clickBias"])


def random_stream(seed, legacy=False):
    """Mulberry32, emulating unsigned 32-bit arithmetic with Python integers."""
    mask = (1 << 32) - 1
    state = seed & mask
    if legacy and state == 0:
        state = 1
    while True:
        state = (state + 0x6D2B79F5) & mask
        t = ((state ^ (state >> 15)) * (state | 1)) & mask
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & mask
        yield (t ^ (t >> 14)) / 2**32


def sample(scores, draw):
    peak = max(scores)
    mass = [math.exp(score - peak) for score in scores]
    target = draw * math.fsum(mass)
    for j in range(MOVES):
        if math.fsum(mass[:j + 1]) > target:
            return (j - 20) * TICK
    raise ValueError("No move selected")


def compare(name, weights, rows, seeds=None):
    """Replay fixed inputs so a divergent sample cannot hide its cause."""
    if seeds is not None:
        move_seed, click_seed = seeds
        moves = random_stream(move_seed, legacy=click_seed is None)
        clicks = moves if click_seed is None else random_stream(click_seed)
        clicked = False
        last_move = 0.0
    max_logit = max_click = 0.0
    for j, (row, (scores, chance)) in enumerate(zip(rows, predict(weights, rows)), 1):
        where = f"{name}, step {j}"
        check(len(row["logits"]) == MOVES and all(map(finite, row["logits"])), f"Bad logits at {where}")
        check(finite(row["chance"]) and 0 <= row["chance"] <= 1, f"Bad click chance at {where}")
        error = max(abs(a - b) for a, b in zip(scores, row["logits"]))
        click_error = abs(chance - row["chance"])
        check(error <= TOLERANCE and click_error <= TOLERANCE, f"Inference mismatch at {where}")
        max_logit = max(max_logit, error)
        max_click = max(max_click, click_error)
        if seeds is not None:
            check(row["moved"] == last_move, f"Movement feedback mismatch at {where}")
            last_move = sample(scores, next(moves))
            click = not clicked and next(clicks) < chance
            check(last_move == row["move"] and row["click"] is click, f"Action mismatch at {where}")
            clicked |= click
    result = "all actions matched" if seeds is not None else "input grid"
    print(f"{name} ({len(rows)} steps, {result})  max errors  logits {max_logit:.3g}  click {max_click:.3g}")


def main():
    output = subprocess.check_output(["node", "test/model.test.cjs", "--trace"], cwd=ROOT)
    data = json.loads(output)
    weights = data["weights"]
    check_weights(weights)
    grid = data["grid"]
    expected = {(i * TICK, j / 10) for i in range(-20, 21) for j in range(11)}
    check(len(grid) == 451 and {(r["moved"], r["buzz"]) for r in grid} == expected,
          "Incomplete input grid")
    compare("Grid", weights, grid)
    for mode in ("legacy", "current"):
        for player, side in enumerate(data[mode], 1):
            compare(f"{mode} player {player}", weights, side["rows"], (side["seed"], side["clickSeed"]))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Model check failed: {error}")
