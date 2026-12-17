# Read a saved trial

For a full record, download **Replay JSON** after the trial. The **CSV** button exports a smaller controller-style view. Both refer to the last completed trial identified on screen. Save before another trial completes. Automatic downloads cover CSVs from newly completed agent trials only. Switching to keyboard play disables automatic downloads.

## CSV columns

The UTF-8 file has a header and one row every 2 ms, with periods as decimal separators. Suffix 0 denotes Player 1 and suffix 1 denotes Player 2.

| Field | Meaning |
| --- | --- |
| `index` | Integer sample 0 through 29,999 |
| `timestamp` | Simulated seconds 0 through 59.998 |
| `static_object_0`, `static_object_1` | Centers of the two private fixed objects, in ring units |
| `motor_0_vibrate_software`, `motor_1_vibrate_software` | Binary contact flags before position rounding. These represent the simulated world. Display updates and audio output occur separately. |
| `pos0`, `pos1` | Positions rounded to the nearest 0.46875-unit tick, wrapped to [0, 600) |
| `button0`, `button1` | Button-down state. Find the first 0-to-1 transition per player. A held button may stay high for many rows. Preserve omissions. |
| `shadow_delta0`, `shadow_delta1` | Offset from each avatar to its shadow, +150 ring units |

### Worked example

From the repository root, create a `runs` folder and run `node scripts/trial.cjs --seed 1 --out runs/example`. Here are two rows of the bundled LSTM versus simple rule trial, omitting the intervening rows.

```csv
index,timestamp,static_object_0,static_object_1,motor_0_vibrate_software,motor_1_vibrate_software,pos0,button0,shadow_delta0,pos1,button1,shadow_delta1
0,0,129,429,0,0,0,0,150.0,300,0,150.0
1229,2.458,129,429,0,0,422.8125,0,150.0,593.90625,1,150.0
```

At 2.458 s the rule agent presses with no current contact. The JSON field `click[1].target` records shadow because the latest eligible contact preceded the press. Player 2's exact position was 594. The CSV rounds this to 593.90625. Avoid inferring exact targets from these rounded positions.

### Load a browser file directly

Use a file path rather than assuming a laboratory naming convention. This Python example uses only the standard library. Choose a file you downloaded.

```python
import csv
from pathlib import Path

path = Path("runs/example.csv")
previous = [0, 0]
first = [None, None]
with path.open(encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        for player in range(2):
            down = int(row[f"button{player}"])
            if down and not previous[player] and first[player] is None:
                first[player] = float(row["timestamp"])
            previous[player] = down
print(first)  # [12.658, 2.458] for the example above
```

Keep simulation files separate from recordings in a study. Some existing readers discover files only under specific directory and filename patterns. Use a separate import directory and keep the original filename, revision, seed, simulation flag and controller identities in the mapping. Never rename simulated trials into a participant cohort.

## JSON checks

Use this example to import the summary of a simulated trial. Choose the matching files and run from the repository root. The command fails on a byte mismatch, including changed line endings. It writes nothing to the input files.

```python
import json
import subprocess

result = subprocess.run([
    "node", "scripts/trial.cjs", "--replay", "runs/example.json",
    "--csv", "runs/example.csv",
], check=True, capture_output=True, encoding="utf-8")
row = json.loads(result.stdout)
assert row["simulation"] and row["csvVerified"]
print(row["seed"], row["labels"], row["keyboardSide"], row["csvSHA256"])
```

Keep the `simulation` flag and digest with the results. A simulator record can include human actions. In a trusted export, `keyboardSide` is 0 or 1 for keyboard play, −1 for two software agents and null if unknown. Treat unknown or keyboard records as private. This field is self-reported. Omit `--csv` to replay a JSON file alone, which leaves `csvVerified` false.

Replay recomputes all simulation samples from the commands, including the sampled keyboard actions. [Protocol](protocol.md) defines the masks, timing, seeds and scoring fields.

In browser exports, `metadata` includes the build record, initial speed, keyboard side (−1 for watch mode), sound preference, practice flag, trial number, elapsed time, longest frame and interruptions. Event entries include a sample index and elapsed milliseconds. They describe game keys in the play area, releases of focus, display contact changes, timing gaps, pauses, speed, sound and reveal changes. For game keys, `row` is the next unprocessed sample at dispatch. `eligibleRow` prevents an input from applying to a decision that predates dispatch when several samples are processed in one frame. Short Space taps latch until a decision or loss of focus. These software events do not measure physical cue latency. The build record lists declared source digests from packaging time. Local edits can make it stale. Replay does not authenticate metadata or validate model training.

The simulation pauses keyboard trials on lost window focus or a frame gap over 100 ms. Returning to the game resets held keys. A display frame reports any contact since the preceding frame. A pulse can therefore appear longer than a 2 ms sample. The history graph uses a coarser 20 ms sample. Use the record for quantitative work.
