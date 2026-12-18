# Train and check an imitation agent

Read the [methods guide](../docs/training-methods.md) for architecture choices, a worked training example, latency measurement and behavioral evaluation. When comparing models, stop after section 4 of the training notebook. Section 5 evaluates the test set and should run only after you select the model.

These notebooks are an **example for training your own agent**. The original author describes the settings as a template. The browser works without it. The source notebooks specify ECSU-PCE 2023, a pair-level split, one 64-unit LSTM and two prediction heads. A recipe alone cannot identify a historical checkpoint.

## Try a complete run with generated data

Start in the repository root with Python 3.12 and Node.js 24 or 26. Create a fresh environment. On macOS or Linux use the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=":all:" -r training/requirements.lock
python -m unittest discover -s training -p "test_*.py"
python training/smoke.py
```

On Windows, replace the first two commands with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell, or use `.venv\Scripts\python.exe` directly for the remaining commands. Dependency resolution requires a supported TensorFlow wheel and an internet connection. The [lock file](requirements.lock) pins the 58 resolved packages and their allowed distribution hashes. [requirements.txt](requirements.txt) lists the direct dependencies for maintainers. Regenerate the lock and rerun the synthetic checks and advisory scan before changing versions. The 3.16.0 Keras pin updates the training tools. Historical model settings may differ. Load only checkpoints you created or have independently verified. Record all resolved versions with `python -m pip freeze` for your run.

The smoke test runs the actual notebook cells on ten artificial pairs in a new temporary directory. It trains for three epochs, checks the saved validation winner on held-out synthetic sequences, exports to a temporary agent, compares Keras against the JavaScript engine and plays a 60-second simulated trial. It verifies exact replay and discards all generated files. The synthetic scores do not measure imitation of human players.

## Run the notebooks on authorized recordings

1. Use a fresh working copy and a private data location. Open [1_preprocessing.ipynb](1_preprocessing.ipynb) in a notebook application with the environment above and `training/` as the working directory. For example, install JupyterLab separately in that environment, change into `training/` and run `jupyter lab`.
2. Follow the [ECSU-PCE 2023 behavioral archive](https://osf.io/7hfec/) terms. Record the archive version and digest. Point `DATA` at the extracted folder containing `pce*/trials/pair_*_trial_*.csv`. Do not mix in simulator downloads. Keep recordings, derived arrays, pair IDs and all run artifacts outside version control.
3. Set `EXCLUDE_PAIRS` to the pair tokens excluded under your chosen protocol. The default starts with all available pairs before the game-level quality check. For example, `EXCLUDE_PAIRS = (31,)` omits pair 31 and retains pair 32 if present. This example does not establish the historical training selection. The raw behavioral archive and other preprocessed releases can have different inclusion criteria. Record these choices separately from the per-game buzz check. Check trial completeness and first-trial vibration logging before interpretation. A 95% overall match can conceal a localized recording fault.
4. Run preprocessing once. Check the counts, missing bins, first-bin presses and rejection summary. Save the input provenance and exclusion decisions privately with the run. The final cell writes `data_2023.npz`. Move an existing archive aside before rerunning. Each input trajectory contributes all its eligible time steps to one split. Both sides of every pair stay together. This protects against leakage across games of a pair. It assumes different pair tokens represent disjoint people.
5. In a fresh kernel, run [2_training.ipynb](2_training.ipynb). Settings are at the top. Set a run name, freeze model choices before inspecting the test results and retain the output directory. Use validation to select the checkpoint. The full recipe permits up to 1,000 epochs with patience 300. This can take hours on CPU. The synthetic check explicitly limits training to three epochs. A short run verifies the workflow and cannot validate the published performance of a specific model.
6. From the repository root, replace `RUN` below with the new folder name. Use only a checkpoint you trained or have independently verified. Loading model files entails running trusted software. The exporter checks the network structure and predictions. It cannot establish a checkpoint's origin or rights.

```sh
python training/export_model.py training/runs/RUN/model.keras --check-only
python training/export_model.py training/runs/RUN/model.keras --name my_lstm
```

The original command also works. Use either command once per output name.

```sh
python tools/export_model.py training/runs/RUN/model.keras --name my_lstm --label "My LSTM"
```

Both commands require a trusted local model and Node. They read a single forward, variable-length LSTM, a 41-way Dense movement head and optionally a one-unit click head. The heads must attach directly to the recurrent sequence. Other hidden widths and head names are allowed. Linear or softmax movement outputs and linear or sigmoid click outputs are checked in the matching scale. The code compares 451 inputs before writing and refuses to overwrite an agent. Use `--no-click` to leave out the click weights. Use `--out-dir` for an existing private folder, then copy the agent to `agents/` if needed. Both commands accept `--label`. Without it, the original command displays the filename stem and the training command displays “Trained LSTM” with the stem in parentheses.

Add `<script src="agents/my_lstm.js"></script>` after the other agent scripts in `index.html` and reload. The checkpoint digest identifies the source file. The exporter also compares rounded parameters if the reference agent is installed. Keep new weights private until cleared. Follow the [agent guide](../docs/agents.md#first-run) to regenerate the build record and verify that it includes your agent before recording a trial.

## What the data mean

Raw samples use the file timestamps, which need not be evenly spaced. The preprocessor summarizes them in 20 ms bins (50 decisions per second). It uses the final position in each bin and the fraction of recorded samples with contact. Missing bins carry forward position and buzz. The first bin uses the initial position as the movement reference. `LEGACY_BINNING=True` restores the original timestamp reader and flooring for comparisons. It leaves the first-bin click fix in place.

The movement target is next-bin displacement in encoder ticks, clipped to ±20. The click target at step `k` predicts the first press in bin `k+1`. When the press occurs in the first bin there is no prior example for it. The entire click loss for that trajectory is masked. Movement training still uses it. A trajectory with no click contributes negative click labels throughout. The browser separately scores the location of a press. Its [sample clock and 500 ms allowance](../docs/protocol.md) are simulator conventions. A predicted first press is not a prediction of correct partner detection.

The first plot shows the total objective. The lowest validation value selects the checkpoint. Keras can average the two component curves over batches of unequal size, so the curves need not sum to the total. The masked click curve includes zero contributions after a press. Use the held-out metrics for direct per-step comparisons.

Each run saves `config.json`, `metadata.json`, `history.csv`, `model.keras`, `curves.png` and `metrics.json`. Movement and click losses are reported separately on held-out pairs against a frequency baseline. The click evaluation is per eligible step. A low aggregate error can coexist with poor prediction of rare presses. Inspect omissions and timing in closed-loop trials before drawing behavioral conclusions. Exact retraining may vary across platforms and libraries.
