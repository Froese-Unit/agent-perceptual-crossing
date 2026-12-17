# Changes

## 1.0.0 · First public edition

- Added the total objective to training plots and clarified how batch averages differ from held-out metrics. Build records now include additional agents registered as shown in the guide.
- Updated the optional training environment to Keras 3.16.0 and added a hash-pinned Python 3.12 dependency set. The browser needs neither Python nor Keras.
- Preserved the original `tools/export_model.py` command for exporting a model. Both commands now check the same graph and predictions, avoid overwrites and use the current simulator's random streams. Added a matched-input model comparison.
- Switching the keyboard to the opposite seat now retains the chosen opponent. Added a pause shortcut, clear startup and plug-in errors, a reserved player name and quicker access to results.
- The page now starts with the imitation agent and the simple rule. Keyboard play always begins a fresh trial on the selected side. A practice reveal is logged and cleared at restart.
- The play area owns game keys. Pause, resume, focus loss, shorter contacts and window interruptions have explicit behavior. Downloads can be retried. Auto-download applies only when an agent trial completes.
- Added opt-in varied starts, separate random streams, stable motion integration and tolerance at exact edges. **Seeds in the default protocol can give different trajectories from the original simulator.** Select legacy mode for existing simulations. Original model coefficients, decision timing, score window and CSV columns are preserved.
- Episodes with multiple sources are counted separately. Click records distinguish simultaneous, newly arrived and previous contacts. Exact replay JSON accompanies the optional rounded CSV.
- Agent validation now checks mandatory click flags, model shapes, numerical values and sampling. Examples distinguish logits from probabilities.
- Added command-line simulation and replay, independent numerical reference, browser and engine tests, and a live-versus-recording exercise. No comparative performance claims or human-study validation accompany these changes.
- Integrated the original notebooks and their updated training settings. The revised recipe raises the epoch limit from three to 1,000. The synthetic check still uses three. Added validated inputs, pair checks, stable time bins, masking for first-bin presses, held-out metrics and a checked checkpoint exporter. The synthetic round trip requires no human data.
