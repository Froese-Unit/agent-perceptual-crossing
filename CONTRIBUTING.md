# Contribute or check a release

## Start locally

Extract a clean archive into a directory with spaces in its name. Open the local index. Check that the page loads with networking disabled. Use a desktop keyboard for human control. The default pairing is the imitation agent against the rule. The example trials and test suite use generated actions only.

| Symptom | Check |
| --- | --- |
| Blank canvas or empty menus | Extract the entire ZIP. Check `src` and `agents` are beside `index.html`. Restore the original files if an added script fails. |
| No movement or clicks | Choose a keyboard player, click the ring to focus it, and check whether the trial is paused. Space activates a focused checkbox or button. |
| No sound | Check the sound option and press an arrow in the play area. Browsers can require a gesture to start audio. The orange contact pulse also works silently. |
| Missing download | Complete a trial first. Check the browser's downloads, permissions and selected directory. Click the CSV or replay button again. |
| A plug-in fails | Read the on-page error. Start with the [template guide](docs/agents.md). Select a working agent or restore a clean copy. |
| A historical seed differs | Check agents, order, layout and version. Use the legacy command in [README](README.md). |

## Automated checks

Use Node 24 or 26 and Python 3.9 or newer. Core checks need no packages. Run these checks locally. The optional workflow for Node 24 and Python 3.12 on macOS, Windows and Linux is manual. It does not run on pushes or pull requests. Verify the exact revision and platforms before claiming support.

```sh
node scripts/manifest.cjs --check
node --test
python3 scripts/check_model.py
node scripts/challenge.cjs --seeds 9 --blind
```

The reference checker compares the embedded coefficients and all 451 discretized input pairs, then 12,000 decisions across original and current self-play. The [model card](docs/model.md) explains the scope. Record operating system, runtime versions, revision, SHA-256 and any deviations. The reference CSV for the historical self-play trial at seed 1 has digest `f2673e1fdf63ff55bc515bd1dd14a40f7908d59d8799dfb722ba61151c1877a2`.

For optional browser tests, install the locked Playwright dependency in the ignored `scripts/node_modules`. These commands use the repository root. Installing test dependencies and matching browser binaries needs internet access. Running the simulator does not.

```sh
cd scripts
npm ci --ignore-scripts --omit=optional
npx --no-install playwright install chromium webkit firefox
cd ..
node scripts/browser-check.cjs chromium webkit firefox
```

Use `chrome` or `msedge` to test an installed Google Chrome or Microsoft Edge. The script checks actual download events, synthetic keyboard input, hidden information, practice mode, time controls and action replay. Run a manual Safari and Edge smoke test separately. A browser engine test alone cannot validate all browser versions or physical timing.

## Before proposing a change

1. Use a branch. Keep trial files in `runs/`. Clear notebook outputs and execution counts before staging. Inspect the staged changes before committing. Do not commit personal or study data, credentials, downloaded files or unreviewed models. Mark example records as synthetic.
2. Add a regression test for the behavior you changed. Document any change in the clock, scoring, layout or seed streams in [the protocol](docs/protocol.md) and [changelog](CHANGELOG.md). Preserve old replay or specify the last compatible revision.
3. After reviewing changes to the shipped files, regenerate `src/build.js` with `node scripts/manifest.cjs`. Add new controller paths to the file list if distributing them. This is a build record, not a runtime integrity check.
4. Run the checks. Verify an offline launch, both keyboard seats, focus loss and recovery, changes in speed, repeat, cancellation and retry, and the user agent recipe. Repeat at narrow widths and high zoom. Check the archived ZIP as well as your checkout.
5. Describe the behavior and tests in the review request. For ordinary defects, report the revision, browser or Node version and a minimal synthetic example. Follow [security guidance](SECURITY.md) for sensitive reports.

Before publishing a release, verify credits, source and model rights, model provenance, documentation and checksums for the reviewed snapshot. Include the exact version, date and archive identifier in the citation metadata once assigned.
