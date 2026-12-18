# Perceptual Crossing

**Can you tell whether someone is responding to you?** Move around a circular track. A partner, a moving shadow and a fixed object all give you the same contact signal. You get one guess about when you have found the partner.

Watch two agents, play against either one, or add your own controller. The simulator works offline from a local folder. It uses a simplified contact cue and keyboard control. It is intended for exploration and computational experiments. A partner hit alone cannot establish recognition of another agent.

![One player's view of a 600-unit ring with a partner, a shadow and a private fixed object. All three give the same contact cue.](docs/ring.svg)

## Try it in a browser

1. Download the [version 1.0.0 ZIP](https://github.com/Froese-Unit/agent-perceptual-crossing/releases/download/v1.0.0/agent-perceptual-crossing-1.0.0.zip) or choose **Code → Download ZIP** on GitHub. Extract the **whole folder**. On Windows, choose **Extract All** first. Open [index.html](index.html) from the extracted folder in a desktop browser. No installation or server is required.
2. **Watch** the red imitation LSTM and the blue rule agent. Red and blue discs are players. A hollow circle is a moving shadow. A square is a fixed object. The orange pulse indicates contact for Player 1. Use 10× speed to finish a trial in about six seconds.
3. **Play** by choosing **You (keyboard)** for either player. This starts a fresh 60-second trial at 1×. The partner, objects and trace disappear. Changing either player or the start condition resets the trial. Switching keyboard sides keeps your opponent.
4. Move with **←** and **→**. On contact, turn around, stop or double back. Press **Space** when you think you have found your partner. The trial continues after the first click. In the play area, **P** pauses or resumes and **Enter** starts again.
5. **Inspect** the result and trace. The solid lines show players, the dashed line the other player's shadow and the dotted line your fixed object. Orange marks are sampled contact. Turn off **Repeat agent trials** to hold a completed agent trial on screen.

Click the ring or tab to the play area if you were adjusting controls. Keyboard focus stays on controls while you use them. A lost window focus or a long display interruption pauses keyboard play. Use **Resume** to continue. Sound is optional. The orange cue works without sound.

**Try varied starts.** Opposite starts let you predict the other player's initial location. Varied starts change the relative separation and avoid initial contact. Revealing the partner marks the whole trial as practice, even after hiding them again. Each new keyboard trial starts hidden.

## Read a result

- **First click** counts. The score uses the most recent contact up to and including 500 ms before the click. A press can also coincide with a new contact that the agent has yet to sense. The results distinguish simultaneous sources and delayed credit.
- **Episodes** count stretches of contact spanning at least 30 ms. Gaps shorter than 30 ms are bridged. A stretch containing several sources counts as mixed. A short contact can earn click credit without becoming a counted episode.
- **CSV** contains 30,000 samples at 2 ms intervals. Positions are rounded to encoder ticks. Signal values come from the simulation before rounding. Use the [column guide](docs/records.md) to load a file.
- **Replay JSON** keeps full positions, actual decisions, sensory inputs, per-source contacts, scoring and trial settings. Save it when you need exact reconstruction. Both buttons refer to the **last complete trial**, identified by players and seed. Save before a later trial finishes. A download request can be retried. Automatic downloads apply to future agent completions only.

Keyboard records can describe individual behavior. Keep them private. Only install agent scripts you trust. They execute on the same page as the simulation. See [privacy and security](SECURITY.md).

## Reproduce a trial

Optional developer tools use **Node.js 24 or 26**, with no npm install. Open a terminal in the extracted folder. Create an empty `runs` folder for local output, then run these commands.

```sh
node scripts/trial.cjs --seed 1 --p1 lstm --p2 rule --out runs/example
node scripts/trial.cjs --replay runs/example.json --csv runs/example.csv
```

Compare `csvSHA256` in both summaries. The reference for this pairing and seed in the default layout is `d46570c9f709c1f7a0c92e6422002dc6913eaafc144964a5a240433bbc50a101`. The first command writes `example.csv` and `example.json`. The second rebuilds the trial from recorded actions and checks the simulation record, without loading the original agents. Use a new output name on each run. To check browser downloads, substitute the two paths in quotes. Omit `--csv` for a JSON-only replay.

Agent options are `lstm`, `rule` and `stationary` (the unchanged template). Use `--layout varied` to change the starting geometry. To reproduce trials from the original simulator, use `node scripts/trial.cjs --legacy --p1 lstm --p2 lstm --seed 1`. The default random streams and contact precision have changed. See [simulation rules and compatibility](docs/protocol.md).

## Build your own agent

Copy [agents/template.js](agents/template.js) to `agents/my_agent.js`. Give it a new name, set `SPEED` to `2` and uncomment its script line near the end of `index.html`. Reload the page. Choose the new agent in either menu.

Each controller gets the distance it moved and a contact fraction every 20 ms. It returns a movement and a boolean click. The [agent guide](docs/agents.md) covers the interface, random seeds, examples and common mistakes. The [model card](docs/model.md) documents the 64-unit recurrent network and the limits of reproducing its training.

## Train and export a controller

The [training and methods guide](docs/training-methods.md) follows a controller from human trajectories to real-time interaction. It includes an example you can run without participant data to measure compute time and see why a credited hit can differ from contact at the instant of a press.

The optional [training workflow](training/README.md) takes you from recorded actions to a two-head Keras LSTM, through a held-out evaluation, to a local JavaScript agent. To try the whole pipeline without any recordings, use Python 3.12 in a separate environment with Node on your path.

```sh
python -m pip install --require-hashes --only-binary=":all:" -r training/requirements.lock
python training/smoke.py
```

This creates artificial trajectories in a temporary directory, runs both notebooks and checks the new controller against the simulator. The bundled browser agent remains unchanged. Training a new agent and reproducing the historical checkpoint are separate tasks. Both the [original conversion command](tools/export_model.py) and the training command support named agents. Use `node scripts/compare.cjs agents/my_lstm.js` to compare your own 64-unit two-head export with the reference model on identical input histories.

## Try the responsiveness challenge

An important part of a physical agent's world is another agent whose next move may depend on its own. Can a model use its actions to distinguish a responsive partner from a recording?

```sh
node scripts/challenge.cjs --seeds 9 --blind
```

The [exercise](docs/challenge.md) replays an interaction, changes the focal player's movement and checks whether sensory feedback diverges. A second control ignores the contact signal entirely. Treat these as diagnostic examples. There is no competitive ranking.

## Verify and contribute

```sh
node scripts/manifest.cjs --check
node --test
python3 scripts/check_model.py
```

The last check uses only the Python standard library and Node. On Windows use `py -3` in place of `python3`. See [developer checks and troubleshooting](CONTRIBUTING.md) for browser testing, expected results and support. [Changes since the original simulator](CHANGELOG.md) include differences that affect interpretation.

## Credit and availability

Aleksandra Psyllos designed and implemented the original simulator and imitation agent. Further development and reproducibility work by the Embodied Cognitive Science Unit, Okinawa Institute of Science and Technology. This work was supported by MEXT Supporting Pioneering Research through AI for 1,000 Discovery challenges Program (SPReAD) Japan Grant Number JPMXP1726281281.

Cite [Perceptual Crossing 1.0.0 on Zenodo](https://doi.org/10.5281/zenodo.25320264) or use [CITATION.cff](CITATION.cff). Identify the exact revision, model, protocol and settings. The [MIT license](LICENSE) covers the simulator, the training and export code, the documentation and the original 19,882 coefficients embedded in the [imitation agent](agents/lstm_imitation.js). No participant recordings or separate training checkpoints are bundled. The [external behavioral archive](https://osf.io/7hfec/), third-party dependencies and any agents you obtain separately have their own terms.

## References

- Auvray, M., Lenay, C., & Stewart, J. (2009). Perceptual interactions in a minimalist virtual environment.
  *New Ideas in Psychology*, *27*(1), 32–47. https://doi.org/10.1016/j.newideapsych.2007.12.002
- Froese, T., Iizuka, H., & Ikegami, T. (2014). Embodied social interaction constitutes social cognition
  in pairs of humans: A minimalist virtual reality experiment. *Scientific Reports*, *4*, 3672.
  https://doi.org/10.1038/srep03672
- Di Paolo, E. A., Rohde, M., & Iizuka, H. (2008). Sensitivity to social contingency or stability of interaction? Modelling the dynamics of perceptual crossing. New Ideas in Psychology, 26(2), 278–294. https://doi.org/10.1016/j.newideapsych.2007.07.006
