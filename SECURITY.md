# Local use, trust and privacy

The bundled simulator runs offline. It has no login, analytics, server, participant database or file upload. CSV and JSON downloads use the browser's local download facility. Check where the browser saves files, especially on shared or synchronized devices.

- **Use only trusted scripts.** A plug-in has access to the page and can observe inputs, read hidden trial state or stop the interface. Review its source and provenance before adding it. The browser policy limits resource loading, but it does not isolate plug-ins. Do not treat this page as a secure evaluator of third-party submissions.
- **Treat keyboard traces as behavioral records.** Files can contain trajectories, game key timing, settings and click behavior. Keep them out of version control. Use only generated software trials in bug reports. Follow your study's approved consent, access, storage and retention procedures before collecting human data.
- **Keep a clean copy.** Verify the exact downloaded revision and model. Do not run arbitrary model files or scripts supplied with a bug report. The replay command reads JSON and uses recorded actions. Only open files of reasonable size from a known source.
- **Report sensitive issues privately** to the repository maintainers using the research contact on the [unit’s OIST page](https://www.oist.jp/research/research-units/ecsu/access). Put “Perceptual Crossing security report” in the subject line. Include the software revision and affected component. Do not post secrets, private logs or participant information to public channels.

## Optional training tools

Use a clean Python 3.12 environment and the [hash-pinned installation](training/README.md). The offline browser does not use Python. The converter and notebook can load Keras checkpoints, which must come from a trusted source. The converter checks the graph **after** loading it. Keras safe mode and these checks do not provide isolation for a model downloaded from an unknown contributor.

For a dependency review, check `training/requirements.lock` with `pip-audit --require-hashes --disable-pip -r training/requirements.lock` in a separate tooling environment, and run `npm audit --package-lock-only` in `scripts/`. These checks consult remote package databases. Only send public dependency metadata. Record the date and versions because published advisories change. Repeat the synthetic workflow in a fresh environment after updates.
