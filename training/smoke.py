"""Exercise both notebooks on artificial trials in a temporary workspace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import shutil
import subprocess
import sys

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# No human files or labels. The short trials deliberately include omissions.
SIMULATE = """
const P = require('./src/pce_sim.js'), fs = require('node:fs');
const control = (direction, clickAt) => ({
  label: "Synthetic",
  factory: () => {let n = 0; return () => ({move: direction*3.75, click: ++n === clickAt});}
});
for (let i=1; i<=10; i++) {
  const t = new P.Trial(control(1, i+50), control(-1, i%2 ? 40 : 0), i);
  for(let j=0; j<1000; j++) t.step();
  const dir = 'behavioral_data/pce' + i + '/trials';
  fs.mkdirSync(dir, {recursive:true});
  fs.writeFileSync(dir + '/pair_' + i + '_trial_1.csv', t.csv());
}
"""


def notebook(filename):
    book = nbformat.read(HERE / filename, as_version=4)
    nbformat.validate(book)
    namespace = {"__name__": "__main__"}
    # Cap the synthetic run before fitting, regardless of the research budget.
    if filename == "2_training.ipynb" and not any(c.id == "config" for c in book.cells):
        raise ValueError("Cannot locate training settings")
    for index, cell in enumerate(book.cells):
        if cell.cell_type == "code":
            exec(compile(cell.source, f"{filename} cell {index}", "exec"), namespace)
            if filename == "2_training.ipynb" and cell.id == "config":
                namespace["CONFIG"].update(epochs=3, run_name="synthetic")
    return namespace


def check():
    for directory in ("src", "agents", "training"):
        Path(directory).mkdir()
    for file in ("src/pce_sim.js", "training/export_model.py"):
        shutil.copyfile(ROOT / file, file)
    subprocess.run(["node", "-e", SIMULATE], check=True)
    first = notebook("1_preprocessing.ipynb")
    if first["arrays"]["X_train"].shape != (14, 99, 2):
        raise ValueError("Unexpected synthetic split or feature shape")
    second = notebook("2_training.ipynb")
    out = second["out"]
    for artifact in ("model.keras", "metrics.json", "metadata.json", "config.json", "history.csv", "curves.png"):
        if not (out / artifact).stat().st_size:
            raise ValueError(f"Empty artifact {artifact}")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    if not meta["pair_disjointness_checked"]:
        raise ValueError("Split check was skipped")
    subprocess.run([sys.executable, "training/export_model.py", str(out / "model.keras"),
                    "--name", "synthetic"], check=True)
    subprocess.run(["node", "-e", """
const P = require('./src/pce_sim.js');
require('./agents/synthetic.js');
const [a] = P.agents;
const t = new P.Trial(a, a, 1).run();
if (!t.done || t.csv() !== P.replay(t.log()).csv()) throw Error("Trial replay failed");
console.log("Exported controller completed a full 60 s self-play trial and exact replay.");
"""], check=True)


if __name__ == "__main__":
    os.environ.update(MPLBACKEND="Agg", KERAS_BACKEND="tensorflow")
    for key in ("TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ.setdefault(key, "1")
    original = Path.cwd()
    with TemporaryDirectory(prefix="pce-synthetic-") as folder:
        try:
            os.chdir(folder)
            check()
        finally:
            os.chdir(original)
