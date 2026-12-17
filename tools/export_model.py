"""Original CLI for exporting a trusted local Keras checkpoint.

python tools/export_model.py path/to/model.keras --name my_lstm --label "My LSTM"

Both commands share graph checks, numerical verification and exclusive output
creation. The original command uses --name as its default display label.
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from export_model import cli

    cli(original_label=True)
