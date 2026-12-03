"""Config and paths. Large outputs go to $JEV_DIR (default ~/scratch/jev_rag), never the repo."""
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DECISION_RAG_SRC = ROOT.parent / "decision_rag" / "src"
if str(DECISION_RAG_SRC) not in sys.path:  # the decider interface and the corpus tables live in decision_rag
    sys.path.insert(0, str(DECISION_RAG_SRC))


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "config.yaml").read_text())


def data_dir():
    return Path(os.environ.get("JEV_DIR", Path.home() / "scratch" / "jev_rag"))


def splits_dir():
    """Question splits and pilot pages: small, deterministic from the seed, kept in the repo (like decision_rag)."""
    return Path(os.environ.get("JEV_SPLITS_DIR", ROOT / "splits"))
