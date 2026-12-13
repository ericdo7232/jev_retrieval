import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# route.py writes every table to jev_rag/results/; tests (and their subprocesses) write to a temporary folder instead
import tempfile  # noqa: E402
os.environ["JEV_RESULTS_DIR"] = tempfile.mkdtemp(prefix="jev-results-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
