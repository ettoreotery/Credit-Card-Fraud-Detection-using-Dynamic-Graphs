"""
Central path resolution.

Every path is derived from this file's location, so scripts behave the same regardless of the
working directory they are launched from.
"""
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent

RAW_DATA = ROOT / 'data' / 'raw'
PROCESSED_DATA = ROOT / 'data' / 'processed'
RESULTS = CODE / 'results'
SAVED_MODELS = RESULTS / 'models'
SAVED_METRICS = RESULTS / 'metrics'
LOGS = RESULTS / 'logs'


def processed_dataset(name: str) -> Path:
    """directory holding ml_<name>.csv, ml_<name>.npy and ml_<name>_node.npy"""
    return PROCESSED_DATA / name
