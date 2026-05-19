from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_MODEL_PATH = MODEL_DIR / "mnist_model.h5"
DEFAULT_EPSILONS = [0.0, 0.01, 0.10, 0.15, 0.20, 0.25, 0.30]

