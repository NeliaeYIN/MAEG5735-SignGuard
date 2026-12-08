"""Global configuration for the SignGuard traffic-sign recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "gtsrb"
CACHE_DIR = ROOT / "data" / "cache"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
DEMO_DIR = ROOT / "demo"

for _d in (CACHE_DIR, MODEL_DIR, RESULT_DIR, FIG_DIR, DEMO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 48
NUM_CLASSES = 43
SEED = 42

# GTSRB class id -> sign name (official ordering)
CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing >3.5t", "Right-of-way",
    "Priority road", "Yield", "Stop", "No vehicles", "Trucks prohibited",
    "No entry", "General caution", "Curve left", "Curve right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows right", "Road works",
    "Traffic signals", "Pedestrians", "Children crossing", "Cyclists crossing",
    "Ice or snow", "Wild animals", "End speed+passing limits", "Turn right",
    "Turn left", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout", "End no passing",
    "End no passing >3.5t",
]

# Classes whose misinterpretation is safety critical for an ADAS
CRITICAL_CLASSES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 13, 14, 17]
SPEED_LIMIT_CLASSES = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}

CORRUPTIONS = ["blur", "motion", "fog", "dark", "noise", "jpeg"]
