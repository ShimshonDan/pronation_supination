from pathlib import Path

# ============================
# ПУТИ/ФЛАГИ
# ============================
INPUT_PATH = Path(r".\data")          # файл ИЛИ папка
OUTPUT_DIR = Path(r".\ps_results")
SUMMARY_LOG = OUTPUT_DIR / "pipeline_summary.jsonl"  # суммарный лог по всем видео
LOG_FILE = OUTPUT_DIR / "pipeline.log"
SAVE_PLOTS = True

# Расширения для сканирования
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}

# ============================
# CONFIG — EXTRACTOR
# ============================
FOREARM_POINTS = ["radial_styloid", "ulnar_styloid"]
AUTO_INIT = True
INIT_LOOKAHEAD_FRAMES = 30
AUTO_INIT_PROX_DIST = 60       # px от запястья вдоль предплечья
AUTO_INIT_LAT_OFFSET = 15      # px латеральный сдвиг для разнесения семян
TPL_SIZE = 41
SEARCH_RADIUS = 32
MAX_HANDS = 1
DET_CONF = 0.6
TRK_CONF = 0.6

HAND_LANDMARK_NAMES = {
    0: "wrist",
    1: "thumb_cmc",
    2: "thumb_mcp",
    3: "thumb_ip",
    4: "thumb_tip",
    5: "index_mcp",
    6: "index_pip",
    7: "index_dip",
    8: "index_tip",
    9: "middle_mcp",
    10: "middle_pip",
    11: "middle_dip",
    12: "middle_tip",
    13: "ring_mcp",
    14: "ring_pip",
    15: "ring_dip",
    16: "ring_tip",
    17: "pinky_mcp",
    18: "pinky_pip",
    19: "pinky_dip",
    20: "pinky_tip",
}
SELECTED_NAMES = ["wrist", "index_mcp", "pinky_mcp", "index_tip", "pinky_tip", "thumb_tip"]

# ============================
# CONFIG — VALIDATOR
# ============================
MIN_COVERAGE = 0.60
MAX_GAP_FRAMES = 15
MIN_DURATION_S = 8.0
MIN_FPS = 15.0
MIN_MOTION_DEG = 15.0
MAX_FOREARM_JUMP_RATIO = 0.10
FOREARM_JUMP_PX = 30.0

# ============================
# CONFIG — ANALYZER
# ============================
MIN_AMP_DEG = 10.0
PAUSE_VEL_DEG_S = 10.0
PAUSE_MIN_MS = 150
MAX_CV_PERIOD = 0.30
MIN_SMOOTH_IDX = 0.50
MAX_PAUSE_RATIO = 0.10
MIN_AMP_DEG_MEAN = 30.0
FATIGUE_DROP_PCT = 0.20
WIN_MED_S = 0.50
WIN_AVG_S = 0.20

USE_SIGN_FROM_DEPTH = True
LATENCY_HOLD_S = 1.0