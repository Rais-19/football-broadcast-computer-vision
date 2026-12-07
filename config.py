import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best.pt")

CLASS_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
BALL_ID, GOALKEEPER_ID, PLAYER_ID, REFEREE_ID = 0, 1, 2, 3

INPUT_DIR = os.path.join(PROJECT_ROOT, "input_videos")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output_videos")
STUBS_DIR = os.path.join(PROJECT_ROOT, "stubs")

CONF_THRESHOLD = 0.3
IMG_SIZE = 1280
TEAM_OVERRIDES = {15: 1, 50: "ref", 31: 1}    # 1 = red, 2 = white, "ref" = referee
TEAM_OVERRIDE_FRAMES = [(35, 450, None, 1)]   # (track id, first frame, last frame or None, team)