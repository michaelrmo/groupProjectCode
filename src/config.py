# Setting constants so we aren't in a situation where results are replicable
from pathlib import Path

import numpy as np


SEED = 0
SEEDS = [0, 1, 2]  # the 3 test-run seeds (noise segment choice, MiniRocket filters)

WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
TARGET_WORD = "stop"
SPLITS = ["train", "val", "test"]

SEEN_NOISE = ["doing_the_dishes", "exercise_bike", "running_tap"]   # first half train, second half test
UNSEEN_NOISE = ["dude_miaowing", "white_noise", "pink_noise"]       # test only, whole file

# Audio settings
SR = 16000
CLIP_SAMPLES = 16000      
N_FFT = 400             
HOP = 160
N_FRAMES = 1 + CLIP_SAMPLES // HOP   # 101 time frames per clip, basically accounting for padding
N_MELS = 40               
N_CHUNKS = 5              
PCEN_TS = [0.06, 0.1, 0.2, 0.4]
MINIROCKET_KERNELS = 10000

# Hyperparameter things
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]
ALPHA_GRID = list(np.logspace(-3, 3, 10)) #https://www.sktime.net/docs/examples/transformation/minirocket/
CV_FOLDS = 5

# Thresholds
STOP_MISS_TARGET = 0.02   
GAINS_DB = [-30, -20, -10, 10]
FADE_DB = (-20, 0)
SNRS_DB = [20, 10, 0]
AUG_GAIN_DB = (-30, 10)
AUG_SNR_DB = (0, 30)
N_BOOTSTRAP = 1000


# Some paths
VALIDATION_LIST = "./data/validation_list.txt"
TESTING_LIST = "./data/testing_list.txt"

# Output files and noise folder
NOISE_DIR = "./data/_background_noise_"
CLIPS_CSV = "./splits/clips.csv"
NOISE_CSV = "./splits/noise_assignment.csv"
FIGURES_DIR = "./figures"
RESULTS_DIR = "./results"
FEATURES_DIR = "./features"
MODELS_DIR = "./models"
