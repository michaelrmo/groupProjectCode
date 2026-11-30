# Seperate file to handle all types of clips the same way
# Basically a mini library with functions that we commonly need
import numpy as np
import pandas as pd
import soundfile as sf

from src import config


# Loads a clip and pads or cuts it to exactly 1 second
# Nothing is trimmed or normalised
def loadClip(path):
    audio, sampleRate = sf.read(path, dtype="float32")

    # Every clip shoudl be 16kHz single channel, we're just double checking
    # Its a bit redundant but good to be thorough I suppose
    if sampleRate != config.SR:
        raise ValueError(f"{path} is {sampleRate} Hz, expected {config.SR} Hz")
    if audio.ndim != 1:
        raise ValueError(f"{path} isn't mono")

    # Zero padding at the end if the clip is shorter than 1 second
    if len(audio) < config.CLIP_SAMPLES:
        padding = np.zeros(config.CLIP_SAMPLES - len(audio), dtype="float32")
        audio = np.concatenate([audio, padding])

    # Cutting it down if its longer than 1 second (none are in our data but just in case)
    audio = audio[:config.CLIP_SAMPLES]

    return audio


# Loads one noise file and only gives back the part we're allowed to use
# noiseRow is a row from splits/noise_assignment.csv, part is either "train" or "test"
def loadNoise(noiseRow, part):
    audio, sampleRate = sf.read(f"{config.NOISE_DIR}/{noiseRow['file']}", dtype="float32")

    # Picking the start and end sample for the part we want
    if part == "train":
        start = noiseRow["trainStart"]
        end = noiseRow["trainEnd"]
    else:
        start = noiseRow["testStart"]
        end = noiseRow["testEnd"]

    # Unseen noise has no train part as it shouldnt be used for training
    if pd.isna(start):
        raise ValueError(f"{noiseRow['file']} is unseen noise and can't be used for training")

    return audio[int(start):int(end)]
