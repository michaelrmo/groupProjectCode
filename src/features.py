# Creating yet another mini library of modular functions to get the features. Defined in one place so its easier
# to manage and make sure all features are calculated the same way.
import librosa
import numpy as np

from src import config

# As referenced here: https://www.tensorflow.org/hub/tutorials/yamnet
YAMNET_URL = "https://tfhub.dev/google/yamnet/1"


# Mel spectrogram with our shared settings, gives a 40 x 101 grid for a 1 second clip
# power=2 is the energy (used for log-mel), power=1 is the magnitude (used for PCEN)
def melSpectrogram(audio, power=2.0):
    return librosa.feature.melspectrogram(
        y=audio,
        sr=config.SR,
        n_fft=config.N_FFT,
        hop_length=config.HOP,
        n_mels=config.N_MELS,
        power=power,
    )


# Log-mel in dB
# ref=1.0 is a fixed reference, so turning a clip down by 20 dB really does take 20 off every value.
# The default ref=np.max would rescale every clip to its own loudest point, meaning each clip would be normalised 
# top_db=None stops librosa from cutting off the quiet values
def logMel(audio):
    mel = melSpectrogram(audio, power=2.0)
    return librosa.power_to_db(mel, ref=1.0, top_db=None)


# CMVN on a log-mel grid. for each band, take away its average over time and divide by its spread
# This cancels out a steady volume change, but not a fade
# Here is an article I used to understand it: https://apxml.com/courses/applied-speech-recognition/chapter-2-feature-extraction-for-speech/feature-normalization-techniques
def cmvn(logMelGrid):
    bandMeans = logMelGrid.mean(axis=1, keepdims=True)
    bandStds = logMelGrid.std(axis=1, keepdims=True)

    # The small number stops a divide by zero if a band is completely flat
    return (logMelGrid - bandMeans) / (bandStds + 1e-8)


# PCEN: each band gets divided by its own recent level
# Heres a paper that goes into depth, https://ieeexplore.ieee.org/ielaam/97/8539853/8514023-aam.pdf?tag=1
# I also used a reddit post to understand it better, i will find it later and link it
# timeConstant is how far back (in seconds) the running average looks
def pcen(audio, timeConstant):
    grids = pcenGrids(audio, [timeConstant])
    return grids[timeConstant]


# PCEN at several time constants at once, so the mel spectrogram only gets worked out once
# Gives back a dictionary of {time constant: grid}
def pcenGrids(audio, timeConstants):
    # librosa's PCEN expects values on the scale of integer audio, so the float audio gets scaled up by 2**31
    mel = melSpectrogram(audio, power=1.0) * 2**31

    grids = {}
    for timeConstant in timeConstants:
        grid = librosa.pcen(mel, sr=config.SR, hop_length=config.HOP, time_constant=timeConstant)
        grids[timeConstant] = grid.astype("float32")

    return grids


# Turns a 40 x 101 grid into 240 numbers so the linear models can use it
# 5 chunks in time, the average of each band in each chunk (200 numbers), then each band's spread over the clip (40)
def chunkedStats(grid):
    # Dividing the mel spectrogram into 5 chunks
    chunks = np.array_split(grid, config.N_CHUNKS, axis=1)

    # Getting the average value for each mel band for each chunk
    chunkMeans = []
    for chunk in chunks:
        chunkMeans.append(chunk.mean(axis=1))

    bandStds = grid.std(axis=1)

    return np.concatenate(chunkMeans + [bandStds]).astype("float32")


# Turns PCEN grids into MiniRocket features (9996 numbers per clip) for model 4
# miniRocket has to be fitted already. Its done in batches because sktime gives back a big float64 table,
# and each batch gets turned into float32 straight away to halve the memory (32gb of ram is not enough gng)
def miniRocketFeatures(miniRocket, grids, batchSize=5000):
    batches = []
    for start in range(0, len(grids), batchSize):
        batch = np.array(grids[start:start + batchSize])
        batchFeatures = miniRocket.transform(batch)
        batches.append(np.asarray(batchFeatures, dtype="float32"))

    return np.concatenate(batches)


# Runs model 4's three steps in order on some PCEN grids: MiniRocket, then the scaler, then the ridge
# model4 is the dictionary saved by notebook 4. Gives back the ridge's score for every word (one column per word)
def model4Scores(model4, grids):
    features = miniRocketFeatures(model4["miniRocket"], grids)
    scaled = model4["scaler"].transform(features)
    return model4["ridge"].decision_function(scaled)


# Model 4's predicted word for each grid, the word with the highest score
def model4Predict(model4, grids):
    scores = model4Scores(model4, grids)
    return model4["ridge"].classes_[np.argmax(scores, axis=1)]


# Loads the pretrained YAMNet model from tensorflow hub, the import in the function is weird yes
# but these are used as modules so it only needs importing when called
# Also its only imported here such that incase it breaks everything else still works
def loadYamnet():
    import tensorflow_hub as hub
    return hub.load(YAMNET_URL)


# YAMNet embedding for one clip. the raw 16 kHz audio goes in, we average its 1024 outputs over time
def yamnetEmbed(yamnetModel, audio):
    scores, embeddings, spectrogram = yamnetModel(audio)
    return embeddings.numpy().mean(axis=0).astype("float32")
