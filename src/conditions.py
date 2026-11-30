# Having another mini library of sorts, such that all of the noise is processed the same way. All data is 
# stored as a float. They are stored as a float because WAV files are a whole integer, so "damaging" then
# (aka applying nosie) would result in the numbers being rounded to integers, losing some of the damage.
# Meaning quiet clips would lose detail and loud clips would overflow the 16 bit integer limit. Also YAMNet
# works in floats so might aswell make them all floats for consistency sake
import numpy as np


# Turns the whole clip up or down by gainDb decibels,
# for example -20 dB makes every sample 10 times smaller
def applyGain(audio, gainDb):
    multiplier = 10 ** (gainDb / 20)
    return (audio * multiplier).astype("float32")


# Fades the clip in, starting at startDb and ending at endDb (default is -20 dB rising to 0 dB)
def applyFade(audio, startDb=-20, endDb=0):
    # A different gain for every sample, going up in a straight line in dB
    gainDb = np.linspace(startDb, endDb, len(audio))
    multipliers = 10 ** (gainDb / 20)
    return (audio * multipliers).astype("float32")


# Adds a random 1 second bit of noise so that speech is snrDb louder than the noise
# noise is the allowed part of a noise file (from loadNoise), rng is a numpy random generator so it's repeatable
# The noise isn't added at a fixed volume as it could drown out some of the quieter clips
def addNoise(audio, noise, snrDb, rng):
    # Picking a random starting point for the noise segment
    start = rng.integers(0, len(noise) - len(audio) + 1)
    segment = noise[start:start + len(audio)]

    # Mean power of the speech and the noise, worked out over the whole padded clip
    # This is done so we know how loud the noise should relative to the clip, ie, we're getting the 
    # noise of the clip, and then based on that make the noise some fraction quieter
    speechPower = np.mean(audio ** 2)
    noisePower = np.mean(segment ** 2)

    # Scaling the noise so that 10 * log10(speechPower / noisePower) comes out as snrDb
    scale = np.sqrt(speechPower / (noisePower * 10 ** (snrDb / 10)))

    # Returning the "damaged" audio by literally adding the noise to the audio file
    return (audio + scale * segment).astype("float32")
