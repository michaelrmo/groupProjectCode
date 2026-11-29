# Audio ML Group Project

## Basic Question:
Can a keyword spotter still catch "stop" when the speaker is quiet or there is background noise, just by choosing the right
features, instead of training it on damaged audio or using a big pretrained model?

### Hypothesis
built in roustness (PCEN) matches the learned approaches for volume changes and fades, because these are loudness
problems that PCEN removes by design. It falls behind on unseen noise, because noise adds new sound rather than changing
loudness. Augmentation does well on noise types it was trained on and worse on new ones, the pretrained model (YAMNet)
does best on new noise

## Dataset
Same dataset as before, Google Speech Commands 0.02
https://www.kaggle.com/datasets/neehakurelli/google-speech-commands or
https://huggingface.co/datasets/google/speech_commands
our sub set has 10 words, which are yes, no, up, down, left, right, on, off, stop, go
Splits
train/validation/test Only one speaker in each category