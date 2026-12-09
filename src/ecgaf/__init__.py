"""ecgaf: atrial fibrillation classification from short single-lead ECGs.

Pipeline order (each step is one module):

    data.py        load a recording + its label
    preprocess.py  band-pass filter the raw signal
    rpeaks.py      find the heartbeats (R-peaks)
    features.py    turn one recording into a row of numbers
    model.py       classifier that maps rows of numbers to a rhythm label
    scoring.py     the official PhysioNet/CinC 2017 challenge score
    synth.py       fake ECGs with known answers, used by tests and problems
"""

FS = 300  # sampling rate of every recording in the 2017 challenge, in Hz
CLASSES = ["N", "A", "O", "~"]  # Normal, AF, Other rhythm, too noisy to tell
