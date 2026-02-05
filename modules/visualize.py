import matplotlib.pyplot as plt
import librosa.display

def plot_waveforms(y1, y2, sr1, sr2):
    plt.figure(figsize=(10, 4))
    plt.subplot(2, 1, 1)
    librosa.display.waveshow(y1, sr=sr1)
    plt.title("Audio 1")

    plt.subplot(2, 1, 2)
    librosa.display.waveshow(y2, sr=sr2)
    plt.title("Audio 2")

    plt.tight_layout()
    plt.show()

def plot_mfcc(mfcc1, mfcc2):
    plt.figure(figsize=(8, 4))
    plt.plot(mfcc1, label="Audio 1 MFCC")
    plt.plot(mfcc2, label="Audio 2 MFCC")
    plt.legend()
    plt.title("MFCC Comparison")
    plt.show()
