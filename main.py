from modules.preprocessing import load_audio
from modules.features import extract_mfcc
from modules.similarity import cosine_similarity_score
from modules.visualize import plot_waveforms, plot_mfcc

audio1_path = "audios/audio1.wav"
audio2_path = "audios/audio2.wav"

y1, sr1 = load_audio(audio1_path)
y2, sr2 = load_audio(audio2_path)

mfcc1 = extract_mfcc(y1, sr1)
mfcc2 = extract_mfcc(y2, sr2)

score = cosine_similarity_score(mfcc1, mfcc2)
print(f"Similarity Score: {score:.4f}")

plot_waveforms(y1, y2, sr1, sr2)
plot_mfcc(mfcc1, mfcc2)