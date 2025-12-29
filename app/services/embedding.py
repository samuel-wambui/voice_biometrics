from speechbrain.inference import EncoderClassifier
import torchaudio, io

# Load ECAPA-TDNN model once at startup
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb"
)

def extract_embedding(audio_bytes: bytes):
    waveform, sr = torchaudio.load(io.BytesIO(audio_bytes))
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    emb = classifier.encode_batch(waveform)
    return emb.squeeze().detach()
