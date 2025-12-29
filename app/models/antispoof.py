import random
import torch
import torchaudio
import io
import time
import secrets
# -------------------------------
# RANDOM PROMPTS (TEXT DEPENDENT)
# -------------------------------
import random


easy_words = [
    "apple", "orange", "banana", "grape", "mango",
    "sky", "river", "mountain", "cloud", "sun",
    "music", "voice", "secure", "identity", "verify",
    "bridge", "light", "star", "tree", "dream"
]

def enrollment_prompts(n=5):
    """
    Generate N random words for enrollment.
    Returns a list of capitalized words.
    """
    return [secrets.choice(easy_words).capitalize() for _ in range(n)]

# Function to generate N random words
def random_prompts(n=5):
    return [random.choice(easy_words).capitalize() for _ in range(n)]

# Example usage
easy_words = [w for w in easy_words if 3 <= len(w) <= 8]
PROMPTS = [secrets.choice(easy_words).capitalize() for _ in range(5)]



print(PROMPTS)
ACTIVE_CHALLENGES = {}  # username -> {prompt, timestamp}
RECENT_EMBEDDINGS = {}  # username -> last embedding

MAX_AUDIO_SECONDS = 12
MIN_AUDIO_SECONDS = 2
EMBEDDING_REPLAY_THRESHOLD = 0.98  # cosine similarity

# -------------------------------
# CHALLENGE GENERATION
# -------------------------------
def generate_challenge(username: str):
    prompt = random.choice(PROMPTS)
    ACTIVE_CHALLENGES[username] = {
        "prompt": prompt,
        "time": time.time()
    }
    return prompt

def validate_challenge(username: str):
    return username in ACTIVE_CHALLENGES

def clear_challenge(username: str):
    ACTIVE_CHALLENGES.pop(username, None)

# -------------------------------
# AUDIO SANITY CHECKS
# -------------------------------
def validate_audio(audio_bytes: bytes):
    waveform, sr = torchaudio.load(io.BytesIO(audio_bytes))
    duration = waveform.shape[1] / sr

    if duration < MIN_AUDIO_SECONDS:
        raise ValueError("Audio too short")

    if duration > MAX_AUDIO_SECONDS:
        raise ValueError("Audio too long")

    if torch.mean(torch.abs(waveform)) < 0.001:
        raise ValueError("Audio appears silent")

    return waveform, sr

# -------------------------------
# REPLAY DETECTION
# -------------------------------
def detect_replay(username: str, embedding: torch.Tensor):
    last = RECENT_EMBEDDINGS.get(username)
    if last is None:
        RECENT_EMBEDDINGS[username] = embedding
        return username

    score = torch.nn.functional.cosine_similarity(
        last, embedding, dim=0
    ).item()

    RECENT_EMBEDDINGS[username] = embedding

    return score > EMBEDDING_REPLAY_THRESHOLD
