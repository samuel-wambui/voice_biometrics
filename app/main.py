from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, WebSocket, Depends, HTTPException
from sqlalchemy.orm import Session
import base64, audioop, io
import numpy as np
import torch.nn.functional as F
import soundfile as sf

from app.database import engine, Base, SessionLocal
from app.models.model import User
from app.services.embedding import extract_embedding
from app.services.similarity import cosine_score
from app.repositories.voice_repo import (load_embedding,user_exists)
from app.models.antispoof import (
    generate_challenge,
    validate_challenge,
    clear_challenge,
    detect_replay,
    enrollment_prompts
)

app = FastAPI()
Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/challenge")
def challenge(username: str):
    return {
        "username": username,
        "prompt": generate_challenge(username)
    }

@app.get("/regChallenge")
def enrollment_challenge():
    return {
        "prompt": enrollment_prompts()
    }

@app.gey("/check_user")
def user_exists():
    return{
        "user exists": user_exists
    }

@app.websocket("/twilio/stream/{username}/{mode}")
async def twilio_stream(
    ws: WebSocket,
    username: str,
    mode: str,
    db: Session = Depends(get_db)
):
    await ws.accept()

    audio_buffer = bytearray()

    while True:
        msg = await ws.receive_json()

        if msg["event"] == "media":
            payload = base64.b64decode(msg["media"]["payload"])
            pcm = audioop.ulaw2lin(payload, 2)  # μ-law → PCM16
            audio_buffer.extend(pcm)

        elif msg["event"] == "stop":
            break

    # PCM → WAV
    wav_io = io.BytesIO()
    sf.write(
        wav_io,
        np.frombuffer(audio_buffer, dtype=np.int16),
        samplerate=8000,
        format="WAV"
    )
    wav_bytes = wav_io.getvalue()

    # Extract embedding
    emb = extract_embedding(wav_bytes)
    emb = F.normalize(emb, dim=0)

    if mode == "enroll":
        await handle_enrollment(username, emb, db)

    elif mode == "verify":
        result = await handle_verification(username, emb)
        await ws.send_json(result)

    else:
        raise HTTPException(400, "Invalid mode")


async def handle_enrollment(username, emb, db):
    user = db.query(User).filter(User.username == username).first()

    if not user:
        user = User(
            username=username,
            samples_collected=0,
            samples_required=3,
            enrolled=False,
            embedding=None
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    if user.embedding:
        prev = np.frombuffer(user.embedding, dtype=np.float32)
        emb = (prev + emb.cpu().numpy()) / 2  # averaging

    user.samples_collected += 1

    if user.samples_collected >= user.samples_required:
        user.enrolled = True

    user.embedding = emb.astype(np.float32).tobytes()
    db.commit()


async def handle_verification(username, live_emb):
    enrolled_emb = load_embedding(username)

    if enrolled_emb is None:
        return {"verified": False, "reason": "Not enrolled"}

    if not validate_challenge(username):
        return {"verified": False, "reason": "No active challenge"}

    if detect_replay(username, live_emb):
        return {"verified": False, "reason": "Replay detected"}

    score = cosine_score(enrolled_emb, live_emb)
    clear_challenge(username)

    return {
        "verified": score >= 0.75,
        "confidence": round(score, 3)
    }

