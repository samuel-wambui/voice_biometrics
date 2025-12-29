from app.database import SessionLocal
from app.models.model import User
from app.utils.crypto import encrypt_embedding, decrypt_embedding
from sqlalchemy import exists

import torch
import numpy as np


def save_embedding(username: str, embedding: torch.Tensor) -> None:
    """
    Encrypt and save embedding to DB
    """
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first()
        if user is None:
            raise ValueError("User not found")

        # torch -> bytes
        embedding_bytes = (
            embedding.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
            .tobytes()
        )

        # 🔐 encrypt
        encrypted_embedding = encrypt_embedding(embedding_bytes)

        user.embedding = encrypted_embedding
        user.enrolled = True

        db.commit()
    finally:
        db.close()


def load_embedding(username: str) -> torch.Tensor | None:
    """
    Load and decrypt embedding from DB
    """
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first()
        if user is None or user.embedding is None:
            return None

        # 🔓 decrypt
        decrypted_bytes = decrypt_embedding(user.embedding)

        # bytes -> numpy -> torch
        emb_array = np.frombuffer(decrypted_bytes, dtype=np.float32)
        return torch.from_numpy(emb_array)

    finally:
        db.close()



def user_exists(username: str) -> bool:
    db = SessionLocal()
    try:
        return db.query(
            exists().where(User.username == username)
        ).scalar()
    finally:
        db.close()
