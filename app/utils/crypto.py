# app/crypto.py
from cryptography.fernet import Fernet
import os

# ⚠️ Generate this ONCE and keep it safe
# print(Fernet.generate_key())


FERNET_KEY = os.getenv("FERNET_KEY")
print("This is the key.......", FERNET_KEY)

fernet = Fernet(FERNET_KEY)


def encrypt_embedding(embedding_bytes: bytes) -> bytes:
    """
    Encrypt raw embedding bytes
    """
    return fernet.encrypt(embedding_bytes)


def decrypt_embedding(encrypted_bytes: bytes) -> bytes:
    """
    Decrypt embedding bytes
    """
    return fernet.decrypt(encrypted_bytes)
# Future: encrypt embeddings before DB storage
