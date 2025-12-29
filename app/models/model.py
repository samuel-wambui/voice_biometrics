from sqlalchemy import Column, Integer, String, Boolean, LargeBinary
from app.database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String(128), unique=True, index=True, nullable=False)
    samples_collected = Column(Integer, default=0, nullable=False)
    samples_required = Column(Integer, default=3, nullable=False)
    enrolled = Column(Boolean, default=False, nullable=False)
    embedding = Column(LargeBinary, nullable=True)
