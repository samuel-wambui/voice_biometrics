# In-memory runtime state (NOT persistent)

ACTIVE_CHALLENGES = {}     # user_id -> challenge_text
REPLAY_CACHE = {}          # user_id -> last_embedding
