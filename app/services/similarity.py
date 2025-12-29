import torch.nn.functional as F

def cosine_score(enrolled, live):
    return F.cosine_similarity(enrolled, live, dim=0).item()

