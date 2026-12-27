"""Generate the #26 similarity gate corpus: bench/data/sim-corpus.txt, one doc per
line, "title|body" (the part before '|' is the title field, the rest the body).
Consumed by bench/java/SimGate.java (per-field similarities: body = LMDirichlet,
title = BM25) and the bench simgate binary — their top-10 dumps must be
byte-identical."""

import random

rng = random.Random(2626)
words = [f"w{i}" for i in range(24)]
common = ["quick", "fox", "dog", "slow", "night", "run"]
docs = []
for _ in range(300):
    n_t = rng.randint(1, 5)
    title = " ".join(rng.choice(words + common) for _ in range(n_t))
    n_b = rng.randint(6, 20)
    body = " ".join(rng.choice(words + common) for _ in range(n_b))
    docs.append(f"{title}|{body}")

with open("bench/data/sim-corpus.txt", "w") as f:
    f.write("\n".join(docs) + "\n")
print(f"{len(docs)} docs")
