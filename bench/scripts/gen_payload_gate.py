"""Generate the #25 payload gate corpus: bench/data/payload-corpus.txt, one document
per line, tokens "word|payload" (identity-encoded payload bytes, the delimiter format
bench/java/PayloadGate.java's DelimitedPayloadTokenFilter parses and the bench
payloadgate binary splits on '|')."""

import random

rng = random.Random(2525)
words = [f"w{i}" for i in range(20)]
docs = []
for _ in range(300):
    n = rng.randint(3, 12)
    toks = []
    for _ in range(n):
        w = rng.choice(words)
        shape = rng.randint(0, 3)
        if shape == 0:
            toks.append(w)                      # no payload
        elif shape == 1:
            toks.append(f"{w}|p")
        elif shape == 2:
            toks.append(f"{w}|pl{rng.randint(0, 9)}")
        else:
            toks.append(w)                      # bare word again
    docs.append(" ".join(toks))

with open("bench/data/payload-corpus.txt", "w") as f:
    f.write("\n".join(docs) + "\n")
print(f"{len(docs)} docs")
