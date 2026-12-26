"""Generate the #34 span gate inputs: bench/data/span-corpus.txt (one doc per line,
whitespace-tokenized) and bench/data/span-queries.txt ("NEAR<slop>O|U|OR|FIRST<end>
<TAB>terms"). Deterministic; consumed by bench/java/SpanGate.java and the bench
spangate binary, whose result dumps must be byte-identical across engines."""

import random

rng = random.Random(3407)
words = [f"w{i}" for i in range(30)]
docs = []
for _ in range(400):
    n = rng.randint(6, 24)
    toks = [rng.choice(words) for _ in range(n)]
    # seed recurring patterns: adjacent pairs, gapped pairs, reversed pairs, repeats
    a, b, c = rng.sample(words, 3)
    shape = rng.randint(0, 5)
    if shape == 0 and n >= 2:
        toks[1], toks[2] = a, b          # adjacent a b
    elif shape == 1 and n >= 4:
        toks[1], toks[4] = a, b          # a .. b (gap 2)
    elif shape == 2 and n >= 3:
        toks[1], toks[2] = b, a          # reversed b a
    elif shape == 3 and n >= 3:
        toks[1], toks[2] = a, a          # repeated term
    elif shape == 4 and n >= 5:
        toks[1], toks[2], toks[4] = a, b, c   # a b .. c
    docs.append(" ".join(toks))

queries = []
words_core = words[:12]
for slop in (0, 1, 2, 4):
    for _ in range(4):
        a, b, c = rng.sample(words_core, 3)
        queries.append(f"NEAR{slop}O\t{a} {b}")
        queries.append(f"NEAR{slop}U\t{a} {b}")
    queries.append(f"NEAR{slop}O\t{words_core[0]} {words_core[1]} {words_core[2]}")
    queries.append(f"NEAR{slop}U\t{words_core[0]} {words_core[1]} {words_core[2]}")
for end in (2, 3, 5, 8):
    queries.append(f"FIRST{end}\t{rng.choice(words_core)}")
for _ in range(4):
    a, b = rng.sample(words_core, 2)
    queries.append(f"OR\t{a} {b}")

with open("bench/data/span-corpus.txt", "w") as f:
    f.write("\n".join(docs) + "\n")
with open("bench/data/span-queries.txt", "w") as f:
    f.write("\n".join(queries) + "\n")
print(f"{len(docs)} docs, {len(queries)} queries")
