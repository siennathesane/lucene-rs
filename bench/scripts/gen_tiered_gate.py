"""Generate the #32 tiered merge gate scenarios: bench/data/tiered-scenarios.txt.
Each scenario sets the policy knobs (C line), lists segments (S lines: name,
rawBytes, delCount, maxDoc), and names the decision to run (RUN lines: NATURAL,
FORCED<n>). bench/java/TieredGate.java (real Lucene 10.6.1 TieredMergePolicy over
in-memory segments) and the bench tieredgate binary must produce identical
decision dumps."""

SCENARIOS = []


def scenario(name, policy, segs, runs):
    SCENARIOS.append((name, policy, segs, runs))


KB = 1024
MB = 1024 * 1024

default = (10, 5 * 1024 * MB, 16 * MB, 8.0, 20.0, 10.0, 1)
small_cap = (10, 100 * KB, 16 * KB, 8.0, 20.0, 10.0, 1)

scenario("uniform8", default, [(f"_{i}", 4 * KB, 0, 100) for i in range(8)], ["NATURAL"])
scenario("uniform9", default, [(f"_{i}", 4 * KB, 0, 100) for i in range(9)], ["NATURAL"])
scenario("uniform24", default, [(f"_{i}", 4 * KB, 0, 100) for i in range(24)],
         ["NATURAL"])
scenario("exponential", default,
         [(f"_{i}", (2 ** (7 - i)) * KB, 0, 10 ** max(0, 4 - i)) for i in range(8)],
         ["NATURAL"])
scenario("mixed_deletes", default,
         [("_0", 512 * KB, 50, 1000), ("_1", 256 * KB, 5, 500),
          ("_2", 128 * KB, 200, 400), ("_3", 64 * KB, 0, 300),
          ("_4", 32 * KB, 10, 200), ("_5", 16 * KB, 0, 100),
          ("_6", 8 * KB, 40, 100), ("_7", 4 * KB, 0, 50),
          ("_8", 2 * KB, 1, 20), ("_9", 1 * KB, 0, 10)],
         ["NATURAL", "FORCED1", "FORCED3"])
scenario("heavy_delete_singleton", default,
         [("_0", 64 * KB, 90, 100), ("_1", 32 * KB, 1, 100)], ["NATURAL"])
scenario("too_large_cap", small_cap,
         [("_big", 80 * KB, 0, 1000)] + [(f"_{i}", 2 * KB, 0, 100) for i in range(9)],
         ["NATURAL"])
scenario("concurrency3", (10, 5 * 1024 * MB, 16 * MB, 8.0, 20.0, 10.0, 3),
         [(f"_{i}", (12 - i) * KB, i % 3, 100) for i in range(12)], ["NATURAL"])
scenario("deletes_only_small", default,
         [("_0", 8 * KB, 15, 100), ("_1", 8 * KB, 15, 100),
          ("_2", 8 * KB, 15, 100), ("_3", 8 * KB, 0, 100)],
         ["NATURAL", "FORCED2"])
scenario("one_big_many_tiny", default,
         [("_big", 40 * MB, 0, 100000)] + [(f"_{i}", 2 * KB, 0, 100) for i in range(20)],
         ["NATURAL"])

with open("bench/data/tiered-scenarios.txt", "w") as f:
    for name, policy, segs, runs in SCENARIOS:
        f.write(f"N {name}\n")
        f.write("C " + " ".join(str(x) for x in policy) + "\n")
        for s in segs:
            f.write(f"S {s[0]} {s[1]} {s[2]} {s[3]}\n")
        for r in runs:
            f.write(f"R {r}\n")
print(f"{len(SCENARIOS)} scenarios")
