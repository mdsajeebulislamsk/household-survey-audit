import os

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
import panel as p
from pathlib import Path
import time

p.TABPFN_CHECKPOINT = str(Path("private/model.ckpt").resolve())
import hashlib

assert (
    hashlib.sha256(Path(p.TABPFN_CHECKPOINT).read_bytes()).hexdigest()
    == "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
)
Path("private/gpu").mkdir(exist_ok=True)
windows = p.evaluation_windows(p.TEST_IDS, 2014, 2018)
print("forward", len(windows))
for target in [p.PRIMARY_TARGETS[3], p.PRIMARY_TARGETS[0]]:
    p.selected = [target]
    for seed in p.SEEDS:
        dest = Path(f"private/gpu/{target}_{seed}.csv")

        start = time.time()
        model = p.TabularDynamics("tabpfn_v2", {}, seed).fit(
            p.FINAL_WINDOWS, p.FINAL_TRANSFORM
        )
        print("fit", target, seed, time.time() - start)
        df = p.forecast(
            model,
            windows,
            p.FINAL_TRANSFORM,
            "forward",
            seed,
            "tabpfn_v2",
            batch_size=256,
        )
        df = df[df.target == target]
        print(
            target,
            seed,
            len(df),
            df.paired.sum(),
            (df.prediction < 0).sum(),
            time.time() - start,
        )
        df.to_csv(dest, index=False)
