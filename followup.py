# Paste this entire file into ONE code cell in your existing notebook.
# Independent: reads the saved run, not variables from previous cells.
# Exploratory follow-up after test inspection; original outputs are preserved.
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, importlib.metadata, importlib.util, json, random, subprocess, sys, time, warnings
from packaging.version import Version
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import (
    r2_score,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    brier_score_loss,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


def reviewer_followup(
    run_directory,
    require_cuda=True,
    max_epochs=100,
    patience=12,
    batch_size=256,
    bootstrap_draws=10000,
    make_figures=True,
    adasyn_comparison=True,
    adasyn_steps=400,
):
    VERSION = "reviewer_followup_1.0"
    run = Path(run_directory)
    source = run / "tables"
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Fix the notebook kernel before training.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("PyTorch:", torch.__version__, "| device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    cfg = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    features = json.loads((source / "final_transform.json").read_text())["features"]
    targets, seeds = cfg["primary_targets"], cfg["seeds"]
    pj = [features.index(t) for t in targets]
    panel = pd.read_csv(source / "household_states_real2018.csv", dtype={"hhid": str})
    split = pd.read_csv(
        source / "household_split.csv", dtype={"hhid": str, "origin_group": str}
    )
    if panel.duplicated(["hhid", "year"]).any() or split.hhid.duplicated().any():
        raise ValueError("Duplicate panel or split keys.")
    if split.groupby("origin_group").split.nunique().max() != 1:
        raise ValueError("An original-household group crosses data splits.")
    years = np.sort(panel.year.unique()).astype(int)
    if list(years) != [2007, 2009, 2011, 2014, 2018]:
        raise ValueError("This cell requires the documented five-wave panel.")
    ids = np.array(sorted(panel.hhid.unique()))
    index = {h: i for i, h in enumerate(ids)}
    if set(ids) != set(split.hhid):
        raise ValueError("Split manifest and panel identifiers differ.")
    split = split.set_index("hhid").reindex(ids).reset_index()
    n, j = len(ids), len(features)
    values = np.full((n, len(years), j), np.nan)
    present = np.zeros((n, len(years)), bool)
    for row in panel.itertuples(index=False):
        i, t = index[row.hhid], int(np.flatnonzero(years == row.year)[0])
        values[i, t] = [getattr(row, f) for f in features]
        present[i, t] = True
    if np.isinf(values).any():
        raise ValueError("Infinite panel values must be resolved upstream.")
    baseline = panel.loc[panel.year.eq(2007)].set_index("hhid").reindex(ids)
    status = pd.to_numeric(baseline.selection_status, errors="coerce").to_numpy(float)
    static = np.c_[np.nan_to_num(status), np.isfinite(status)].astype("float32")
    train_ids = np.flatnonzero(split.split.eq("train"))
    val_ids = np.flatnonzero(split.split.eq("validation"))
    test_ids = np.flatnonzero(split.split.eq("test"))
    final_ids = np.r_[train_ids, val_ids]
    if not len(train_ids) or not len(val_ids) or not len(test_ids):
        raise ValueError("Every split must contain households.")

    def load_windows(name, allowed, cutoff):
        frame = pd.read_csv(source / name, dtype={"hhid": str})
        if not set(frame.hhid).issubset(set(ids[allowed])):
            raise ValueError(f"Invalid household membership: {name}")
        if frame.duplicated(["hhid", "origin"]).any():
            raise ValueError(f"Duplicate fitting windows: {name}")
        if frame.last_training_year.ne(cutoff).any():
            raise ValueError(f"Unexpected fitting cutoff: {name}")
        origins = [int(np.flatnonzero(years == y)[0]) for y in frame.origin]
        if any(years[o + 1] > cutoff for o in origins):
            raise ValueError("A fitting target exceeds the allowed cutoff.")
        return np.c_[[index[h] for h in frame.hhid], origins].astype(int)

    sw = load_windows(
        "selection_training_windows.csv", train_ids, cfg["training_cutoff"]
    )
    fw = load_windows(
        "final_training_windows.csv", final_ids, cfg["final_train_cutoff"]
    )
    selection_end = int(np.flatnonzero(years == cfg["training_cutoff"])[0])
    final_end = int(np.flatnonzero(years == cfg["final_train_cutoff"])[0])
    validation_end = int(np.flatnonzero(years == cfg["validation_end"])[0])
    test_end = int(np.flatnonzero(years == cfg["test_year"])[0])

    # Hurdle eligibility uses only selection-training labels, never test values.
    candidate_names = {"savings_real2018", "debt_real2018", "owned_land_value_real2018"}
    eligible = []
    eligible_rows = []
    for k, feature in enumerate(features):
        a = values[train_ids, : selection_end + 1, k].ravel()
        a = a[np.isfinite(a)]
        ok = (
            feature in candidate_names
            and len(a) > 0
            and not (a < 0).any()
            and (a > 0).sum() >= 10
        )
        eligible.append(bool(ok))
        eligible_rows.append(
            dict(
                target=feature,
                hurdle_eligible=bool(ok),
                labels=len(a),
                zero_fraction=float(np.mean(a == 0)) if len(a) else np.nan,
            )
        )
        later = values[final_ids, : final_end + 1, k]
        if ok and np.any(later[np.isfinite(later)] < 0):
            raise ValueError(
                f"Negative training values invalidate the hurdle support: {feature}"
            )

    specs = {
        "mlp_one_step": dict(kind="mlp", mode="one", loss="huber"),
        "attention_one_step": dict(kind="attention", mode="one", loss="huber"),
        "mlp_rollout": dict(kind="mlp", mode="recursive", loss="huber"),
        "attention_rollout": dict(kind="attention", mode="recursive", loss="huber"),
        "mlp_direct": dict(kind="mlp", mode="direct", loss="huber"),
        "attention_direct": dict(kind="attention", mode="direct", loss="huber"),
        "attention_hurdle": dict(kind="attention", mode="recursive", loss="hurdle"),
        "attention_balanced": dict(kind="attention", mode="recursive", loss="balanced"),
        "attention_raw_mae": dict(kind="attention", mode="recursive", loss="raw_mae"),
    }
    primary_comparisons = [
        "mlp_rollout",
        "attention_one_step",
        "attention_direct",
        "attention_hurdle",
        "attention_balanced",
        "attention_raw_mae",
        "training_median",
        "zero",
    ]
    settings = dict(
        primary_multiplicity_family=primary_comparisons,
        version=VERSION,
        specs=specs,
        seeds=seeds,
        d=32,
        lr=0.001,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        bootstrap_draws=bootstrap_draws,
        targets=targets,
        eligible=eligible,
        optimizer="AdamW",
        weight_decay=0.0001,
        selection="validation 2007-to-2014 final-horizon macro scaled MAE",
        interpretation="exploratory follow-up after inspection of the original test results",
        numeric_log_guard=30.0,
        original_run=str(run),
        zero_weight_cap=10.0,
        device=str(device),
        torch_version=str(torch.__version__),
        adasyn_comparison=adasyn_comparison,
        adasyn_steps=adasyn_steps,
        adasyn_library_version="0.14.2",
        adasyn_scope="binary occurrence diagnostic only; no synthetic trajectories or continuous targets",
    )
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    files = ["protocol.json"]
    for filename in [
        "household_states_real2018.csv",
        "household_split.csv",
        "selection_training_windows.csv",
        "final_training_windows.csv",
        "selection_transform.json",
        "final_transform.json",
        "seed_ensemble_predictions.csv.gz",
    ]:
        files.append("tables/" + filename)
    for filename in files:
        with (run / filename).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    out = run / ("reviewer_followup_" + digest.hexdigest()[:12])
    for directory in ["tables", "figures", "checkpoints", "logs"]:
        (out / directory).mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    pd.DataFrame(eligible_rows).to_csv(
        out / "tables/hurdle_eligibility.csv", index=False
    )
    (out / "environment.json").write_text(
        json.dumps(
            dict(
                python=sys.version,
                torch=str(torch.__version__),
                numpy=np.__version__,
                pandas=pd.__version__,
                device=str(device),
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            ),
            indent=2,
        )
    )
    print("New output directory:", out)
    print(
        "Nine variants; selection plus",
        len(seeds),
        "final seeds. Original training is not repeated.",
    )

    def event(stage, **kwargs):
        with (out / "logs/progress.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(dict(time=time.time(), stage=stage, **kwargs)) + "\n"
            )

    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    raw = tensor(np.nan_to_num(values))
    masks = tensor(np.isfinite(values))
    stat = tensor(static)
    et = tensor(eligible).bool()
    ytime = tensor(years - years[0])

    def transform_data(name, window, end):
        tr = json.loads((source / name).read_text())
        center, scale = tensor(tr["center"]), tensor(tr["scale"])
        metric = tensor(tr["metric_scale"])
        z = (torch.sign(raw) * torch.log1p(raw.abs()) - center) / scale
        z = torch.where(masks.bool(), z, torch.zeros_like(z))
        counts = np.zeros((j, 2))
        for i, o in window:
            a = values[i, o + 1 : end + 1]
            counts[:, 0] += np.sum(np.isfinite(a) & (a == 0), axis=0)
            counts[:, 1] += np.sum(np.isfinite(a) & (a != 0), axis=0)
        total = counts.sum(axis=1)
        weights = np.minimum(10.0, total[:, None] / (2 * np.maximum(counts, 1)))
        weights[~np.array(eligible)] = 1.0
        return dict(
            z=z,
            center=center,
            scale=scale,
            metric=metric,
            weights=tensor(weights),
            scale_cpu=np.array(tr["metric_scale"]),
        )

    seltr = transform_data("selection_transform.json", sw, selection_end)
    fintr = transform_data("final_transform.json", fw, final_end)

    def inverse(z, tr):
        log_value = z * tr["scale"] + tr["center"]
        bounded = torch.clamp(log_value, -30.0, 30.0)
        return torch.sign(bounded) * torch.expm1(bounded.abs())

    def initial(ii, origin, tr):
        b = len(ii)
        return (
            tr["z"][ii, : origin + 1],
            masks[ii, : origin + 1],
            torch.zeros((b, origin + 1), device=device),
            ytime[: origin + 1].expand(b, -1),
        )

    class Dynamics(nn.Module):
        def __init__(self, kind="attention", width=64, hurdle=False):
            super().__init__()
            self.kind, self.hurdle, d = kind, hurdle, 32
            if kind == "attention":
                self.value = nn.Linear(1, d)
                self.feature = nn.Embedding(j, d)
                self.order = nn.Embedding(4, d)
                self.mask_embed = nn.Linear(1, d, bias=False)
                self.generated_embed = nn.Linear(1, d, bias=False)
                self.time_embed = nn.Sequential(nn.Linear(2, d), nn.Tanh())
                layer = nn.TransformerEncoderLayer(
                    d, 4, d * 2, dropout=0.1, batch_first=True, norm_first=True
                )
                self.encoder = nn.TransformerEncoder(
                    layer, 2, enable_nested_tensor=False
                )
                self.query = nn.Linear(j + 3, d)
                self.pool = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
                self.output = nn.Sequential(
                    nn.Linear(d + j, d), nn.GELU(), nn.Linear(d, j)
                )
                last = self.output[-1]
                repdim = d
            else:
                dim = 8 * j + 15
                self.net = nn.Sequential(
                    nn.Linear(dim, width),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(width, width),
                    nn.GELU(),
                )
                self.output = nn.Linear(width, j)
                last, repdim = self.output, width
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            if hurdle:
                self.gate = nn.Linear(repdim, j)

        def forward(self, x, m, g, t, delta, ss, tr, return_rep=False):
            b, k, _ = x.shape
            if self.kind == "attention":
                tok = (
                    self.value(x.unsqueeze(-1))
                    + self.feature(torch.arange(j, device=device))[None, None]
                )
                tok = tok + self.order(torch.arange(k, device=device))[None, :, None]
                tok = (
                    tok
                    + self.mask_embed(m.unsqueeze(-1))
                    + self.generated_embed(g[:, :, None, None])
                )
                rel = (t - t[:, -1:]) / 10.0
                gap = (
                    torch.cat([torch.zeros_like(t[:, :1]), t[:, 1:] - t[:, :-1]], 1)
                    / 10.0
                )
                tok = tok + self.time_embed(torch.stack([rel, gap], -1))[:, :, None]
                encoded = self.encoder(tok.reshape(b, k * j, 32))
                query = self.query(torch.cat([x[:, -1], delta[:, None] / 10.0, ss], 1))[
                    :, None
                ]
                rep, _ = self.pool(query, encoded, encoded, need_weights=False)
                rep = rep[:, 0]
                point = x[:, -1] + self.output(torch.cat([rep, x[:, -1]], 1))
            else:
                pad = 4 - k
                design = torch.cat(
                    [
                        F.pad(x, (0, 0, pad, 0)).flatten(1),
                        F.pad(m, (0, 0, pad, 0)).flatten(1),
                        F.pad(g, (pad, 0)),
                        F.pad((t - t[:, -1:]) / 10.0, (pad, 0)),
                        F.pad(torch.ones((b, k), device=device), (pad, 0)),
                        delta[:, None] / 10.0,
                        ss,
                    ],
                    1,
                )
                rep = self.net(design)
                point = x[:, -1] + self.output(rep)
            aux = None
            if self.hurdle:
                logits = self.gate(rep)
                # Positive amount head and occurrence probability are learned separately.
                positive_log = F.softplus(point * tr["scale"] + tr["center"]).clamp(
                    max=30.0
                )
                amount = torch.expm1(positive_log)
                expected = logits.sigmoid() * amount
                hurdle_z = (torch.log1p(expected) - tr["center"]) / tr["scale"]
                point = torch.where(et, hurdle_z, point)
                aux = (logits, positive_log)
            return (point, aux, rep) if return_rep else (point, aux)

    def parameter_count(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    reference_parameters = parameter_count(Dynamics())
    mlp_width = min(
        range(16, 257, 4),
        key=lambda w: abs(parameter_count(Dynamics("mlp", w)) - reference_parameters),
    )

    def build(name, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        sp = specs[name]
        return Dynamics(sp["kind"], mlp_width, sp["loss"] == "hurdle").to(device)

    def step_loss(pred, aux, ii, target_time, tr, kind):
        actual_z, actual, mask = (
            tr["z"][ii, target_time],
            raw[ii, target_time],
            masks[ii, target_time],
        )
        loss = F.smooth_l1_loss(pred, actual_z, reduction="none")
        if kind == "raw_mae":
            loss = (inverse(pred, tr) - actual).abs() / tr["metric"]
        elif kind == "balanced":
            ww = torch.where(actual == 0, tr["weights"][:, 0], tr["weights"][:, 1])
            loss = loss * ww
        elif kind == "hurdle":
            logits, positive_log = aux
            positive = actual > 0
            occurrence = F.binary_cross_entropy_with_logits(
                logits, positive.float(), reduction="none"
            )
            amount_error = F.smooth_l1_loss(
                positive_log / tr["scale"],
                torch.log1p(actual.clamp(min=0)) / tr["scale"],
                reduction="none",
            )
            loss = torch.where(et, occurrence + positive.float() * amount_error, loss)
        numerator = (loss * mask).sum(0)
        denominator = mask.sum(0)
        return numerator, denominator

    def path(model, ii, origin, end, tr, mode, loss_kind=None):
        x, m, g, t = initial(ii, origin, tr)
        output, nums, dens = [], [], []
        for target_time in range(origin + 1, end + 1):
            anchor = origin if mode == "direct" else target_time - 1
            delta = (ytime[target_time] - ytime[anchor]).expand(len(ii))
            pred, aux = model(x, m, g, t, delta, stat[ii], tr)
            output.append(pred)
            if loss_kind is not None:
                a, b = step_loss(pred, aux, ii, target_time, tr, loss_kind)
                nums.append(a)
                dens.append(b)
            if mode != "direct":
                x = torch.cat([x, pred[:, None]], 1)
                m = torch.cat([m, torch.zeros_like(pred[:, None])], 1)
                g = torch.cat([g, torch.ones((len(ii), 1), device=device)], 1)
                t = torch.cat([t, ytime[target_time].expand(len(ii), 1)], 1)
        if loss_kind is None:
            return output
        num, den = torch.stack(nums).sum(0), torch.stack(dens).sum(0)
        active = den > 0
        return (num[active] / den[active]).mean() if active.any() else num.sum() * 0

    validation_households = val_ids[
        present[val_ids, 0] & np.isfinite(values[val_ids, :1]).any((1, 2))
    ]
    if not len(validation_households):
        raise ValueError("No eligible validation households.")

    @torch.no_grad()
    def validation_score(model, name):
        model.eval()
        num, den = np.zeros(len(pj)), np.zeros(len(pj))
        mode = "direct" if specs[name]["mode"] == "direct" else "recursive"
        for start in range(0, len(validation_households), batch_size):
            ix = validation_households[start : start + batch_size]
            ii = tensor(ix, torch.long)
            pred = path(model, ii, 0, validation_end, seltr, mode)[-1]
            p = inverse(pred, seltr).cpu().numpy()[:, pj]
            a = values[ix, validation_end][:, pj]
            # Same paired baseline support for every new variant.
            usable = np.isfinite(a) & np.isfinite(values[ix, 0][:, pj])
            num += np.where(usable, np.abs(a - p), 0).sum(0)
            den += usable.sum(0)
        if (den == 0).any():
            raise ValueError("Validation lacks one or more primary outcomes.")
        return float(np.mean(num / den / seltr["scale_cpu"][pj]))

    def fit(name, seed, windows, end, tr, epochs, selecting=False):
        model = build(name, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        rng = np.random.default_rng(seed)
        history, best, best_epoch, wait = [], np.inf, 1, 0
        best_state = None
        bar = tqdm(
            range(1, epochs + 1),
            desc=f'{"select" if selecting else "final"}: {name}, seed {seed}',
            unit="epoch",
        )
        for epoch in bar:
            model.train()
            blocks = []
            for origin in sorted(np.unique(windows[:, 1])):
                part = windows[windows[:, 1] == origin]
                order = rng.permutation(len(part))
                blocks.extend(
                    (int(origin), part[order[s : s + batch_size], 0])
                    for s in range(0, len(part), batch_size)
                )
            rng.shuffle(blocks)
            total, updates = 0.0, 0
            for origin, household_batch in blocks:
                ii = tensor(household_batch, torch.long)
                optimizer.zero_grad(set_to_none=True)
                end_time = origin + 1 if specs[name]["mode"] == "one" else end
                mode = "direct" if specs[name]["mode"] == "direct" else "recursive"
                loss = path(model, ii, origin, end_time, tr, mode, specs[name]["loss"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training objective: {name}, epoch {epoch}"
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach())
                updates += 1
            score = validation_score(model, name) if selecting else np.nan
            record = dict(
                model=name,
                seed=seed,
                epoch=epoch,
                loss=total / max(updates, 1),
                validation_score=score,
            )
            history.append(record)
            event("selection_epoch" if selecting else "final_epoch", **record)
            bar.set_postfix(
                loss=f'{record["loss"]:.4f}',
                val=f"{score:.5f}" if selecting else "frozen epochs",
            )
            if selecting:
                if score < best - 1e-7:
                    best, best_epoch, wait = score, epoch, 0
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
                else:
                    wait += 1
                if wait >= patience:
                    break
        if selecting:
            if best_state is None:
                raise RuntimeError("No valid selected state.")
            model.load_state_dict(best_state)
        return (
            model.eval(),
            best_epoch if selecting else epochs,
            best,
            pd.DataFrame(history),
        )

    # Selection never uses 2018 amounts or the test households.
    selections = {}
    for name in tqdm(specs, desc="Select follow-up variants", unit="variant"):
        cache = out / "checkpoints" / f"selection_{name}.json"
        if cache.exists():
            selections[name] = json.loads(cache.read_text())
            print("Reusing completed selection:", name)
            continue
        model, ep, score, hist = fit(
            name, int(seeds[0]), sw, selection_end, seltr, max_epochs, True
        )
        selections[name] = dict(
            epochs=int(ep),
            validation_score=float(score),
            parameters=parameter_count(model),
        )
        hist.to_csv(out / "tables" / f"selection_history_{name}.csv", index=False)
        cache.write_text(json.dumps(selections[name], indent=2))
        del model
    (out / "selection_frozen.json").write_text(json.dumps(selections, indent=2))

    # Training label-occurrence accounting, not independent sample counts.
    budget = []
    for stage, ww, end in [("selection", sw, selection_end), ("final", fw, final_end)]:
        for name, sp in specs.items():
            count = np.zeros(j, int)
            for i, o in ww:
                count += np.isfinite(
                    values[i, o + 1 : (o + 2 if sp["mode"] == "one" else end + 1)]
                ).sum(0)
            for k, f in enumerate(features):
                budget.append(
                    dict(
                        stage=stage,
                        model=name,
                        target=f,
                        label_occurrences=int(count[k]),
                        windows=len(ww),
                    )
                )
    pd.DataFrame(budget).to_csv(
        out / "tables/matched_supervision_budget.csv", index=False
    )
    gap_counts = Counter()
    for stage, ww, end in [("selection", sw, selection_end), ("final", fw, final_end)]:
        for name, sp in specs.items():
            for i, o in ww:
                stop = o + 2 if sp["mode"] == "one" else end + 1
                for tt in range(o + 1, stop):
                    anchor = o if sp["mode"] == "direct" else tt - 1
                    gap_counts[
                        (stage, name, int(years[tt] - years[anchor]), tt - o)
                    ] += 1
    pd.DataFrame(
        [
            dict(stage=a, model=b, query_gap_years=c, rollout_horizon=d, windows=count)
            for (a, b, c, d), count in gap_counts.items()
        ]
    ).to_csv(out / "tables/training_gap_exposure.csv", index=False)
    costs = []
    for name in tqdm(specs, desc="Final training variants", unit="variant"):
        for seed in seeds:
            ck = out / "checkpoints" / f"{name}_seed{seed}.pt"
            started = time.perf_counter()
            if ck.exists():
                print(f"Reusing completed training: {name}, seed {seed}")
                continue
            model, _, _, hist = fit(
                name, int(seed), fw, final_end, fintr, selections[name]["epochs"]
            )
            temp = ck.with_suffix(".tmp")
            torch.save(
                dict(
                    state_dict={
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    model=name,
                    seed=int(seed),
                    selection=selections[name],
                    version=VERSION,
                ),
                temp,
            )
            temp.replace(ck)
            hist.to_csv(
                out / "tables" / f"final_history_{name}_seed{seed}.csv", index=False
            )
            cost = dict(
                model=name,
                seed=int(seed),
                parameters=parameter_count(model),
                fit_seconds=time.perf_counter() - started,
            )
            (out / "tables" / f"cost_{name}_seed{seed}.json").write_text(
                json.dumps(cost)
            )
            costs.append(cost)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    cost_files = sorted((out / "tables").glob("cost_*.json"))
    pd.DataFrame([json.loads(p.read_text()) for p in cost_files]).to_csv(
        out / "tables/compute_cost.csv", index=False
    )
    (out / "training_complete.json").write_text(
        json.dumps(
            dict(
                models=list(specs),
                seeds=seeds,
                training_cutoff=int(cfg["final_train_cutoff"]),
                selected_epochs=selections,
                interpretation=settings["interpretation"],
            ),
            indent=2,
        )
    )
    print("All follow-up training finished. Scoring frozen checkpoints next.")

    # ADASYN is restricted to an auxiliary binary occurrence diagnostic.
    # The household panel and the world-model regression labels are never resampled.
    adasyn_status = []
    adasyn_metrics = []
    adasyn_cache = out / "tables/adasyn_occurrence_metrics.csv"
    if adasyn_comparison and adasyn_cache.exists() and adasyn_cache.stat().st_size > 1:
        adasyn_metrics = pd.read_csv(adasyn_cache).to_dict("records")
        adasyn_status = pd.read_csv(
            out / "tables/adasyn_occurrence_status.csv"
        ).to_dict("records")
        print("Reusing completed ADASYN occurrence diagnostic.")
    elif adasyn_comparison:
        try:
            required_packages = {
                "imbalanced-learn": "0.14.2",
                "sklearn-compat": "0.1.6",
            }
            needs_install = False
            for package, minimum in required_packages.items():
                try:
                    needs_install |= Version(
                        importlib.metadata.version(package)
                    ) < Version(minimum)
                except importlib.metadata.PackageNotFoundError:
                    needs_install = True
            if needs_install:
                raise ImportError(
                    "Install the ADASYN dependencies from requirements.txt."
                )
            from imblearn.over_sampling import ADASYN
        except (ImportError, subprocess.CalledProcessError) as exc:
            warnings.warn("ADASYN diagnostic unavailable: " + str(exc))
            adasyn_status.append(dict(status="dependency_unavailable", detail=str(exc)))
            ADASYN = None
        if ADASYN is not None:

            @torch.no_grad()
            def representations(model, windows):
                xx, yy, hh = [], [], []
                for origin in sorted(np.unique(windows[:, 1])):
                    ww = windows[windows[:, 1] == origin]
                    for start in range(0, len(ww), batch_size):
                        ix = ww[start : start + batch_size, 0]
                        ii = tensor(ix, torch.long)
                        args = initial(ii, int(origin), fintr)
                        delta = (ytime[origin + 1] - ytime[origin]).expand(len(ii))
                        _, _, rep = model(
                            *args, delta, stat[ii], fintr, return_rep=True
                        )
                        xx.append(rep.cpu().numpy())
                        yy.append(values[ix, origin + 1])
                        hh.extend(ids[ix])
                return np.concatenate(xx), np.concatenate(yy), hh

            test_occ_ids = test_ids[
                present[test_ids, final_end]
                & np.isfinite(values[test_ids, : final_end + 1]).any((1, 2))
            ]
            test_occ_windows = np.c_[
                test_occ_ids, np.full(len(test_occ_ids), final_end)
            ].astype(int)
            occurrence_predictions = []
            for seed in tqdm(seeds, desc="ADASYN occurrence diagnostic", unit="seed"):
                model = build("attention_hurdle", int(seed))
                checkpoint = torch.load(
                    out / "checkpoints" / f"attention_hurdle_seed{seed}.pt",
                    map_location=device,
                    weights_only=True,
                )
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                xfit, yfit, _ = representations(model, fw)
                xtest, ytest, htest = representations(model, test_occ_windows)
                for k in np.flatnonzero(eligible):
                    good = np.isfinite(yfit[:, k])
                    x, y = xfit[good], (yfit[good, k] > 0).astype(int)
                    counts = np.bincount(y, minlength=2)
                    if counts.min() < 2:
                        adasyn_status.append(
                            dict(
                                seed=int(seed),
                                target=features[k],
                                status="insufficient_classes",
                            )
                        )
                        continue
                    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
                    x, test_x = (x - mu) / sd, (xtest - mu) / sd
                    for sampler in ["none", "adasyn"]:
                        xr, yr = x, y
                        if sampler == "adasyn":
                            try:
                                xr, yr = ADASYN(
                                    random_state=int(seed),
                                    n_neighbors=min(5, int(counts.min()) - 1),
                                ).fit_resample(x, y)
                            except (ValueError, RuntimeError) as exc:
                                adasyn_status.append(
                                    dict(
                                        seed=int(seed),
                                        target=features[k],
                                        sampler=sampler,
                                        status="not_feasible",
                                        detail=str(exc),
                                    )
                                )
                                continue
                        torch.manual_seed(int(seed))
                        head = nn.Linear(x.shape[1], 1).to(device)
                        optimizer = torch.optim.AdamW(
                            head.parameters(), lr=0.01, weight_decay=0.0001
                        )
                        tx, ty = tensor(xr), tensor(yr)
                        for _ in range(adasyn_steps):
                            optimizer.zero_grad(set_to_none=True)
                            loss = F.binary_cross_entropy_with_logits(
                                head(tx).squeeze(-1), ty
                            )
                            loss.backward()
                            optimizer.step()
                        with torch.no_grad():
                            probabilities = (
                                head(tensor(test_x)).squeeze(-1).sigmoid().cpu().numpy()
                            )
                        good_test = np.isfinite(ytest[:, k])
                        event_y = (ytest[good_test, k] > 0).astype(int)
                        pp = probabilities[good_test]
                        adasyn_metrics.append(
                            dict(
                                seed=int(seed),
                                target=features[k],
                                sampler=sampler,
                                households=len(pp),
                                positive_prevalence=float(event_y.mean()),
                                average_precision=(
                                    float(average_precision_score(event_y, pp))
                                    if event_y.any()
                                    else np.nan
                                ),
                                ROC_AUC=(
                                    float(roc_auc_score(event_y, pp))
                                    if len(np.unique(event_y)) > 1
                                    else np.nan
                                ),
                                balanced_accuracy=float(
                                    balanced_accuracy_score(event_y, pp >= 0.5)
                                ),
                                Brier_score=float(brier_score_loss(event_y, pp)),
                                interpretation="auxiliary binary occurrence only; probabilities not calibrated after oversampling",
                            )
                        )
                        adasyn_status.append(
                            dict(
                                seed=int(seed),
                                target=features[k],
                                sampler=sampler,
                                status="completed",
                                original_negative=int(counts[0]),
                                original_positive=int(counts[1]),
                                resampled_negative=int(np.sum(yr == 0)),
                                resampled_positive=int(np.sum(yr == 1)),
                                final_training_loss=float(loss.detach()),
                            )
                        )
                        occurrence_predictions.append(
                            pd.DataFrame(
                                dict(
                                    hhid=np.array(htest)[good_test],
                                    target=features[k],
                                    seed=int(seed),
                                    sampler=sampler,
                                    actual=event_y,
                                    probability=pp,
                                )
                            )
                        )
                        torch.save(
                            dict(
                                state_dict={
                                    a: b.detach().cpu()
                                    for a, b in head.state_dict().items()
                                },
                                mean=mu.tolist(),
                                scale=sd.tolist(),
                                target=features[k],
                                sampler=sampler,
                            ),
                            out
                            / "checkpoints"
                            / f"occurrence_{features[k]}_{sampler}_seed{seed}.pt",
                        )
                del model
            if occurrence_predictions:
                pd.concat(occurrence_predictions, ignore_index=True).to_csv(
                    out / "tables/adasyn_occurrence_predictions.csv.gz", index=False
                )
    else:
        adasyn_status.append(dict(status="disabled_by_configuration"))
    pd.DataFrame(adasyn_metrics).to_csv(
        out / "tables/adasyn_occurrence_metrics.csv", index=False
    )
    pd.DataFrame(adasyn_status).to_csv(
        out / "tables/adasyn_occurrence_status.csv", index=False
    )

    # Read the original scoring support only after selection and training finish.
    base = pd.read_csv(
        source / "seed_ensemble_predictions.csv.gz",
        dtype={"hhid": str, "origin_group": str},
    )
    keys = [
        "protocol",
        "hhid",
        "origin_group",
        "origin",
        "year",
        "horizon",
        "elapsed_years",
        "target",
    ]
    support = base.loc[
        base.model.eq("attention_full")
        & base.common_support
        & base.complete_seeds
        & base.paired
        & base.actual.notna()
    ].copy()
    if support.duplicated(keys).any():
        raise ValueError("Duplicate original scoring support.")
    scope = [
        "retrospective_rollout_2007",
        "future_one_step_2014",
        "calorie_one_step_2011",
    ]
    support = support.loc[support.protocol.isin(scope)]
    prototypes = support[keys + ["actual", "persistence"]].copy()
    if prototypes.empty:
        raise ValueError("No original common paired scoring support.")
    gap_audit = prototypes[
        ["protocol", "origin", "year", "horizon", "elapsed_years"]
    ].drop_duplicates()
    gap_audit["recursive_query_gap_years"] = gap_audit.year.map(
        dict(zip(years[1:], np.diff(years)))
    )
    gap_audit.to_csv(out / "tables/evaluation_gap_exposure.csv", index=False)

    @torch.no_grad()
    def predict_model(model, name):
        model.eval()
        pieces, guard_count = [], 0
        mode = "direct" if specs[name]["mode"] == "direct" else "recursive"
        for (protocol, origin_year), table in prototypes.groupby(
            ["protocol", "origin"]
        ):
            o = int(np.flatnonzero(years == origin_year)[0])
            end = int(np.flatnonzero(years == table.year.max())[0])
            household_ids = sorted(table.hhid.unique())
            for start in range(0, len(household_ids), batch_size):
                hh = household_ids[start : start + batch_size]
                ii = tensor([index[h] for h in hh], torch.long)
                forecasts = path(model, ii, o, end, fintr, mode)
                for offset, pred in enumerate(forecasts, start=o + 1):
                    guard_count += int(
                        ((pred * fintr["scale"] + fintr["center"]).abs() > 30).sum()
                    )
                    raw_prediction = inverse(pred, fintr).cpu().numpy()
                    table_pred = pd.DataFrame(raw_prediction, columns=features)
                    table_pred["hhid"], table_pred["year"] = hh, int(years[offset])
                    table_pred = table_pred.melt(
                        id_vars=["hhid", "year"],
                        var_name="target",
                        value_name="prediction",
                    )
                    table_pred["protocol"], table_pred["origin"] = protocol, int(
                        origin_year
                    )
                    pieces.append(table_pred)
        prediction = pd.concat(pieces, ignore_index=True)
        result = prototypes.merge(
            prediction,
            on=["protocol", "hhid", "origin", "year", "target"],
            how="left",
            validate="one_to_one",
        )
        if not np.isfinite(result.prediction).all():
            raise FloatingPointError(f"Missing or non-finite forecasts: {name}")
        return result, guard_count

    new_predictions, numeric_audit = [], []
    for name in tqdm(specs, desc="Forecast frozen follow-up models", unit="variant"):
        for seed in seeds:
            prediction_file = out / "tables" / f"predictions_{name}_seed{seed}.csv.gz"
            audit_file = out / "tables" / f"numeric_{name}_seed{seed}.json"
            if prediction_file.exists() and audit_file.exists():
                result = pd.read_csv(
                    prediction_file, dtype={"hhid": str, "origin_group": str}
                )
                numeric_audit.append(json.loads(audit_file.read_text()))
            else:
                model = build(name, int(seed))
                # These checkpoints were created locally by this cell.
                checkpoint = torch.load(
                    out / "checkpoints" / f"{name}_seed{seed}.pt",
                    map_location=device,
                    weights_only=True,
                )
                model.load_state_dict(checkpoint["state_dict"])
                result, guards = predict_model(model, name)
                result["model"], result["seed"] = name, int(seed)
                temp = prediction_file.with_suffix(".tmp")
                result.to_csv(temp, index=False, compression="gzip")
                temp.replace(prediction_file)
                audit = dict(
                    model=name, seed=int(seed), numeric_guard_predictions=int(guards)
                )
                audit_file.write_text(json.dumps(audit))
                numeric_audit.append(audit)
                del model
            new_predictions.append(result)
    pd.DataFrame(numeric_audit).to_csv(
        out / "tables/numeric_guard_audit.csv", index=False
    )
    per_seed = pd.concat(new_predictions, ignore_index=True)
    ensemble = per_seed.groupby(keys + ["model"], as_index=False, dropna=False).agg(
        actual=("actual", "first"),
        persistence=("persistence", "first"),
        prediction=("prediction", "mean"),
        seeds_present=("seed", "nunique"),
    )
    if not ensemble.seeds_present.eq(len(seeds)).all():
        raise ValueError("Incomplete follow-up seed ensemble.")

    # Retain legacy model identities and use exactly the same scoring rows.
    legacy = base.loc[
        base.common_support & base.complete_seeds & base.paired & base.actual.notna()
    ].copy()
    legacy = legacy.merge(
        prototypes[keys], on=keys, how="inner", validate="many_to_one"
    )
    legacy["model"] = "legacy_" + legacy.model
    fit_labels = np.stack([values[i, o + 1] for i, o in fw])
    constants = {
        "zero": np.zeros(j),
        "training_median": np.nanmedian(fit_labels, axis=0),
        "training_mean": np.nanmean(fit_labels, axis=0),
    }
    constant_rows = []
    for name, a in constants.items():
        frame = prototypes.copy()
        frame["prediction"] = frame.target.map(dict(zip(features, a)))
        frame["model"] = name
        constant_rows.append(frame)
    all_eval = pd.concat([ensemble, legacy, *constant_rows], ignore_index=True)
    if all_eval.duplicated(keys + ["model"]).any():
        raise ValueError("Duplicate scoring rows across models.")
    expected_count = len(prototypes)
    if not all_eval.groupby("model").size().eq(expected_count).all():
        raise ValueError(
            "Unequal model scoring support; no silent support intersection is allowed."
        )
    all_eval["scale"] = all_eval.target.map(dict(zip(features, fintr["scale_cpu"])))
    all_eval["abs_error"] = (all_eval.actual - all_eval.prediction).abs()
    all_eval["scaled_abs_error"] = all_eval.abs_error / all_eval.scale
    all_eval.to_csv(out / "tables/common_support_predictions.csv.gz", index=False)

    def metrics(frame, columns):
        rows = []
        for key, group in frame.groupby(columns, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            a, p = group.actual.to_numpy(), group.prediction.to_numpy()
            rows.append(
                dict(
                    zip(columns, key),
                    households=group.hhid.nunique(),
                    rows=len(group),
                    MAE=float(np.mean(np.abs(a - p))),
                    RMSE=float(np.sqrt(np.mean((a - p) ** 2))),
                    R2=(
                        float(r2_score(a, p))
                        if len(a) > 1 and np.std(a) > 0
                        else np.nan
                    ),
                    scaled_MAE=float(group.scaled_abs_error.mean()),
                )
            )
        return pd.DataFrame(rows)

    scores = metrics(all_eval, ["protocol", "year", "horizon", "target", "model"])
    scores.to_csv(out / "tables/outcome_metrics.csv", index=False)
    final = all_eval.loc[
        all_eval.year.eq(cfg["test_year"]) & all_eval.target.isin(targets)
    ].copy()
    macro = (
        scores.loc[scores.year.eq(cfg["test_year"]) & scores.target.isin(targets)]
        .groupby(["protocol", "model"], as_index=False)
        .agg(macro_scaled_MAE=("scaled_MAE", "mean"), outcomes=("target", "nunique"))
    )
    macro = macro.loc[macro.outcomes.eq(len(targets))]
    macro.to_csv(out / "tables/primary_and_forward_macro.csv", index=False)
    per_seed["scale"] = per_seed.target.map(dict(zip(features, fintr["scale_cpu"])))
    per_seed["scaled_abs_error"] = (
        per_seed.actual - per_seed.prediction
    ).abs() / per_seed.scale
    seed_scores = metrics(
        per_seed, ["protocol", "year", "horizon", "target", "model", "seed"]
    )
    seed_scores.to_csv(out / "tables/metrics_by_seed.csv", index=False)
    seed_macro = (
        seed_scores.loc[
            seed_scores.year.eq(cfg["test_year"]) & seed_scores.target.isin(targets)
        ]
        .groupby(["protocol", "model", "seed"], as_index=False)
        .scaled_MAE.mean()
        .rename(columns={"scaled_MAE": "macro_scaled_MAE"})
    )
    seed_macro.to_csv(out / "tables/macro_by_seed.csv", index=False)
    factorial = []
    for protocol, part in macro.groupby("protocol"):
        mm = part.set_index("model").macro_scaled_MAE
        factorial.append(
            dict(
                protocol=protocol,
                attention_minus_mlp_one_step=mm["attention_one_step"]
                - mm["mlp_one_step"],
                attention_minus_mlp_rollout=mm["attention_rollout"] - mm["mlp_rollout"],
                interaction=(mm["attention_rollout"] - mm["mlp_rollout"])
                - (mm["attention_one_step"] - mm["mlp_one_step"]),
                attention_recursive_minus_direct=mm["attention_rollout"]
                - mm["attention_direct"],
                mlp_recursive_minus_direct=mm["mlp_rollout"] - mm["mlp_direct"],
            )
        )
    pd.DataFrame(factorial).to_csv(out / "tables/factorial_contrasts.csv", index=False)
    final["outcome_group"] = np.select(
        [final.actual.eq(0), final.actual.gt(0)],
        ["zero", "positive"],
        default="negative",
    )
    metrics(final, ["protocol", "target", "model", "outcome_group"]).to_csv(
        out / "tables/zero_positive_negative_errors.csv", index=False
    )

    # Community dependence sensitivity complements original-household clustering.
    groups = pd.DataFrame({"hhid": ids, "origin_group": split.origin_group})
    if {"branchid", "spotno"}.issubset(panel.columns):
        first_location = (
            panel.sort_values("year")
            .drop_duplicates("hhid")
            .set_index("hhid")
            .reindex(ids)
        )
        community = first_location[["branchid", "spotno"]]
        if community.isna().any().any():
            warnings.warn(
                "Some baseline communities are missing; community bootstrap will be skipped."
            )
        else:
            groups["community_group"] = (
                community.astype(str).agg("|".join, axis=1).to_numpy()
            )
            location_audit = groups.merge(
                split[["hhid", "split"]], on="hhid", validate="one_to_one"
            )
            location_audit.groupby("split").agg(
                households=("hhid", "nunique"),
                communities=("community_group", "nunique"),
            ).to_csv(out / "tables/community_split_overlap.csv")
    final = final.merge(
        groups, on=["hhid", "origin_group"], how="left", validate="many_to_one"
    )
    bootstrap_results = []
    for protocol, part in tqdm(
        list(final.groupby("protocol")), desc="Joint paired bootstraps"
    ):
        for cluster in ["origin_group"] + (
            ["community_group"] if "community_group" in part else []
        ):
            unique = sorted(part[cluster].dropna().unique())
            if len(unique) < 2:
                continue
            model_names = sorted(part.model.unique())
            reference_name = "attention_rollout"
            comparators = [name for name in model_names if name != reference_name]
            # Model differences share the same resampled groups and target supports.
            cube = np.zeros((len(unique), len(targets), len(comparators)))
            counts = np.zeros((len(unique), len(targets)))
            for k, target in enumerate(targets):
                tmp = (
                    part.loc[part.target.eq(target)]
                    .pivot(
                        index=["hhid", cluster],
                        columns="model",
                        values="scaled_abs_error",
                    )
                    .reset_index()
                )
                if tmp[model_names].isna().any().any():
                    raise ValueError("Unequal bootstrap comparison support.")
                differences = pd.DataFrame(
                    {name: tmp[reference_name] - tmp[name] for name in comparators}
                )
                differences[cluster] = tmp[cluster]
                agg = (
                    differences.groupby(cluster)[comparators]
                    .sum()
                    .reindex(unique)
                    .fillna(0)
                )
                cube[:, k] = agg.to_numpy()
                counts[:, k] = tmp.groupby(cluster).size().reindex(unique).fillna(0)
            point = (cube.sum(0) / counts.sum(0)[:, None]).mean(0)
            rng, draws = np.random.default_rng(20261016), []
            for start in tqdm(
                range(0, bootstrap_draws, 100),
                desc=f"{protocol}: {cluster}",
                leave=False,
            ):
                w = rng.multinomial(
                    len(unique),
                    np.full(len(unique), 1 / len(unique)),
                    size=min(100, bootstrap_draws - start),
                )
                den = w @ counts
                valid = (den > 0).all(1)
                numerator = (w @ cube.reshape(len(unique), -1)).reshape(
                    len(w), len(targets), -1
                )
                draws.append((numerator[valid] / den[valid, :, None]).mean(1))
            draws = np.concatenate(draws)
            # Multiplicity adjustment is restricted to the eight declared primary contrasts.
            # Forward-time and community intervals remain explicitly exploratory sensitivities.
            for k, comparator in enumerate(comparators):
                adjust = (
                    protocol == "retrospective_rollout_2007"
                    and cluster == "origin_group"
                    and comparator in primary_comparisons
                )
                families = len(primary_comparisons) if adjust else 0
                tail = 0.025 / families if adjust else 0.025
                bootstrap_results.append(
                    dict(
                        protocol=protocol,
                        reference=reference_name,
                        comparator=comparator,
                        clustering=cluster,
                        clusters=len(unique),
                        macro_scaled_MAE_difference=point[k],
                        CI95_lower=np.quantile(draws[:, k], 0.025),
                        CI95_upper=np.quantile(draws[:, k], 0.975),
                        bonferroni_level_lower=(
                            np.quantile(draws[:, k], tail) if adjust else np.nan
                        ),
                        bonferroni_level_upper=(
                            np.quantile(draws[:, k], 1 - tail) if adjust else np.nan
                        ),
                        comparison_family_size=families,
                        expected_tail_draws=len(draws) * tail,
                        low_tail_resolution=bool(adjust and len(draws) * tail < 10),
                        bootstrap_draws=len(draws),
                        interpretation="exploratory conditional percentile intervals",
                    )
                )
    boot = pd.DataFrame(bootstrap_results)
    boot.to_csv(out / "tables/paired_bootstrap_intervals.csv", index=False)
    if len(boot) and boot.low_tail_resolution.any():
        warnings.warn(
            "Some multiplicity-adjusted interval tails have fewer than 10 expected bootstrap draws. Treat them as low-resolution exploratory estimates."
        )

    # Measurement diagnostics: completeness is not automatically the correct estimand.
    completeness = []
    completeness_support = []
    indexed_panel = panel.set_index(["hhid", "year"])
    for target in targets:
        col = target + "__component_fraction"
        if col not in panel:
            continue
        part = final.loc[final.target.eq(target)].copy()
        part["component_fraction"] = [
            indexed_panel.loc[(h, y), col] for h, y in zip(part.hhid, part.year)
        ]
        for threshold in [0.0, 0.5, 1.0]:
            subset = part.loc[part.component_fraction.ge(threshold)]
            for protocol, whole in part.groupby("protocol"):
                retained = subset.loc[subset.protocol.eq(protocol)]
                completeness_support.append(
                    dict(
                        protocol=protocol,
                        target=target,
                        minimum_component_fraction=threshold,
                        available_households=whole.hhid.nunique(),
                        retained_households=retained.hhid.nunique(),
                    )
                )
            if len(subset):
                result = metrics(subset, ["protocol", "target", "model"])
                result["minimum_component_fraction"] = threshold
                completeness.append(result)
    pd.DataFrame(completeness_support).to_csv(
        out / "tables/component_sensitivity_support.csv", index=False
    )
    if completeness:
        pd.concat(completeness, ignore_index=True).to_csv(
            out / "tables/component_coverage_sensitivity.csv", index=False
        )

    # Descriptive inverse-observability weighting; not a cure for nonrandom attrition.
    attrition_rows, attrition_audit = [], []
    baseline_x = np.c_[
        fintr["z"][:, 0].cpu().numpy(), np.isfinite(values[:, 0]), static
    ]
    eligible_baseline = present[:, 0] & np.isfinite(values[:, 0]).any(1)
    fit_observation_ids = final_ids[eligible_baseline[final_ids]]
    eval_observation_ids = test_ids[eligible_baseline[test_ids]]
    for k in pj:
        target = features[k]
        observed = np.isfinite(values[:, test_end, k]).astype(int)
        if np.unique(observed[fit_observation_ids]).size < 2:
            continue
        obs_model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        )
        obs_model.fit(baseline_x[fit_observation_ids], observed[fit_observation_ids])
        pp = obs_model.predict_proba(baseline_x[eval_observation_ids])[:, 1]
        pmap = dict(zip(ids[eval_observation_ids], np.clip(pp, 0.05, 0.95)))
        part = final.loc[
            final.protocol.eq("retrospective_rollout_2007") & final.target.eq(target)
        ].copy()
        part["weight"] = 1 / part.hhid.map(pmap)
        for name, group in part.groupby("model"):
            w = group.weight.to_numpy()
            attrition_rows.append(
                dict(
                    target=target,
                    model=name,
                    weighted_scaled_MAE=float(
                        np.average(group.scaled_abs_error, weights=w)
                    ),
                    effective_sample_size=float(w.sum() ** 2 / np.sum(w**2)),
                    households=len(group),
                )
            )
        labels = observed[eval_observation_ids]
        attrition_audit.append(
            dict(
                target=target,
                households=len(labels),
                endpoint_observation_fraction=float(labels.mean()),
                propensity_AUC=(
                    float(roc_auc_score(labels, pp))
                    if np.unique(labels).size > 1
                    else np.nan
                ),
                min_probability=float(pp.min()),
                max_probability=float(pp.max()),
                clipped_fraction=float(np.mean((pp < 0.05) | (pp > 0.95))),
            )
        )
    pd.DataFrame(attrition_rows).to_csv(
        out / "tables/observability_weight_sensitivity.csv", index=False
    )
    pd.DataFrame(attrition_audit).to_csv(
        out / "tables/observability_model_audit.csv", index=False
    )

    # Low-business-income ranking is a proxy, not verified program eligibility.
    ranking_rows = []
    business = "business_income_real2018"
    if business in features:
        k = features.index(business)
        train_amounts = values[final_ids, : final_end + 1, k].ravel()
        train_amounts = train_amounts[np.isfinite(train_amounts)]
        threshold = float(np.quantile(train_amounts, 0.2))
        for protocol, part in final.loc[final.target.eq(business)].groupby("protocol"):
            for name, group in part.groupby("model"):
                group = group.sort_values(["prediction", "hhid"])
                event_low = group.actual.to_numpy() <= threshold
                budget_n = max(1, int(np.ceil(0.2 * len(group))))
                precision = float(event_low[:budget_n].mean())
                prevalence = float(event_low.mean())
                ranking_rows.append(
                    dict(
                        protocol=protocol,
                        model=name,
                        households=len(group),
                        training_q20=threshold,
                        prevalence=prevalence,
                        precision_at_20pct=precision,
                        recall_at_20pct=(
                            float(event_low[:budget_n].sum() / event_low.sum())
                            if event_low.any()
                            else np.nan
                        ),
                        lift=precision / prevalence if prevalence else np.nan,
                        average_precision=(
                            float(average_precision_score(event_low, -group.prediction))
                            if event_low.any()
                            else np.nan
                        ),
                        prediction_tie_fraction=1
                        - group.prediction.nunique() / len(group),
                        interpretation="descriptive low-income proxy; no causal allocation claim",
                    )
                )
    pd.DataFrame(ranking_rows).to_csv(
        out / "tables/low_income_proxy_ranking.csv", index=False
    )

    # Input missingness and baseline-income subgroup checks on fixed support.
    coverage_map = dict(zip(ids, np.isfinite(values[:, 0]).mean(1)))
    subgroup = final.copy()
    subgroup["baseline_observed_group"] = np.where(
        subgroup.hhid.map(coverage_map) < 0.5, "below_half", "at_least_half"
    )
    metrics(
        subgroup, ["protocol", "target", "model", "baseline_observed_group"]
    ).to_csv(out / "tables/baseline_missingness_subgroups.csv", index=False)
    if business in features:
        bi = features.index(business)
        train_baseline = values[final_ids, 0, bi]
        train_baseline = train_baseline[np.isfinite(train_baseline)]
        cuts = np.unique(np.quantile(train_baseline, [1 / 3, 2 / 3]))
        strata = {
            h: (
                "missing"
                if not np.isfinite(values[i, 0, bi])
                else f'bin_{np.searchsorted(cuts, values[i, 0, bi], side="right") + 1}'
            )
            for i, h in enumerate(ids)
        }
        subgroup["income_stratum"] = subgroup.hhid.map(strata)
        metrics(subgroup, ["protocol", "target", "model", "income_stratum"]).to_csv(
            out / "tables/baseline_income_subgroups.csv", index=False
        )

    # An explicit ledger separates completed computations from unresolved evidence.
    ledger = [
        (
            "Same-row baseline comparison",
            "computed",
            "Zero/median/mean, new models and legacy models share fixed original paired support.",
        ),
        (
            "Attention vs MLP attribution",
            "computed",
            "Two-by-two architecture/objective comparison; matched approximate parameter capacity.",
        ),
        (
            "More supervision vs recursive mechanism",
            "computed",
            "Direct and recursive multi-horizon models use the same windows and label occurrences.",
        ),
        (
            "Imbalance handling",
            "tested, not guaranteed",
            "Hurdle and capped group-balanced losses are evaluated alongside unweighted MAE.",
        ),
        (
            "ADASYN suitability",
            "auxiliary classification diagnostic only",
            "ADASYN resamples frozen continuous embeddings for zero/positive class labels; never monetary targets or panel trajectories. Check status CSV.",
        ),
        (
            "Original-unit objective",
            "tested, not guaranteed",
            "Raw scaled-MAE training is compared with transformed Huber training.",
        ),
        (
            "Seed and community dependence",
            "computed",
            "Seed results plus household/community conditional bootstrap intervals.",
        ),
        (
            "Missingness and attrition",
            "sensitivity only",
            "Observability weights require assumptions; missing-not-at-random bias is unresolved.",
        ),
        (
            "Measurement validity",
            "manual review required",
            "Questionnaire/skip logic and definitions of debt and land must be verified.",
        ),
        (
            "Independent temporal/external replication",
            "not available",
            "No new untouched dataset is created by this cell.",
        ),
        (
            "Calibrated prediction intervals",
            "not implemented",
            "Bootstrap intervals quantify metric differences, not household predictive uncertainty.",
        ),
        (
            "Irregular time-gap extrapolation",
            "audited, not solved",
            "Training and evaluation query-gap ranges are saved; out-of-range gaps remain a limitation.",
        ),
        (
            "Unseen-community generalization",
            "not established",
            "Community bootstrap changes uncertainty; it does not replace spatial holdout.",
        ),
        (
            "Decision utility and causality",
            "not established",
            "Low-income ranking is descriptive; treatment effects and actual allocation benefit are unverified.",
        ),
        (
            "Algorithmic novelty",
            "not established",
            "These are standard follow-up experiments, not proof of a new mathematical method.",
        ),
    ]
    pd.DataFrame(ledger, columns=["criticism", "status", "evidence_or_limit"]).to_csv(
        out / "tables/reviewer_evidence_ledger.csv", index=False
    )

    if make_figures:
        plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 600, "font.size": 9})

        def save(fig, name):
            fig.tight_layout()
            fig.savefig(out / "figures" / (name + ".png"), dpi=600, bbox_inches="tight")
            fig.savefig(out / "figures" / (name + ".pdf"), bbox_inches="tight")
            plt.show()
            plt.close(fig)

        for protocol, part in macro.groupby("protocol"):
            part = part.sort_values("macro_scaled_MAE")
            fig, ax = plt.subplots(figsize=(9, max(5, 0.23 * len(part))))
            ax.barh(
                part.model,
                part.macro_scaled_MAE,
                color=[
                    "#d55e00" if name == "attention_rollout" else "#4477aa"
                    for name in part.model
                ],
            )
            ax.invert_yaxis()
            ax.set(
                xlabel="Macro scaled MAE; lower is better",
                title=protocol + " (exploratory follow-up)",
            )
            save(fig, protocol + "_macro")
        selected_plot_models = [
            "attention_rollout",
            "attention_direct",
            "attention_hurdle",
            "attention_raw_mae",
            "mlp_rollout",
            "training_median",
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, target in zip(axes.flat, targets):
            part = scores.loc[
                scores.protocol.eq("retrospective_rollout_2007")
                & scores.target.eq(target)
            ]
            for name in selected_plot_models:
                a = part.loc[part.model.eq(name)].sort_values("year")
                ax.plot(a.year, a.scaled_MAE, marker="o", label=name)
            ax.set(title=target, xlabel="Target year", ylabel="Scaled MAE")
        axes.flat[0].legend(fontsize=7)
        save(fig, "error_by_horizon")
        zeropos = pd.read_csv(out / "tables/zero_positive_negative_errors.csv")
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, target in zip(axes.flat, targets):
            pp = zeropos.loc[
                zeropos.protocol.eq("retrospective_rollout_2007")
                & zeropos.target.eq(target)
                & zeropos.model.isin(selected_plot_models)
            ]
            pp.pivot(
                index="model", columns="outcome_group", values="scaled_MAE"
            ).plot.bar(ax=ax)
            ax.set(title=target, ylabel="Scaled MAE")
            ax.tick_params(axis="x", rotation=65)
        save(fig, "zero_positive_error_comparison")

    summary = [
        "# Exploratory reviewer follow-up",
        "All comparisons were designed after inspection of the original test results. Original files were not overwritten.",
        "Selection uses training households through 2011 and validation households through 2014. Final fitting ends in 2014.",
        "Existing test households are reused; these results are exploratory, not a new confirmatory validation.",
        "Direct multi-horizon models use the same target-label occurrences as recursive multi-horizon models. One-step models use fewer occurrences.",
        "Community clusters use the first observed household branch/spot identifier; no claim of unseen-community validation is made.",
        "Hurdle forecasts are occurrence probability times a learned positive amount; this is not an exact unconditional-median estimator.",
        "ADASYN is an auxiliary binary occurrence diagnostic on frozen training embeddings. Synthetic embeddings are not asserted to be real household states, and the diagnostic is not a world-model rollout improvement.",
        "ADASYN and nearest-neighbor construction run on CPU; new neural regressors and occurrence heads run on the selected device.",
        "ADASYN references: https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.ADASYN.html and https://imbalanced-learn.org/stable/common_pitfalls.html",
        "Balanced losses change the training risk; unweighted MAE remains the evaluation criterion.",
        "No calibrated household prediction intervals, external replication, questionnaire validation, or causal policy evaluation are supplied.",
        "\n## Macro scores\n\n```text\n"
        + macro.sort_values(["protocol", "macro_scaled_MAE"])
        .round(6)
        .to_string(index=False)
        + "\n```",
        "\n## Evidence ledger\n\n```text\n"
        + pd.DataFrame(
            ledger, columns=["criticism", "status", "evidence_or_limit"]
        ).to_string(index=False)
        + "\n```",
        "Multiplicity adjustment covers the eight declared primary reference comparisons on original-household clustering. Forward-time and community sensitivity intervals are unadjusted.",
        "Bootstrap intervals are conditional on fitted predictions. Bonferroni-level percentile intervals are exploratory approximations; inspect expected_tail_draws and cluster counts.",
        "Original-unit inversion has a numeric log guard of 30. Review numeric_guard_audit.csv; this is not target winsorization.",
        "CPU is used for data preparation, classical observability regression, tables, bootstrap and plotting. All new neural training and prediction use the displayed device.",
    ]
    report = out / "reviewer_followup_summary.md"
    report.write_text("\n\n".join(summary), encoding="utf-8")
    packet = out / "reviewer_followup_packet.zip"
    with ZipFile(packet, "w", ZIP_DEFLATED) as archive:
        for p in [
            report,
            out / "protocol.json",
            out / "environment.json",
            out / "selection_frozen.json",
            out / "training_complete.json",
        ]:
            archive.write(p, str(p.relative_to(out)))
        for p in sorted((out / "tables").glob("*.csv")):
            archive.write(p, str(p.relative_to(out)))
        for p in [
            source / "aggregation_audit.csv",
            source / "source_variable_dictionary.csv",
        ]:
            if p.exists():
                archive.write(p, "original_audit/" + p.name)
    print("\nFinal-horizon macro scores:")
    print(
        macro.sort_values(["protocol", "macro_scaled_MAE"])
        .round(6)
        .to_string(index=False)
    )
    print(
        "\nTraining and programmed analyses completed. Remaining evidence gaps are in reviewer_evidence_ledger.csv."
    )
    print("Report:", report)
    print("Attach:", packet)
    return str(out)


if __name__ == "__main__":
    reviewer_followup(sys.argv[1], require_cuda=True)
