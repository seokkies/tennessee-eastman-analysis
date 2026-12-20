"""감산으로 정지를 피한 운전을 '정지 없음'으로 배우면 대응하지 않을 때의 위험을 낮게 보는지 잰다.
python averted.py run <추가 묶음> <학습표> <정지 예측 결과> <작업 폴더> [test|valid] [최대 개수]
    학습 자료마다 다시 학습해 대응 없는 운전과 감산한 운전의 점수를 남긴다. 다시 돌리면 남은 것만 한다
python averted.py tables <추가 묶음> <학습표> <정지 예측 결과> <작업 폴더> <출력 폴더> [test|valid]
    남긴 점수로 성적표와 차이의 구간을 만든다

감산 운전은 바탕이 된 기본 운전과 시드가 같아 그 운전의 학습·검증·시험 구분을 따른다."""
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
import train  # noqa: E402
from damage import VARS, base_table, draws, free_gb, measures, set_dev  # noqa: E402
from table import INPUTS, LABELS, SENSORS, one_run  # noqa: E402
from train import SETS, Y, fit, has, judge, prob, tally, thresholds  # noqa: E402

SEED, REPEATS = 20261222, 5
THREADS = train.CORES = 3  # 로지스틱은 스레드 수가 다르면 답이 조금 달라진다
DELAYS = (1, 4, 8, 12)     # 경보 뒤 감산까지의 시간. 감산 시드마다 네 번 모두 있다
A_LOSS = 6
RECORD = ["cut_on", "cut_hours"]
FLOWS = [v for v in SENSORS if v.endswith(("_flow", "_underflow"))]  # 감산하면 같이 줄어드는 계기
MODELS = ("로지스틱", "LightGBM")
DOSES = ("일부 대응", "모두 대응")
INPUT_SETS = ("전체 입력", "유량 뺌")
NONE, OUT, NO_LOG, LOG = "대응 없음", "감산 시드 뺌", "감산, 기록 뺌", "감산, 기록 넣음"
CONDITIONS = (NONE, NO_LOG, LOG, OUT)

# 먼저 볼 견줌은 하나이고 결과를 보기 전에 정했다. 나머지 구간은 보정하지 않았다
PAIRS = [(NO_LOG, LOG), (NO_LOG, NONE), (LOG, NONE), (NO_LOG, OUT), (OUT, NONE)]
MAIN = ("일부 대응", "전체 입력", "로지스틱", "감산 짝 시드", "predicted_last8", NO_LOG, LOG)


def tasks():
    """(자료 크기, 입력, 조건, 모델, 반복). 자료와 계산이 반복마다 같은 로지스틱은 한 번만 한다."""
    return [(d, i, c, k, r) for i in INPUT_SETS for d in DOSES for k in MODELS for r in range(REPEATS) for c in CONDITIONS
            if not (k == "로지스틱" and c in (NONE, OUT) and r)]


def part_file(work, d, i, c, k, r):
    return work / f"{DOSES.index(d)}{INPUT_SETS.index(i)}{CONDITIONS.index(c)}{MODELS.index(k)}_{r}.npz"


def run_info(folder):
    return pd.read_csv(folder / "split.csv", encoding="utf-8-sig", keep_default_na=False, na_values={c: [""] for c in ("stop_h", "fault_factor", "off_spec_h")}).set_index("run_id")


def cut_runs(more, info):
    """감산 운전 목록. split 은 같은 시드의 기본 운전에서 가져온다."""
    M = pd.read_csv(more / "summary.csv", encoding="utf-8-sig").set_index("run_id")
    M = M[(M.action == "감산 30%") & M.delay.isin(DELAYS)]
    return M[["base", "unit", "seed", "onset_h", "delay", "move_start_h", "stop_h"]].assign(split=M.base.map(info.split), base_stop_h=M.base.map(info.stop_h))


def cut_rows(more, folder, work, cuts):
    """감산 운전으로 학습표와 같은 줄을 만든다. 정답은 감산한 기록에 남은 정지로만 만든다."""
    f = work / "cut_rows.parquet"
    if not f.exists():
        with Pool(THREADS) as p:
            T = pd.concat([x for _, x, _ in p.imap(partial(one_run, src=more / "runs"), cuts.index, chunksize=8)], ignore_index=True)
        X = T.reindex(columns=INPUTS).to_numpy("float32")
        set_dev(X, T.unit, pd.read_csv(folder / "baseline.csv", encoding="utf-8-sig", index_col=0, float_precision="round_trip")[VARS])
        assert np.isfinite(X).all()
        pd.concat([T[["run_id", "unit", "time_h", *LABELS]], pd.DataFrame(X, columns=INPUTS)], axis=1).to_parquet(f, index=False)
    T = pd.read_parquet(f)
    return with_record(T.assign(split=T.run_id.map(cuts.split), base=T.run_id.map(cuts.base)), T.run_id.map(cuts.move_start_h))


def with_record(T, start):
    """그 시각까지의 조작 기록. 감산하지 않은 운전의 start 는 빈칸이다."""
    since = (T.time_h - start).clip(lower=0).fillna(0).astype("float32")
    return T.assign(cut_on=(since > 0).astype("float32"), cut_hours=since)


def chosen(cuts, repeat):
    """시드마다 감산 운전 하나. 정지했는지는 보지 않고 고른다."""
    g = np.random.default_rng([SEED, repeat])
    return [g.choice(np.sort(i)) for _, i in sorted(cuts.groupby("base").groups.items())]


def training(T, cut, cuts, info, dose, condition, repeat):
    """학습·검증 줄. 줄 순서는 기본 운전 번호와 시각 순이라 조건이 달라도 같은 시드가 같은 자리에 온다."""
    seeds = set(cuts.base)
    drop = set() if condition == NONE else set(seeds)
    if dose == "모두 대응":
        drop |= set(info.index[has(info, A_LOSS)]) - seeds
    out = T[(T.split != "test") & ~T.run_id.isin(drop)]
    if condition in (NO_LOG, LOG):
        new = cut[(cut.split != "test") & cut.run_id.isin(chosen(cuts, repeat))]
        out = pd.concat([out, new[out.columns]], ignore_index=True).sort_values(["base", "time_h"], kind="stable")
    return out.reset_index(drop=True)


def columns(kind, plans, inputs, condition):
    cols = SETS[plans[kind][1]]
    if inputs == "유량 뺌":
        cols = [c for c in cols if not c.startswith(tuple(f"{v}_" for v in FLOWS))]
    return cols + RECORD if condition == LOG else list(cols)


def full_info(info, cuts):
    """기본 운전과 감산 운전을 같이 찾는 표. 정지 시각은 저마다 기록에 남은 것이다."""
    return pd.concat([info, cuts[["unit", "split", "onset_h", "stop_h"]].assign(block="개입")])


def load(more, folder, work):
    info = run_info(folder)
    cuts = cut_runs(more, info)
    cut = cut_rows(more, folder, work, cuts)
    K, X = base_table(folder)
    T = pd.concat([K, pd.DataFrame(X, columns=INPUTS, copy=False)], axis=1)
    return info, cuts, with_record(T.assign(base=T.run_id), pd.Series(np.nan, index=T.index)), cut


def run(more, folder, models, work, on="test", limit=None):
    (work / on).mkdir(parents=True, exist_ok=True)
    info, cuts, T, cut = load(more, folder, work)
    plans, both = joblib.load(models / "models.joblib")["plans"], full_info(info, cuts)
    seen = {"base": T[T.split == on].reset_index(drop=True), "cut": cut[cut.split == on].reset_index(drop=True)}
    seen["cut_unlogged"] = seen["cut"].assign(**dict.fromkeys(RECORD, np.float32(0)))
    clean = T[T.split == "valid"].reset_index(drop=True)
    T = T[T.split != "test"].reset_index(drop=True)
    todo = [t for t in tasks() if not part_file(work / on, *t).exists()][:limit]
    print("남은 것", len(todo), flush=True)
    for dose, inputs, condition, kind, repeat in todo:
        while free_gb() < 2:
            time.sleep(20)
        at = time.time()
        A = training(T, cut, cuts, info, dose, condition, repeat)
        tr, va = (A[A.split == s].reset_index(drop=True) for s in ("train", "valid"))
        del A
        cols, (_, _, how, setting) = columns(kind, plans, inputs, condition), plans[kind]
        with threadpool_limits(THREADS):
            m = fit(kind, tr, va, cols, how, setting, repeat)
            out = {k: prob(m, t, cols).astype("float64") for k, t in seen.items()}
            meta = {"thr": thresholds(va, prob(m, va, cols), both), "thr_clean": thresholds(clean, prob(m, clean, cols), both)}
        meta |= {f"{s}_{a}": int(b) for s, g in (("train", tr), ("valid", va)) for a, b in
                 (("runs", g.run_id.nunique()), ("stopped", both.stop_h[g.run_id.unique()].notna().sum()),
                  ("rows", len(g)), ("positive", g[Y].sum()), ("cut_runs", g.run_id[g.run_id.str.startswith("c")].nunique()))}
        f = part_file(work / on, dose, inputs, condition, kind, repeat)
        with open(f.with_suffix(".tmp"), "wb") as h:
            np.savez_compressed(h, meta=json.dumps(meta), cols=np.array(cols), **out)
        os.replace(f.with_suffix(".tmp"), f)
        del tr, va, m
        print(dose, inputs, condition, kind, repeat, f"{time.time() - at:.0f}초 남은 메모리 {free_gb():.1f}", flush=True)


# ---- 성적표 ----

def would_stop(cut, cuts):
    """감산해서 끝까지 안 멈춘 운전의 감산 뒤 줄 가운데, 같은 시드를 그대로 두었으면 8시간 안에 멈췄을 줄."""
    left = cut.run_id.map(cuts.base_stop_h) - cut.time_h
    return ((left > 0) & (left <= 8) & (cut.cut_on == 1) & cut.run_id.map(cuts.stop_h).isna()).to_numpy()


def tables(more, folder, models, work, out, on="test"):
    out.mkdir(parents=True, exist_ok=True)
    info, cuts, T, cut = load(more, folder, work)
    K, cut = T.loc[T.split == on, ["run_id", "unit", "time_h", Y]].reset_index(drop=True), cut[cut.split == on].reset_index(drop=True)
    del T
    I = info[info.split == on].sort_index()
    I["stopped"] = I.stop_h.notna()
    pair = I[I.index.isin(cuts.base)]
    groups = {("합계", "감산 짝 시드"): pair, ("합계", "전체"): I} | {("호기", f"짝 {u}호기"): g for u, g in pair.groupby("unit")}
    groups = {k: (g.index, draws(g)) for k, g in groups.items()}
    hidden = would_stop(cut, cuts)
    H = cut[hidden]
    seeds, W = groups["합계", "감산 짝 시드"]
    code = H.base.map({r: i for i, r in enumerate(seeds)}).to_numpy()
    left = K.run_id.map(info.stop_h) - K.time_h
    bins = pd.cut(left, [0, 2, 4, 6, 8], labels=["0~2", "2~4", "4~6", "6~8"])
    near = K.run_id.isin(pair.index) & bins.notna()

    S, thr, hours, dist = [], [], [], {}
    for t in tasks():
        f = part_file(work / on, *t)
        if not f.exists():
            continue
        z, (dose, inputs, condition, kind, repeat) = np.load(f), t
        meta, key = json.loads(str(z["meta"])), dict(zip(("dose", "inputs", "condition", "method", "repeat"), t))
        for where, name in (("thr", "그 자료의 검증"), ("thr_clean", "대응 없는 검증")):
            th = {int(u): v for u, v in meta[where].items()}
            thr += [{**key, "unit": u, "threshold_from": name, "threshold": v} for u, v in th.items()]
            P = judge(K, z["base"], th, info)
            for (by, group), (pick, w) in groups.items():
                total = where == "thr" and by == "합계"
                got = measures(K, z["base"], P.loc[pick], w if total else w[:1])
                if total and group == "감산 짝 시드":
                    for c, x in (("averted_logged", z["cut"]), ("averted_unlogged", z["cut_unlogged"])):
                        got[c] = W @ np.bincount(code, x[hidden], len(seeds)) / (W @ np.bincount(code, minlength=len(seeds)))
                n = tally(P.loc[pick])
                S.append({**key, "threshold_from": name, "by": by, "group": group, "unit": int(group[2]) if by == "호기" else 0, **n,
                          **{k: v[0] for k, v in got.items() if k not in n}, **{k: v for k, v in meta.items() if not k.startswith("thr")}})
                if total:
                    for m, v in got.items():
                        dist.setdefault((dose, inputs, kind, group, m, condition), {})[repeat] = v
        g = pd.Series(z["base"][near]).groupby(bins[near].to_numpy(), observed=True)
        hours += [{**key, "hours_to_stop": b, "rows": len(v), "predicted": v.mean(), "median": v.median(), "under_half": (v < .5).mean()} for b, v in g]
    pd.DataFrame(S).to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thr).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hours).to_csv(out / "by_hours.csv", index=False, encoding="utf-8-sig")

    rows = []
    for dose, inputs, kind, group, m in dict.fromkeys(k[:5] for k in dist):
        for a, b in PAIRS:
            x, y = (dist.get((dose, inputs, kind, group, m, c)) for c in (a, b))
            if not x or not y:
                continue
            reps = sorted(set(x) | set(y))
            pick = lambda v, r: v[r if len(v) > 1 else 0]  # noqa: E731
            reps = [r for r in reps if all(r in v or len(v) == 1 for v in (x, y))]
            d = np.array([pick(x, r) - pick(y, r) for r in reps])
            lo, hi = np.nanquantile(d.mean(0)[1:], [.025, .975])
            rows.append({"dose": dose, "inputs": inputs, "method": kind, "group": group, "metric": m, "condition": a, "against": b, "repeats": len(reps),
                         "value": np.mean([pick(x, r)[0] for r in reps]), "against_value": np.mean([pick(y, r)[0] for r in reps]), "difference": d[:, 0].mean(), "low": lo, "high": hi,
                         "main": (dose, inputs, kind, group, m, a, b) == MAIN, "repeat_min": d[:, 0].min(), "repeat_max": d[:, 0].max(), "repeat_sd": d[:, 0].std(ddof=1) if len(d) > 1 else np.nan})
    pd.DataFrame(rows).to_csv(out / "differences.csv", index=False, encoding="utf-8-sig")

    picks = [cuts.loc[chosen(cuts, r)].assign(repeat=r) for r in range(REPEATS)]
    pd.concat(picks).reset_index()[["repeat", "run_id", "base", "split", "unit", "delay", "move_start_h", "stop_h", "base_stop_h"]].to_csv(out / "picked_runs.csv", index=False, encoding="utf-8-sig")
    print("조각", len({(r["dose"], r["inputs"], r["condition"], r["method"], r["repeat"]) for r in S}), "/", len(tasks()), "| 가려진 줄", hidden.sum(), "| 차이", len(rows))


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[2:6]]
    if sys.argv[1] == "run":
        run(*paths, *(sys.argv[6:7] or ["test"]), *(int(x) for x in sys.argv[7:8]))
    else:
        tables(*paths, Path(sys.argv[6]), *sys.argv[7:8])
