"""사고 기록이 빠지거나 지워지거나 정상값으로 덮였을 때 정지 예측이 얼마나 나빠지는지 잰다.
python damage.py run <본 데이터> <학습표> <정지 예측 결과> <작업 폴더> [test|valid] [최대 개수]
    훼손마다 자료를 만들고 다시 학습해 온전한 시험(또는 검증) 운전의 점수를 남긴다. 다시 돌리면 남은 것만 한다
python damage.py tables <본 데이터> <학습표> <정지 예측 결과> <작업 폴더> <출력 폴더> [test|valid]
    남긴 점수로 성적표와 구간을 만든다

훼손은 학습·검증 운전에만 넣는다. 모델 종류와 설정은 3단계에서 정한 것을 그대로 쓰고 문턱만 훼손된 검증 운전으로 다시 잡는다."""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
import train  # noqa: E402
from table import CONC, HOUR, INPUTS, KEEP_OUT, SENSORS, features, labels, row_times  # noqa: E402
from train import RULES, SETS, Y, fit, judge, prob, tally, thresholds  # noqa: E402

SEED = 20261221
LEVELS, REPEATS = (.1, .3, .5, .7), 5
VARS = SENSORS + CONC
TAIL_H = 8.0         # 정지 몇 시간 전부터 지우거나 덮는가
LONG_GAP = HOUR // 2  # 이보다 긴 공백(표본 수)에 4시간 창이 닿는 줄은 쓰지 않는다
THREADS = train.CORES = 3  # 로지스틱은 스레드 수가 다르면 답이 조금 달라진다. 3단계 결과가 그대로 나오는 수다
MODELS = ("로지스틱", "LightGBM")

BASE = "온전"
TAIL, TAIL_ALL = "정지 8시간 전부터 삭제", "정지 8시간 전부터 삭제, 끝까지 정지 안 함으로 씀"
WHOLE, MATCH = "사고 운전 전체 삭제", "남은 정지 수를 맞춘 온전한 자료"
MISS_T, MISS_W = "난수 결측 (8시간 삭제와 같은 양)", "난수 결측 (전체 삭제와 같은 양)"
GAP_T, GAP_W = "무작위 구간 (8시간 삭제와 같은 길이)", "무작위 구간 (전체 삭제와 같은 길이)"
OVER, OVER_ALL, OVER_C = "정상값 덮어쓰기", "정상값 덮어쓰기, 끝까지 정지 안 함으로 씀", "정상 운전 무작위 구간 덮기"
GRID = {f"{m}분 {what}": (m * HOUR // 60, how) for m in (3, 15) for what, how in (("간격으로 줄이기만", ""), ("이상치 제거", "통계"), ("같은 수 무작위 제거", "무작위"))}
DAMAGE = (TAIL, TAIL_ALL, WHOLE, MATCH, MISS_T, MISS_W, GAP_T, GAP_W, OVER_ALL, OVER_C)
# 덮어쓴 운전에서 끝 8시간을 빼면 덮은 값이 학습표에 들어가지 않아 TAIL_ALL 과 같은 표가 된다. 따로 학습하지 않고 그 점수를 쓴다
SAME_AS = {OVER: TAIL_ALL}

# 먼저 볼 견줌. 결과를 보기 전에 정했고 이 여섯은 99% 구간도 낸다(95% 를 여섯으로 나눈 것에 가깝다). 나머지는 보정하지 않은 95% 구간이다
MAIN = [(TAIL, .5, MATCH), (WHOLE, .5, MATCH), (OVER, .5, MATCH), (OVER_ALL, .5, MATCH), ("3분 이상치 제거", 1., "3분 같은 수 무작위 제거"), ("15분 이상치 제거", 1., "15분 같은 수 무작위 제거")]
AGAINST = {TAIL: (MATCH, WHOLE, MISS_T, GAP_T), TAIL_ALL: (MATCH, WHOLE, MISS_T, GAP_T), WHOLE: (MATCH, MISS_W, GAP_W), OVER: (MATCH, OVER_C), OVER_ALL: (MATCH, OVER_C),
           **{f"{m}분 이상치 제거": (f"{m}분 같은 수 무작위 제거", f"{m}분 간격으로 줄이기만") for m in (3, 15)}}


def tasks():
    out = [(BASE, 0., r) for r in range(REPEATS)]
    out += [(c, v, r) for r in range(REPEATS) for v in LEVELS for c in DAMAGE]
    return out + [(c, 1., r) for c in GRID for r in range(REPEATS)]


# ---- 무엇을 지우고 덮을지 ----

def run_info(src, folder):
    info = pd.read_csv(folder / "split.csv", encoding="utf-8-sig", keep_default_na=False, na_values={c: [""] for c in ("stop_h", "fault_factor", "off_spec_h")}).set_index("run_id")
    info["n"] = pd.read_csv(src / "summary.csv", encoding="utf-8-sig").set_index("run_id").rows
    return info


def tail_start(stop):
    """정지 8시간 전 시각의 표본 번호. i 번째 표본의 시각은 (i + 1) / 100 시간이다."""
    return np.ceil((np.asarray(stop) - TAIL_H) * HOUR - 1e-6).astype(int) - 1


def plan(name, level, repeat, info):
    """지우거나 덮을 자리. drop 통째로 뺀 운전, gone (운전, 시작, 끝) 지운 구간, scatter {운전: 흩어 지운 표본 수},
    put (운전, 시작, 끝, 가져온 운전, 가져온 시작) 덮은 구간, lost 정지 기록이 사라진 운전. 끝은 들어가지 않는다."""
    p = {"drop": [], "gone": [], "scatter": {}, "put": [], "lost": [], "keep": name in (TAIL_ALL, OVER_ALL), "grid": GRID.get(name)}
    if name == BASE or name in GRID:
        return p
    for s, split in enumerate(("train", "valid")):
        I = info[info.split == split]
        stopped, calm = I.index[I.stop_h.notna()], I.index[I.stop_h.isna()]
        # 같은 반복이면 어느 훼손이든 같은 운전을 고르고, 비율이 크면 작은 비율에서 고른 것을 포함한다
        hit = np.random.default_rng([SEED, repeat, s, 0]).permutation(stopped)[:round(level * len(stopped))]
        g = np.random.default_rng([SEED, repeat, s, 1 + DAMAGE.index(SAME_AS.get(name, name)), round(level * 100)])
        n, a = I.n[hit].to_numpy(), tail_start(I.stop_h[hit])
        length = n if name in (WHOLE, MISS_W, GAP_W) else n - a
        if name in (WHOLE, MATCH):
            p["drop"] += list(hit)
            if name == MATCH:  # 안 멈춘 운전도 같은 비율로 줄여 정지가 섞인 비율을 지킨다
                p["drop"] += list(np.random.default_rng([SEED, repeat, s, 99]).permutation(calm)[:round(level * len(calm))])
        elif name in (TAIL, TAIL_ALL):
            p["gone"] += list(zip(hit, a.tolist(), n.tolist()))
            p["lost"] += list(hit)
        elif name in (MISS_T, MISS_W):
            p["scatter"] |= {r: int(k) for r, k in zip(I.index, g.multivariate_hypergeometric(I.n.to_numpy(), length.sum(), method="marginals")) if k}
        elif name in (GAP_T, GAP_W):
            free = I.n.copy()
            for L in np.sort(length)[::-1].tolist():
                r = g.choice(free.index[free >= L])
                b = int(g.integers(0, free[r] - L + 1))
                p["gone"].append((r, b, b + L))
                if b + L == free[r] and r in stopped:
                    p["lost"].append(r)
                free = free.drop(r)
        else:
            normal = I[I.block == "정상"]
            if name == OVER_C:  # 정상 운전마다 겹치지 않는 자리를 여덟 개쯤 만들고 그 안에서 뽑는다
                wide = int(length.max())
                spots = [(r, o + k * wide) for r, m in normal.n.items() for o in [int(g.integers(0, m % wide + 1))] for k in range(m // wide)]
                where = [spots[i] for i in g.permutation(len(spots))[:len(hit)]]
            else:
                where = list(zip(hit, a.tolist()))
                p["lost"] += list(hit)
            for (r, b), L in zip(where, length.tolist()):
                donor = g.choice([x for x in normal.index[normal.unit == I.unit[r]] if x != r])
                p["put"].append((r, b, b + L, donor, int(g.integers(0, normal.n[donor] - L + 1))))
    return p


# ---- 훼손된 기록으로 줄을 만든다 ----

def read(src, run):
    with np.load(src / "runs" / f"{run}.npz") as z:
        d, cols = z["data"], list(z["cols"])
    return d[:, 0], d[:, [cols.index(v) for v in VARS]]


def hold(x, bad):
    """빈 곳(표본 x 변수, 또는 표본 x 1)을 바로 앞에 남은 값으로 채운다. 맨 앞이 비었으면 처음 남은 값을 쓴다. 뒤쪽 값을 앞으로 끌어오는 곳은 맨 앞뿐이다."""
    i = np.maximum.accumulate(np.where(bad, -1, np.arange(len(x))[:, None]), axis=0)
    return np.take_along_axis(x, np.where(i < 0, (~bad).argmax(0), i), 0)


def thin(d, every, how, g=None):
    """every 표본마다 한 점만 남긴 자료. how 에 따라 이상치나 같은 수의 무작위 점을 지운 뒤, 다음 점이 나올 때까지 앞 점을 쓴다.
    지운 자리도 돌려준다."""
    from spikes import rolling_outliers
    p = d[every - 1::every]
    bad = np.zeros(p.shape, bool)
    if how:
        bad = np.column_stack([rolling_outliers(p[:, j], every / HOUR) for j in range(p.shape[1])])
        if how == "무작위":
            bad = np.column_stack([g.permutation(b) for b in bad.T])
    return hold(p, bad)[np.maximum((np.arange(len(d)) + 1) // every - 1, 0)], bad


def run_rows(time_h, d, gone, stop, keep):
    """한 운전의 줄. gone 은 지운 표본, stop 은 남아 있는 정지 기록(없으면 None).
    stop 이 None 이면 남은 기록의 끝 8시간은 뒤를 다 못 봐서 뺀다. keep 이면 빼지 않고 끝까지 정지 안 함으로 쓴다."""
    if gone.all():
        return np.array([]), np.array([]), np.empty((0, len(INPUTS) - len(VARS)), "float32")
    last = round(float(time_h[np.flatnonzero(~gone)[-1]]), 2)
    t = row_times(stop, last + KEEP_OUT * keep)
    edge = np.flatnonzero(np.diff(np.r_[0, gone, 0]))
    long = np.zeros(len(gone) + 1, int)
    for a, b in edge.reshape(-1, 2):
        if b - a > LONG_GAP:
            long[a + 1:b + 1] = 1
    long, n = long.cumsum(), np.round(t * HOUR).astype(int)
    t = t[long[n] == long[n - 4 * HOUR]]
    if not len(t):
        return t, t, np.empty((0, len(INPUTS) - len(VARS)), "float32")
    X = features(hold(d, gone[:, None]), VARS, t)
    return t, labels(t, stop, None)[Y].to_numpy(), X.to_numpy("float32")


def base_table(folder):
    """학습표를 (묶음 열, 입력 행렬)로 읽는다. 입력 순서는 INPUTS 다."""
    T = pd.read_parquet(folder / "train_table.parquet", columns=["run_id", "unit", "split", "time_h", Y, *INPUTS])
    X = np.empty((len(T), len(INPUTS)), "float32")
    for j, c in enumerate(INPUTS):
        X[:, j] = T[c].to_numpy()
    return T[["run_id", "unit", "split", "time_h", Y]].copy(), X


RAW = [i for i, c in enumerate(INPUTS) if not c.endswith("_dev")]
DEV = [INPUTS.index(f"{v}_dev") for v in VARS]
M1 = [INPUTS.index(f"{v}_m1") for v in VARS]


def set_dev(X, unit, usual):
    """평소 값과의 차이를 usual(호기 x 변수)로 다시 쓴다."""
    X[:, DEV] = (X[:, M1].astype(float) - usual.loc[unit].to_numpy()).astype("float32")


def build(p, src, info, K, X, repeat=0):
    """계획 p 대로 망가뜨린 학습·검증표. 달라진 운전만 원자료에서 다시 만들고 나머지는 학습표의 줄을 그대로 쓴다.
    (묶음 열, 입력, 운전 정보, 호기별 평소 값 또는 None, 원자료에서 지운 양)을 준다. 평소 값이 None 이면 학습표와 같다."""
    use = info[info.split != "test"].copy()
    use.loc[p["lost"], "stop_h"] = np.nan
    gone, put = {}, {}
    for r, a, b in p["gone"]:
        gone.setdefault(r, []).append((a, b))
    for r, *x in p["put"]:
        put.setdefault(r, []).append(x)
    touched = sorted(set(use.index) if p["grid"] else set(gone) | set(put) | set(p["scatter"]))
    keys, blocks, usual, cut = [], [], {}, {"points": 0, "removed": 0, "points_last8": 0, "removed_last8": 0}
    normal = use.index[(use.block == "정상") & (use.split == "train")]
    for r in touched:
        time_h, d = read(src, r)
        bad = np.zeros(len(d), bool)
        for a, b in gone.get(r, []):
            bad[a:b] = True
        if r in p["scatter"]:
            bad[np.random.default_rng([SEED, repeat, 77, int(r[1:])]).choice(len(d), p["scatter"][r], replace=False)] = True
        if r in put:
            d = d.copy()
            for a, b, donor, s in put[r]:
                d[a:b] = read(src, donor)[1][s:s + b - a]
        d[bad] = np.nan  # 지운 값이 뒤에서 쓰이면 특징에 빈 값이 남아 아래 검사에 걸린다
        if p["grid"]:
            d, out = thin(d, *p["grid"], np.random.default_rng([SEED, repeat, 78, int(r[1:])]))
            late = np.zeros(len(out), bool) if np.isnan(use.stop_h[r]) else np.arange(1, len(out) + 1) * p["grid"][0] - 1 >= tail_start(use.stop_h[r])
            for k, x in zip(cut, (out.size, out.sum(), out[late].size, out[late].sum())):
                cut[k] += int(x)
        stop = None if np.isnan(use.stop_h[r]) else use.stop_h[r]
        t, y, x = run_rows(time_h, d, bad, stop, p["keep"])
        assert np.isfinite(x).all(), r
        keys.append(pd.DataFrame({"run_id": r, "unit": use.unit[r], "split": use.split[r], "time_h": t, Y: y}))
        blocks.append(x)
        if r in normal:
            later = d[24 * HOUR:][~bad[24 * HOUR:]]
            usual[r] = later.astype(float).mean(0) if len(later) else None

    stay = (K.split != "test").to_numpy() & ~K.run_id.isin({*touched, *p["drop"]}).to_numpy()
    key = pd.concat([K[stay], *keys], ignore_index=True)
    new = np.empty((len(key), len(INPUTS)), "float32")
    new[:stay.sum()] = X[stay]
    if blocks:
        new[stay.sum():, RAW] = np.vstack(blocks)
    order = np.lexsort((key.time_h, key.run_id))
    key, new = key.iloc[order].reset_index(drop=True), new[order]
    level = None
    if usual or set(normal) & set(p["drop"]):  # 평소 값도 남은 기록으로만 다시 구한다
        rest = {r: usual[r] if r in usual else read(src, r)[1][24 * HOUR:].astype(float).mean(0) for r in normal if r not in p["drop"]}
        rest = {r: u for r, u in rest.items() if u is not None}
        level = pd.DataFrame(rest, index=VARS).T.groupby(use.unit).mean()
    if level is not None or touched:
        if level is None:
            level_now = pd.read_csv(LEVEL_FILE[0], encoding="utf-8-sig", index_col="unit")[VARS]
            fresh = key.run_id.isin(touched).to_numpy()
            part = new[fresh]
            set_dev(part, key.unit[fresh], level_now)
            new[fresh] = part
        else:
            set_dev(new, key.unit, level)
    return key, new, use.drop(index=p["drop"]), level, cut


LEVEL_FILE = [None]  # 학습표의 baseline.csv. run 이 채운다


def amounts(p, info, key, cut, K):
    """무엇을 얼마나 지웠는지 나눔(학습·검증)마다 한 줄."""
    out = []
    for split in ("train", "valid"):
        I, k = info[info.split == split], key[key.split == split]
        span = [b - a for r, a, b in p["gone"] if r in I.index] + [b - a for r, a, b, *_ in p["put"] if r in I.index]
        drop = [r for r in p["drop"] if r in I.index]
        stops = I.stop_h.notna()
        out.append({"split": split, "runs_dropped": len(drop), "stops_dropped": int(stops[drop].sum()), "stop_records_lost": sum(r in I.index for r in p["lost"]),
                    "stops_left": int(stops.sum() - stops[drop].sum() - sum(r in I.index for r in p["lost"])),
                    "spans": len(span), "span_samples": sum(span), "scattered_samples": sum(v for r, v in p["scatter"].items() if r in I.index),
                    "dropped_samples": int(I.n[drop].sum()), "samples_all": int(I.n.sum()), "rows_before": int((K.split == split).sum()), "rows_after": len(k),
                    "positive_before": int(K[Y][K.split == split].sum()), "positive_after": int(k[Y].sum()), "positive_share": k[Y].mean(),
                    **({f"cells_{a}": b for a, b in cut.items()} if p["grid"] else {})})
    return out


# ---- 학습 ----

def free_gb():
    class M(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("total", "avail", "a", "b", "c", "d", "e")]
    m = M()
    m.size = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**30


def frame(key, X):
    return pd.concat([key.reset_index(drop=True), pd.DataFrame(X, columns=INPUTS, copy=False)], axis=1)


def part_file(work, name, level, repeat):
    return work / f"{([BASE, *DAMAGE, *GRID]).index(name):02d}_{round(level * 100):03d}_{repeat}.npz"


def run(src, folder, models, work, on="test", limit=None):
    work = work / on
    work.mkdir(parents=True, exist_ok=True)
    LEVEL_FILE[0] = folder / "baseline.csv"
    info, C = run_info(src, folder), joblib.load(models / "models.joblib")["plans"]
    K, X = base_table(folder)
    clean, held = {s: (K[K.split == s].reset_index(drop=True), X[(K.split == s).to_numpy()]) for s in {"valid", on}}, None
    todo = [t for t in tasks() if not part_file(work, *t).exists()][:limit]
    print("남은 것", len(todo), flush=True)
    for name, level, repeat in todo:
        while free_gb() < 2:
            time.sleep(20)
        at = time.time()
        fixed = name == BASE or name in GRID and GRID[name][1] != "무작위"  # 반복해도 자료가 같다
        if held is None or held[0] != (name, level) or not fixed:
            held = None
            p = plan(name, level, repeat, info)
            key, new, now, usual, cut = build(p, src, info, K, X, repeat)
            T = frame(key, new)
            del new
            held = (name, level), T, now, usual, amounts(p, info, key, cut, K), p
        _, T, now, usual, amount, p = held
        tr, va = (T[T.split == s].reset_index(drop=True) for s in ("train", "valid"))
        seen = {}
        for s, (k, x) in clean.items():
            x = x.copy()
            if usual is not None:
                set_dev(x, k.unit, usual)
            seen[s] = frame(k, x)
        built, out, meta = time.time() - at, {}, {"condition": name, "level": level, "repeat": repeat, "amounts": amount, "thr": {}, "thr_clean": {}}
        for kind in MODELS:
            _, cols, how, setting = C[kind]
            cols, at = SETS[cols], time.time()
            # 자료가 같은 조건의 로지스틱은 줄 순서만 섞어 계산 오차의 크기를 본다. 첫 번째는 3단계와 같은 순서다
            part = tr.sample(frac=1, random_state=repeat) if kind == "로지스틱" and fixed and repeat else tr
            with threadpool_limits(THREADS):
                m = fit(kind, part, va, cols, how, setting, repeat)
                out[kind] = prob(m, seen[on], cols).astype("float64")
                meta["thr"][kind] = thresholds(va, prob(m, va, cols), now)
                meta["thr_clean"][kind] = thresholds(seen["valid"], prob(m, seen["valid"], cols), info)
            meta[f"sec_{kind}"] = round(time.time() - at, 1)
            del part
        rule = RULES["압력 문턱"]
        meta["thr"]["압력 문턱"] = thresholds(va, va[rule].to_numpy(float), now)
        meta["thr_clean"]["압력 문턱"] = thresholds(seen["valid"], seen["valid"][rule].to_numpy(float), info)
        meta |= {"sec_build": round(built, 1), "plan": {k: p[k] for k in ("drop", "gone", "scatter", "put", "lost")}}
        tmp = part_file(work, name, level, repeat).with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=json.dumps(meta, ensure_ascii=False, default=lambda v: v.item()), **out)
        os.replace(tmp, part_file(work, name, level, repeat))
        print(name, level, repeat, {k: v for k, v in meta.items() if k.startswith("sec")}, "남은 메모리", round(free_gb(), 1), flush=True)


# ---- 성적표 ----

def draws(P, B=2000):
    """운전을 호기와 정지 여부 안에서 다시 뽑은 횟수(B x 운전). 모든 조건이 같은 뽑기를 쓴다."""
    g, W = np.random.default_rng(0), np.zeros((B, len(P)), "float32")
    for _, i in P.reset_index().groupby(["unit", "stopped"]).indices.items():
        W[:, i] = g.multinomial(len(i), np.full(len(i), 1 / len(i)), B)
    return np.vstack([np.ones((1, len(P)), "float32"), W])  # 첫 줄은 있는 그대로다


def weighted_ap(y, x, code, W):
    """다시 뽑은 횟수를 무게로 준 줄 PR-AUC. 점수가 같은 줄은 함께 센다."""
    o = np.argsort(-x, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(x[o])), len(x) - 1]
    y, code, out = y[o].astype("float32"), code[o], []
    for w in np.array_split(W, max(1, len(W) // 100)):
        w = w[:, code].astype(float)
        hit, all_ = (w * y).cumsum(1)[:, end], w.cumsum(1)[:, end]
        step = np.diff(hit, axis=1, prepend=0)
        out.append((step * np.divide(hit, all_, out=np.zeros_like(hit), where=all_ > 0)).sum(1) / hit[:, -1])
    return np.concatenate(out)


def measures(K, x, P, W):
    """한 묶음의 성적을 있는 그대로와 다시 뽑은 것 모두에서 낸다. 이름은 3단계 성적표의 것이다.
    risk_gap 은 실제 비율에서 예측 확률 평균을 뺀 값이라 크면 위험을 낮게 본 것이다."""
    runs = {r: i for i, r in enumerate(P.index)}
    keep = K.run_id.isin(runs).to_numpy()
    k, x = K[keep], x[keep]
    code, y = k.run_id.map(runs).to_numpy(), k[Y].to_numpy()
    per = lambda v: np.bincount(code, v, len(P))  # noqa: E731
    s = P.stopped.to_numpy()
    out = {"false_per_week": W @ P.false_alarms.to_numpy(float) / (W @ P.watch_h.to_numpy(float)) * 168}
    if s.any():
        out |= {"on_8_4": W @ (P.on_8_4 & s).to_numpy(float) / (W @ s.astype(float)), "pr_auc": weighted_ap(y, x, code, W)}
    if 0 <= x.min() and x.max() <= 1:
        n, pos = W @ per(np.ones(len(y))), W @ per(y)
        out |= {"predicted": W @ per(x) / n, "observed": pos / n, "risk_gap": (pos - W @ per(x)) / n}
        if s.any():
            out |= {"predicted_last8": W @ per(x * y) / pos}
    return out


def one_part(f, K, pressure, info, groups):
    z = np.load(f)
    m = json.loads(str(z["meta"]))
    rows, dist = [], {}
    for method in m["thr"]:
        x = pressure if method == "압력 문턱" else z[method]
        for where in ("thr", "thr_clean"):
            P = judge(K, x, {int(u): v for u, v in m[where][method].items()}, info)
            for (by, group), (pick, W) in groups.items():
                q = P.loc[pick]
                got = measures(K, x, q, W if where == "thr" and by in ("합계", "묶음") else W[:1])
                t = tally(q)
                rows.append({"condition": m["condition"], "level": m["level"], "repeat": m["repeat"], "method": method, "threshold_from": "훼손된 검증" if where == "thr" else "온전한 검증",
                             "by": by, "group": group, "unit": int(group[0]) if by == "호기" else 0, **t, "missed": round(t["n_stop"] * (1 - t["on_8_4"])) if t["n_stop"] else 0,
                             **{k: v[0] for k, v in got.items() if k not in t}})
                if where == "thr" and by in ("합계", "묶음"):
                    dist[method, group] = got
    return rows, dist, {**{k: m[k] for k in ("condition", "level", "repeat")}, **{k: v for k, v in m.items() if k.startswith("sec")}}, m


def tables(src, folder, models, work, out, on="test"):
    out.mkdir(parents=True, exist_ok=True)
    info = run_info(src, folder)
    K = pd.read_parquet(folder / "train_table.parquet", columns=["run_id", "unit", "split", "time_h", Y, RULES["압력 문턱"]], filters=[("split", "==", on)]).reset_index(drop=True)
    pressure, I = K[RULES["압력 문턱"]].to_numpy(float), info[info.split == on].sort_index()
    I["stopped"] = I.stop_h.notna()
    pick = {("합계", "4대"): I} | {("호기", f"{u}호기"): g for u, g in I.groupby("unit")} | {("묶음", b): g for b, g in I.groupby("block")}
    groups = {k: (g.index, draws(g)) for k, g in pick.items()}
    files = [part_file(work / on, *t) for t in tasks()]
    files = [f for f in files if f.exists()]
    done = Parallel(3)(delayed(one_part)(f, K, pressure, info, groups) for f in files)

    S = pd.DataFrame([r for rows, *_ in done for r in rows])
    S = pd.concat([S, *(S[S.condition == old].assign(condition=new) for new, old in SAME_AS.items())], ignore_index=True)
    S.to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
    meta = [m for *_, m in done]
    pd.DataFrame([{**{k: m[k] for k in ("condition", "level", "repeat")}, **a} for m in meta for a in m["amounts"]]).to_csv(out / "amounts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{**{k: m[k] for k in ("condition", "level", "repeat")}, "method": k, "unit": int(u), "threshold": v, "threshold_clean_valid": m["thr_clean"][k][u]}
                  for m in meta for k in m["thr"] for u, v in m["thr"][k].items()]).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    spots = []
    for m in meta:
        key, p = {k: m[k] for k in ("condition", "level", "repeat")}, m["plan"]
        spots += [{**key, "run_id": r, "what": "운전 전체 뺌"} for r in p["drop"]]
        spots += [{**key, "run_id": r, "what": "구간 지움", "start": a, "end": b, "stop_record_lost": r in p["lost"]} for r, a, b in p["gone"]]
        spots += [{**key, "run_id": r, "what": "구간 덮음", "start": a, "end": b, "stop_record_lost": r in p["lost"], "donor": d, "donor_start": s} for r, a, b, d, s in p["put"]]
        spots += [{**key, "run_id": r, "what": "흩어 지움", "samples": k} for r, k in p["scatter"].items()]
    pd.DataFrame(spots).to_parquet(out / "places.parquet", index=False)

    dist = {}
    for _, d, k, _ in done:
        for (method, group), got in d.items():
            for metric, v in got.items():
                dist.setdefault((k["condition"], k["level"], method, group, metric), {})[k["repeat"]] = v
    for (c, *k), v in list(dist.items()):
        for new, old in SAME_AS.items():
            if c == old:
                dist[(new, *k)] = v
    main, rows = {(a, v, b) for a, v, b in MAIN}, []
    for (c, v, method, group, metric), a in dist.items():
        if c == BASE:
            continue
        for other in (BASE, *AGAINST.get(c, ())):
            b = dist.get((other, 0. if other == BASE else v, method, group, metric))
            both = sorted(set(a) & set(b or {}))
            if not both:
                continue
            d = np.array([a[r] - b[r] for r in both])
            q = np.nanquantile(d.mean(0)[1:], [.025, .975, .005, .995])
            first = (c, v, other) in main and method == "로지스틱" and group == "4대"
            rows.append({"condition": c, "level": v, "against": other, "method": method, "group": group, "metric": metric, "repeats": len(both), "value": np.mean([a[r][0] for r in both]),
                         "against_value": np.mean([b[r][0] for r in both]), "difference": d[:, 0].mean(), "low": q[0], "high": q[1], "low99": q[2] if first else np.nan, "high99": q[3] if first else np.nan,
                         "main": first, "repeat_min": d[:, 0].min(), "repeat_max": d[:, 0].max(), "repeat_sd": d[:, 0].std(ddof=1) if len(both) > 1 else np.nan})
    pd.DataFrame(rows).to_csv(out / "differences.csv", index=False, encoding="utf-8-sig")
    print("조각", len(files), "/", len(tasks()), "| 성적", len(S), "| 차이", len(rows))


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[2:6]]
    if sys.argv[1] == "run":
        run(*paths, *(sys.argv[6:7] or ["test"]), *(int(x) for x in sys.argv[7:8]))
    else:
        tables(*paths, Path(sys.argv[6]), *sys.argv[7:8])
