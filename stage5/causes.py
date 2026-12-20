"""되풀이되는 이상의 원인을 이력(운전 6회)마다 순위로 매기고 채점한다.

python causes.py fit     <추가 데이터 폴더> <본 데이터 폴더> <출력 폴더>   학습 이력만 읽어 방법과 문턱을 굳힌다
python causes.py score   <추가 데이터 폴더> <본 데이터 폴더> <출력 폴더>   채점 이력을 읽어 성적을 낸다. 한 번만 돈다
python causes.py resplit <추가 데이터 폴더> <본 데이터 폴더> <출력 폴더>   나누기를 바꿔 흔들림을 본다. 굳힌 방법은 그대로다

두 폴더에는 runs/ 와 summary.csv 가 있어야 한다."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRACES = Path(__file__).resolve().parent.parent / "stage1" / "tables" / "cause_traces.csv"
WORKERS = 3
SPLIT_SEED = 20261220
CAUSES = ["반응기 열전달 저하", "응축기 열전달 저하", "높은 냉각수 온도", "반응기 냉각수 밸브 고착", "원료 조성 변동", "경보마다 퍼지 80%"]
NONE = "없음"
TRAIT = {2: CAUSES[0], 3: CAUSES[2], 4: CAUSES[1]}  # 호기의 타고난 특성과 같은 원인
HOUR = 100  # 1시간 표본 수(36초 간격)
SETTLED, ALARM_N = 8, 5  # 경보를 세기 시작하는 시각(h), 잇달아 벗어나야 하는 표본 수
BUDGET = 0.05  # 원인 없는 이력에서 원인을 짚어도 되는 비율
BOOT = 10_000

P, T, RCW, CCW, PURGE = "reactor_pressure", "reactor_temperature", "reactor_cooling_water_valve", "separator_cooling_water_valve", "purge_valve"
# 1단계 흔적 표와 같은 이름, 같은 차례
TRACE = {"반응기 냉각수 밸브 평균": (RCW, "mean"), "응축기 냉각수 밸브 평균": (CCW, "mean"), "퍼지 밸브 평균": (PURGE, "mean"),
         "반응기 온도 표준편차": (T, "std"), "반응기 압력 표준편차": (P, "std"), "반응기 압력 최대": (P, "max"),
         "반응기 냉각수 밸브 표준편차": (RCW, "std"), "퍼지 밸브 표준편차": (PURGE, "std")}

FEED = [f"reactor_feed_{c}_concentration" for c in "ABCDEF"]
SENSORS = [  # 방법이 볼 수 있는 열. 나머지 열은 읽지 않는다
    "feed_A_flow", "feed_D_flow", "feed_E_flow", "feed_AC_flow", "recycle_flow", "reactor_feed_flow", P, "reactor_level", T, "purge_flow",
    "separator_temperature", "separator_level", "separator_pressure", "separator_underflow", "stripper_level", "stripper_pressure",
    "stripper_underflow", "stripper_temperature", "stripper_steam_flow", "compressor_work", "reactor_cooling_water_outlet_temperature_meas",
    "condenser_cooling_water_outlet_temperature", *FEED, *[f"purge_{c}_concentration" for c in "ABCDEFGH"],
    "d_feed_valve", "e_feed_valve", "a_feed_valve", "ac_feed_valve", "compressor_recycle_valve", PURGE, "separator_underflow_valve",
    "stripper_underflow_valve", "stripper_steam_valve", RCW, CCW]
INLET = ["reactor_cooling_water_inlet_temperature", "condenser_cooling_water_inlet_temperature"]  # 참고로 돌리는 모델 하나만 본다

# 경보가 난 계기 → 먼저 열어 볼 설비. 반응기 쪽 경보는 두 원인을 가르지 못해 동점이다
SUSPECT = {**dict.fromkeys([P, T, "reactor_level"], [CAUSES[0], CAUSES[3]]),
           **dict.fromkeys(["separator_temperature", "separator_level", "separator_pressure"], [CAUSES[1]]),
           **dict.fromkeys(["reactor_cooling_water_outlet_temperature_meas", "condenser_cooling_water_outlet_temperature"], [CAUSES[2]]),
           **dict.fromkeys(["feed_D_flow", "feed_E_flow", "feed_AC_flow", *FEED], [CAUSES[4]]),
           "purge_flow": [CAUSES[5]]}
WATCH = list(SUSPECT)

SYMPTOM = [(what, runs) for runs in ("6회", "상실 없는 3회") for what in ("횟수", "시간")]
TABLE = ["그대로", "로그"]
WITH_INLET, ALARMS = "표준 계기·밸브 + 입구 온도", "경보량"  # 참고 모델 둘의 입력
MODEL = [(kind, inputs) for inputs in ("특성표와 같은 16개", "표준 계기·밸브") for kind in ("로지스틱 0.01", "로지스틱 0.1", "로지스틱 1", "랜덤 포레스트")]


# ---- 운전 한 번 ---------------------------------------------------------------
def loss_start(a):
    """A 원료 유량이 그 운전 8~24시간 평균의 10% 아래로 내려가 기록 끝까지 2시간 넘게 머문 첫 표본. 없으면 None.

    원료 조성이 흔들리면 유량이 잠깐 0까지 갔다가 돌아오므로 떨어진 것만으로는 가르지 못한다."""
    m = np.convolve(a, np.ones(10) / 10, "valid")
    high = np.flatnonzero(m >= a[8 * HOUR:24 * HOUR].mean() / 10)
    start = max(int(high[-1]) + 1, 24 * HOUR)
    return start if len(m) - start > 2 * HOUR else None


def count_alarms(x, lo, hi):
    """벗어난 값이 5표본 잇달면 경보. 계기마다 (울린 횟수, 켜져 있던 시간 h)."""
    out = np.vstack([np.zeros(x.shape[1], bool), (x < lo) | (x > hi)])
    c = np.cumsum(out, axis=0)
    on = np.zeros_like(out)
    on[ALARM_N:] = c[ALARM_N:] - c[:-ALARM_N] == ALARM_N
    return (on[1:] & ~on[:-1]).sum(0), on.sum(0) / HOUR


def run_features(d, cols, limits=None):
    """기록 배열 하나 → 특징. 조건·원인·시드는 받지 않는다."""
    at = {c: i for i, c in enumerate(cols)}
    start = loss_start(d[:, at["feed_A_flow"]].astype(float))
    a, b = (24 * HOUR, 48 * HOUR) if start is None else (start, start + 7 * HOUR)
    w = {v: d[a:b, at[v]].astype(float) for v in SENSORS + INLET}
    watched = d[SETTLED * HOUR:, [at[v] for v in WATCH]]
    f = {"loss": start is not None, "start": start, "n": len(w[P]), "trace": np.array([getattr(np, how)(w[v]) for v, how in TRACE.values()]),
         "wide": np.array([g(w[v]) for g in (np.mean, np.std) for v in SENSORS + INLET]), "lo": watched.min(0), "hi": watched.max(0)}
    if limits is not None:
        f["count"], f["hours"] = count_alarms(watched, *limits)
    return f


def read(job):
    path, limits = job
    with np.load(path) as z:
        return run_features(z["data"], list(z["cols"]), limits)


def read_all(jobs):
    with Pool(WORKERS) as p:
        return p.map(read, jobs, chunksize=8)


# ---- 호기별 정상과 이력 ---------------------------------------------------------
def center(runs):
    """정상 운전 묶음의 평균과 표준편차. 움직이지 않는 값은 0 으로 나누지 않게 1 로 둔다."""
    out = {}
    for k in ("trace", "wide"):
        x = np.array([r[k] for r in runs])
        sd = x.std(0, ddof=1)
        out[k] = x.mean(0), np.where(sd > 1e-9 * np.maximum(1, abs(x.mean(0))), sd, np.inf)
    return out


def limits_of(runs):
    return np.min([r["lo"] for r in runs], axis=0), np.max([r["hi"] for r in runs], axis=0)


def history(runs, calm, lossy):
    """운전 6회를 한 줄로. 상실이 없는 운전과 있는 운전은 각자의 정상과 견준 뒤 따로 평균한다."""
    assert len(runs) == 6 and 0 < sum(r["loss"] for r in runs) < 6
    h = {k: np.concatenate([np.mean([(r[k] - ref[k][0]) / ref[k][1] for r in runs if r["loss"] == loss], axis=0)
                            for loss, ref in ((False, calm), (True, lossy))]) for k in ("trace", "wide")}
    for what, k in (("횟수", "count"), ("시간", "hours")):
        h[what, "6회"] = np.sum([r[k] for r in runs], axis=0)
        h[what, "상실 없는 3회"] = np.sum([r[k] for r in runs if not r["loss"]], axis=0)
    return h


def main_runs(main):
    """본 데이터에서 호기별 정상 운전과 A 상실 1.0 운전."""
    s = pd.read_csv(main / "summary.csv")
    pick = {u: (s[(s.block == "정상") & (s.unit == u)].run_id.tolist(), s[(s.block == "A 상실") & (s.idv == "6:1.0") & (s.unit == u)].run_id.tolist()) for u in (1, 2, 3, 4)}
    ids = [i for pair in pick.values() for part in pair for i in part]
    got = dict(zip(ids, read_all([(main / "runs" / f"{i}.npz", None) for i in ids])))
    assert not any(got[i]["loss"] for c, _ in pick.values() for i in c) and all(got[i]["loss"] for _, b in pick.values() for i in b)
    return pick, got


def baselines(main):
    """호기별 기준, 그리고 원인 없는 가짜 이력(정상 3 + A 상실 3). 가짜 이력의 기준은 자기 6회를 뺀 나머지로 잡는다."""
    pick, got = main_runs(main)
    base, fake, jobs, keys = {}, [], [], []
    for u, (calm, lossy) in pick.items():
        base[u] = dict(calm=center([got[i] for i in calm]), lossy=center([got[i] for i in lossy]), limits=limits_of([got[i] for i in calm]))
        for k in range(min(len(calm), len(lossy)) // 3):
            mine = calm[3 * k:3 * k + 3], lossy[3 * k:3 * k + 3]
            rest = [[got[i] for i in part if i not in own] for part, own in zip(pick[u], mine)]
            lim = limits_of(rest[0])
            jobs += [(main / "runs" / f"{i}.npz", lim) for part in mine for i in part]
            keys.append((u, center(rest[0]), center(rest[1])))
    runs = read_all(jobs)
    for n, (u, calm, lossy) in enumerate(keys):
        fake.append(history(runs[6 * n:6 * n + 6], calm, lossy) | {"unit": u, "cause": NONE, "level": 0, "history": f"fake{n + 1:02d}"})
    return base, fake


def split(s):
    """칸(호기×원인×세기)마다 이력을 섞어 5개 중 3개, 원인 없음은 12개 중 8개를 채점용으로."""
    h = s.drop_duplicates("history")[["history", "unit", "cause", "cause_level"]].sort_values("history")
    g = np.random.default_rng(SPLIT_SEED)
    test = set()
    for (_, cause, _), c in h.groupby(["unit", "cause", "cause_level"]):
        test |= set(g.permutation(c.history.to_numpy())[:8 if cause == NONE else 3])
    return h.assign(part=np.where(h.history.isin(test), "채점", "학습")).reset_index(drop=True)


def load_histories(src, want, base):
    """이력마다 한 줄. 정답은 특징을 다 만든 뒤에 붙인다."""
    s = pd.read_csv(src / "summary.csv")
    s = s[(s.block == "원인 찾기") & s.history.isin(want)].sort_values(["history", "run_id"])
    runs = dict(zip(s.run_id, read_all([(src / "runs" / f"{i}.npz", base[u]["limits"]) for i, u in zip(s.run_id, s.unit)])))
    out = []
    for (h, u), g in s.groupby(["history", "unit"]):
        six = [runs[i] for i in g.run_id]
        row = history(six, base[u]["calm"], base[u]["lossy"])
        row["trace_unit1"] = history(six, base[1]["calm"], base[1]["lossy"])["trace"]
        row["loss_wrong"] = int((np.array([r["loss"] for r in six]) != g.loss.astype(bool)).sum())  # 유량으로 찾은 상실이 기록과 다른 운전 수
        row["shortest"] = min(r["n"] for r in six if r["loss"])
        out.append(row | {"history": h, "unit": u, "cause": g.cause.iloc[0], "level": int(g.cause_level.iloc[0])})
    return out


# ---- 세 방법 ------------------------------------------------------------------
def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def by_symptom(H, variant):
    """원인마다 그 설비를 가리키는 계기의 경보량 중 가장 큰 값."""
    x = np.array([h[variant] for h in H], float)
    S = np.column_stack([x[:, [i for i, v in enumerate(WATCH) if c in SUSPECT[v]]].max(1) for c in CAUSES])
    return S, S.max(1)


def signatures():
    """흔적 표(1호기)에서 같은 시드의 정상을 뺀 원인별·세기별 16개 값."""
    t = pd.read_csv(TRACES, encoding="utf-8-sig")
    t = t[t.cooling == "냉각 흔들림"]
    normal = t[t.cause == "정상"].set_index(["a_loss", "seed"])[list(TRACE)]
    sig = {}
    for (c, lv), g in t[t.cause != "정상"].groupby(["cause", "level"]):
        sig[c, lv] = np.concatenate([np.mean([r[list(TRACE)].to_numpy(float) - normal.loc[(loss, r.seed)].to_numpy() for _, r in g[g.a_loss == loss].iterrows()], axis=0) for loss in (0, 1)])
    assert len(sig) == 12
    return sig


def by_table(H, variant, key="trace"):
    """벗어남과 흔적의 방향(코사인). 세기 둘 중 가까운 쪽."""
    f = signed_log if variant == "로그" else lambda x: x
    z, sig = np.array([h[key] for h in H]), signatures()
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    S = np.column_stack([np.max([unit(f(z)) @ unit(f(sig[c, lv])) for lv in (1, 2)], axis=0) for c in CAUSES])
    return S, np.abs(z).max(1)


def model_inputs(H, inputs):
    if inputs == "특성표와 같은 16개":
        x = np.array([h["trace"] for h in H])
    elif inputs == ALARMS:
        x = np.array([np.concatenate([h[v] for v in SYMPTOM]) for h in H], float)
    else:
        x = np.array([h["wide"] for h in H])
        names = SENSORS + INLET
        inlet = np.array([v in INLET for v in names * 4])
        x = x if inputs == WITH_INLET else x[:, ~inlet]
    return signed_log(x)


def new_model(kind):
    if kind == "랜덤 포레스트":
        return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=WORKERS)
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / float(kind.split()[1]), class_weight="balanced", max_iter=5000))


def by_model(model, H, inputs):
    p = model.predict_proba(model_inputs(H, inputs))
    at = list(model.classes_)
    return p[:, [at.index(c) for c in CAUSES]], 1 - p[:, at.index(NONE)]


def cv_model(H, kind, inputs, seed=0):
    """이력을 다섯으로 나눈 교차검증 점수. 한 줄이 이력 하나라 운전이 갈라지지 않는다."""
    y = np.array([h["cause"] for h in H])
    S, e = np.zeros((len(H), len(CAUSES))), np.zeros(len(H))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y):
        m = new_model(kind).fit(model_inputs([H[i] for i in a], inputs), y[a])
        S[b], e[b] = by_model(m, [H[i] for i in b], inputs)
    return S, e


# ---- 채점 ---------------------------------------------------------------------
def credit(S, y, k):
    """정답이 k순위 안에 든 정도. 동점은 무작위로 세웠을 때의 확률이다."""
    s = S[np.arange(len(y)), [CAUSES.index(c) for c in y]][:, None]
    return np.clip((k - (S > s).sum(1)) / (S == s).sum(1), 0, 1)


def shares(S):
    """1순위로 답한 원인. 동점이면 똑같이 나눈다."""
    top = S == S.max(1, keepdims=True)
    return top / top.sum(1, keepdims=True)


def threshold(e):
    """원인 없는 이력에서 이보다 큰 근거가 예산 이하가 되는 가장 작은 값. 이 값보다 커야 원인을 짚는다."""
    e = np.sort(e)
    return e[int(np.ceil(len(e) * (1 - BUDGET))) - 1]


def labels(H):
    return np.array([h["cause"] for h in H])


def choose(H, fake, model_seeds=3):
    """학습 이력만으로 방법마다 후보 하나와 문턱을 정한다."""
    real = [h for h in H if h["cause"] != NONE]
    none = [h for h in H if h["cause"] == NONE] + fake
    y, rows, best = labels(real), [], {}

    def note(method, variant, top1, top3):
        rows.append(dict(method=method, variant=variant if isinstance(variant, str) else " / ".join(variant), top1=top1, top3=top3, histories=len(real)))
        if method not in best or top1 > best[method][1] + 1e-12:
            best[method] = variant, top1

    for v in SYMPTOM:
        S, _ = by_symptom(real, v)
        note("증상", v, credit(S, y, 1).mean(), credit(S, y, 3).mean())
    for v in TABLE:
        S, _ = by_table(real, v)
        note("특성표", v, credit(S, y, 1).mean(), credit(S, y, 3).mean())
    all_, is_real = real + none, np.arange(len(real) + len(none)) < len(real)
    for v in MODEL:
        S = [cv_model(all_, *v, seed=s)[0][is_real] for s in range(model_seeds)]
        note("분류 모델", v, np.mean([credit(x, y, 1).mean() for x in S]), np.mean([credit(x, y, 3).mean() for x in S]))
    pick = {m: v for m, (v, _) in best.items()}
    return pick, pd.DataFrame(rows)


def freeze(H, fake, pick):
    """고른 방법의 문턱과 학습한 모델."""
    none = [h for h in H if h["cause"] == NONE] + fake
    all_ = H + fake
    is_none = labels(all_) == NONE
    kind, inputs = pick["분류 모델"]
    fitted = {i: new_model(kind).fit(model_inputs(all_, i), labels(all_)) for i in (inputs, WITH_INLET, ALARMS)}
    cut = {"증상": threshold(by_symptom(none, pick["증상"])[1]), "특성표": threshold(by_table(none, pick["특성표"])[1]),
           "분류 모델": threshold(cv_model(all_, kind, inputs)[1][is_none]),
           "분류 모델 + 입구 온도계": threshold(cv_model(all_, kind, WITH_INLET)[1][is_none]),
           "경보량 학습": threshold(cv_model(all_, kind, ALARMS)[1][is_none])}
    cut["특성표(1호기 기준)"] = cut["특성표"]
    return dict(pick=pick, cut=cut, models=fitted, kind=kind, inputs=inputs)


def rank_all(H, f):
    """굳힌 방법으로 매긴 점수와 근거."""
    return {"증상": by_symptom(H, f["pick"]["증상"]), "특성표": by_table(H, f["pick"]["특성표"]),
            "분류 모델": by_model(f["models"][f["inputs"]], H, f["inputs"]),
            "특성표(1호기 기준)": by_table(H, f["pick"]["특성표"], "trace_unit1"),
            "분류 모델 + 입구 온도계": by_model(f["models"][WITH_INLET], H, WITH_INLET),
            "경보량 학습": by_model(f["models"][ALARMS], H, ALARMS)}


def rows_of(H, scores, cut):
    """이력과 방법마다 한 줄."""
    out, y = [], labels(H)
    has = y != NONE
    for m, (S, e) in scores.items():
        t1, t3 = np.full(len(H), np.nan), np.full(len(H), np.nan)
        t1[has], t3[has] = credit(S[has], y[has], 1), credit(S[has], y[has], 3)
        share, named = shares(S), e > cut[m]
        for i, h in enumerate(H):
            order = np.argsort(-S[i], kind="stable")
            top = [c for c, w in zip(CAUSES, share[i]) if w]
            trait = TRAIT.get(h["unit"])
            out.append(dict(history=h["history"], unit=h["unit"], cause=h["cause"], level=h["level"], method=m, top1_credit=t1[i], top3_credit=t3[i],
                            evidence=e[i], cut=cut[m], named=bool(named[i]), answer="/".join(top) if named[i] else NONE,
                            found_credit=t1[i] * named[i], trait_share=share[i][CAUSES.index(trait)] * named[i] if trait and not has[i] else np.nan,
                            ranking=" > ".join(CAUSES[j] for j in order), **{f"점수 {c}": S[i, j] for j, c in enumerate(CAUSES)}))
    return pd.DataFrame(out)


def resample(cells, g):
    """칸 안에서 이력을 다시 뽑은 행 번호(BOOT × 이력 수)."""
    return np.concatenate([np.asarray(c)[g.integers(len(c), size=(BOOT, len(c)))] for c in cells], axis=1)


def interval(x, pick):
    return np.quantile(x[pick].mean(1), [0.025, 0.975])


def wilson(k, n):
    z = norm.ppf(0.975)
    mid, half = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return mid - half, mid + half


def score_tables(R):
    """방법별 성적, 호기별, 헷갈린 표, 방법 차이."""
    wide = R.pivot(index="history", columns="method")
    info = R.drop_duplicates("history").set_index("history").loc[wide.index]
    info = info.reset_index()
    methods = list(dict.fromkeys(R.method))
    g = np.random.default_rng(0)
    real, none = info[info.cause != NONE], info[info.cause == NONE]

    def lines(sub, name):
        rows = []
        r, n = sub[sub.cause != NONE], sub[sub.cause == NONE]
        pr = resample([c.index.to_numpy() for _, c in r.groupby(["unit", "cause", "level"])], g) if len(r) else None
        for m in methods:
            row = dict(subset=name, method=m, cause_histories=len(r), none_histories=len(n))
            if len(r):
                for k, col in (("top1", "top1_credit"), ("top3", "top3_credit"), ("found", "found_credit")):
                    x = wide[col][m].to_numpy(float)
                    row |= {k: x[r.index].mean(), f"{k}_lo": interval(x, pr)[0], f"{k}_hi": interval(x, pr)[1]}
                row["missed"] = 1 - wide["named"][m].to_numpy(bool)[r.index].mean()  # 원인이 있는데 '없음'
            if len(n):
                k = wide["named"][m].to_numpy(bool)[n.index].sum()
                row |= dict(false_named=k / len(n), false_lo=wilson(k, len(n))[0], false_hi=wilson(k, len(n))[1],
                            false_trait=np.nansum(wide["trait_share"][m].to_numpy(float)[n.index]))
            rows.append(row)
        return rows

    scores = pd.DataFrame(lines(info, "전체") + [x for lv in (1, 2) for x in lines(real[real.level == lv], f"세기 {lv}")]
                          + [x for c in CAUSES for x in lines(real[real.cause == c], c)])
    units = pd.DataFrame([x for u in (1, 2, 3, 4) for x in lines(info[info.unit == u], f"{u}호기")])

    conf = []
    for m, q in R.groupby("method", sort=False):
        for (c,), t in q.groupby(["cause"]):
            S = t[[f"점수 {x}" for x in CAUSES]].to_numpy()
            for rule, w in (("순위만", np.ones(len(t), bool)), ("없음 허용", t.named.to_numpy(bool))):
                if c == NONE and rule == "순위만":
                    continue
                conf.append(dict(method=m, rule=rule, cause=c, histories=len(t), **dict(zip(CAUSES, (shares(S) * w[:, None]).sum(0))), **{NONE: int((~w).sum())}))

    cells = [c.index.to_numpy() for _, c in real.groupby(["unit", "cause", "level"])]
    pr, diff = resample(cells, g), []
    for a, b, role in (("특성표", "증상", "주 비교"), ("분류 모델", "특성표", "참고"), ("분류 모델", "증상", "참고"),
                       ("특성표(1호기 기준)", "특성표", "참고"), ("분류 모델 + 입구 온도계", "분류 모델", "참고"), ("특성표", "경보량 학습", "참고")):
        for k, col in (("1순위", "top1_credit"), ("3순위", "top3_credit")):
            x = wide[col][a].to_numpy(float) - wide[col][b].to_numpy(float)
            lo, hi = interval(x, pr)
            diff.append(dict(a=a, b=b, measure=k, role=role if k == "1순위" else "참고", diff=x[real.index].mean(), lo=lo, hi=hi,
                             a_better=int((x[real.index] > 0).sum()), b_better=int((x[real.index] < 0).sum()), histories=len(real)))
    return scores, units, pd.DataFrame(conf), pd.DataFrame(diff)


def save(d, path):
    d.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    step, src, main, out = sys.argv[1], *map(Path, sys.argv[2:5])
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "method.joblib"
    parts = split(pd.read_csv(src / "summary.csv").query("block == '원인 찾기'"))
    if step == "fit":
        assert not (out / "ranks.csv").exists(), "이미 채점했다. 방법을 다시 굳히지 않는다"
        base, fake = baselines(main)
        H = load_histories(src, set(parts.history[parts.part == "학습"]), base)
        pick, tuning = choose(H, fake)
        f = freeze(H, fake, pick)
        joblib.dump(f | {"base": base, "fake": fake, "train": H}, frozen)
        save(parts, out / "split.csv")
        save(tuning, out / "tuning.csv")
        print(tuning.round(3).to_string(), pick, {k: round(float(v), 3) for k, v in f["cut"].items()}, f"가짜 이력 {len(fake)}", sep="\n")
        print("상실 뒤 구간이 가장 짧은 운전", min(h["shortest"] for h in H) / HOUR, "시간, 상실을 잘못 찾은 운전", sum(h["loss_wrong"] for h in H))
    elif step == "score":
        assert not (out / "ranks.csv").exists(), "채점은 한 번만 한다"
        f = joblib.load(frozen)
        H = load_histories(src, set(parts.history[parts.part == "채점"]), f["base"])
        R = rows_of(H, rank_all(H, f), f["cut"])
        save(R, out / "ranks.csv")
        joblib.dump(H, out / "scored.joblib")
        for d, name in zip(score_tables(R), ("scores", "units", "confusion", "differences")):
            save(d, out / f"{name}.csv")
        print((out / "scores.csv").read_text(encoding="utf-8-sig"))
        print("상실을 잘못 찾은 운전", sum(h["loss_wrong"] for h in H))
    elif step == "resplit":
        f, H = joblib.load(frozen), joblib.load(out / "scored.joblib")
        everyone = {h["history"]: h for h in f["train"] + H}
        rows = []
        for s in range(30):
            g = np.random.default_rng(s)
            test = {h for _, c in parts.groupby(["unit", "cause", "cause_level"]) for h in g.permutation(c.history.to_numpy())[:8 if c.cause.iloc[0] == NONE else 3]}
            train, hold = [h for k, h in everyone.items() if k not in test], [h for k, h in everyone.items() if k in test]
            fs = freeze(train, f["fake"], f["pick"])
            q = rows_of(hold, rank_all(hold, fs), fs["cut"])
            for m, t in q.groupby("method", sort=False):
                a = t[t.cause != NONE]
                rows.append(dict(split=s, method=m, top1=a.top1_credit.mean(), top3=a.top3_credit.mean(), found=a.found_credit.mean(), false_named=t[t.cause == NONE].named.mean()))
        save(pd.DataFrame(rows), out / "resplit.csv")
        print(pd.DataFrame(rows).groupby("method", sort=False)[["top1", "top3", "found", "false_named"]].describe().T.round(3).to_string())
    else:
        raise SystemExit(__doc__)
