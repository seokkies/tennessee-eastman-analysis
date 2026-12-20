"""정지 예측 모델과 단순 규칙을 견준다.
python train.py select <학습표 폴더> <출력 폴더>   설정과 문턱을 학습·검증 운전만으로 정한다
python train.py test <학습표 폴더> <출력 폴더>     정해 둔 것으로 시험 운전을 한 번 채점한다. 결과가 이미 있으면 멈춘다"""
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from table import FIRST, INPUTS, SENSOR_INPUTS, STEP

Y = "stop_within_8h"
EARLY, LATE = 8.0, 4.0  # 주 지표: 정지 8~4시간 전
BUDGET = 1.0            # 호기 한 대의 일주일당 헛경보
WEEK = 168.0
MERGE = 2               # 꺼진 줄이 2개(1시간)까지면 같은 경보로 잇는다
CORES = 4
STRICT = "이른 경보도 셈"  # 문턱을 정할 때 정지 8시간보다 일찍 울린 경보도 헛경보로 치는 판
UNSEEN = (1, 2, 13)     # 하나씩 빼고 시험할 외란
RULES = {"압력 문턱": "reactor_pressure_m30", "압력 기울기": None, "응축기 밸브": "separator_cooling_water_valve_m30"}
SETS = {"농도 포함": INPUTS, "농도 뺌": SENSOR_INPUTS}


# ---- 경보와 채점. 점수는 운전 x 시각 행렬이고 줄이 없는 칸은 NaN 이다 ----

def grid(ids, t, values):
    """줄 자료를 운전 x 30분 행렬로 편다. 행 이름은 운전 번호다."""
    runs, i = np.unique(np.asarray(ids), return_inverse=True)
    k = np.round((np.asarray(t) - FIRST) / STEP).astype(int)
    S = np.full((len(runs), 136), np.nan)
    S[i, k] = values
    return runs, S


def starts(on):
    """새 경보가 시작된 칸. 꺼졌다가 1시간 안에 다시 켜지면 이어진 경보다."""
    recent = np.zeros_like(on)
    for k in range(1, MERGE + 2):
        recent[:, k:] |= on[:, :-k]
    return on & ~recent


def alarm_rate(S, thr):
    """안 멈춘 운전의 일주일당 경보 횟수."""
    return starts(S >= thr).sum() / (np.isfinite(S).sum() * STEP / WEEK)


def pick_threshold(S):
    """높은 값부터 내려오며 예산을 처음 넘기 직전의 문턱. 늘 켜져 있어 횟수만 적은 낮은 문턱은 고르지 않는다."""
    best = np.inf
    for thr in np.unique(S[np.isfinite(S)])[::-1]:
        if alarm_rate(S, thr) > BUDGET:
            break
        best = thr
    return float(best)


def score_runs(S, runs, thr, info):
    """운전마다 한 줄로 경보 결과를 정리한다. thr 는 호기별 문턱, info 는 운전 번호로 찾는 표."""
    R = info.loc[runs]
    t = FIRST + STEP * np.arange(S.shape[1])
    on = S >= R.unit.map(thr).to_numpy()[:, None]
    new = starts(on)
    left = R.stop_h.to_numpy(float)[:, None] - t  # 안 멈춘 운전은 NaN 이라 아래 비교가 모두 거짓이다
    after = t >= R.onset_h.to_numpy()[:, None]
    win = (left >= LATE) & (left <= EARLY)
    last8 = (left > 0) & (left <= EARLY)
    lead = np.where(on & last8, left, -1).max(1)
    stopped = R.stop_h.notna().to_numpy()
    out = pd.DataFrame({
        "unit": R.unit, "block": R.block, "idv": R.idv, "cause": R.cause, "fault_factor": R.fault_factor, "stop_reason": R.stop_reason,
        "onset_h": R.onset_h, "stop_h": R.stop_h, "stopped": stopped,
        "feasible": (win & after).any(1),                       # 8~4시간 전 창 안에 사고 뒤의 줄이 하나라도 있다
        "on_8_4": (on & win).any(1), "new_8_4": (new & win).any(1),
        "on_8_4_after_onset": (on & win & after).any(1),
        "lead_h": np.where(lead >= 0, lead, np.nan),            # 정지 8시간 안에서 처음 켜져 있던 때부터 정지까지
        "early_before_onset": (new & (left > EARLY) & ~after).sum(1), "early_after_onset": (new & (left > EARLY) & after).sum(1),
        "on_before_onset": (on & ~after).any(1),
        "alarm_after_onset_h": np.where((on & after).any(1), t[(on & after).argmax(1)] - R.onset_h, np.nan),  # 사고 뒤 처음 켜져 있던 때
        "false_alarms": np.where(stopped, 0, new.sum(1)), "false_on_rows": np.where(stopped, 0, on.sum(1)),
        "watch_h": np.where(stopped, 0, np.isfinite(S).sum(1) * STEP)}, index=pd.Index(runs, name="run_id"))
    return out


def tally(P):
    s, f = P[P.stopped], P[P.stopped & P.feasible]
    weeks = P.watch_h.sum() / WEEK
    return {"n_stop": len(s), "on_8_4": s.on_8_4.mean(), "new_8_4": s.new_8_4.mean(), "n_feasible": len(f), "on_8_4_feasible": f.on_8_4_after_onset.mean(),
            "any_8h": s.lead_h.notna().mean(), "lead_median_h": s.lead_h.median(), "lead_p10_h": s.lead_h.quantile(.1),
            "onset_to_alarm_median_h": s.alarm_after_onset_h.median(), "alarm_to_stop_median_h": (s.stop_h - s.onset_h - s.alarm_after_onset_h).median(),
            "early_runs_before_onset": (s.early_before_onset > 0).sum(), "early_runs_after_onset": (s.early_after_onset > 0).sum(),
            "n_no_stop": (~P.stopped).sum(), "weeks": weeks, "false_per_week": P.false_alarms.sum() / weeks if weeks else np.nan,
            "false_time_share": P.false_on_rows.sum() * STEP / P.watch_h.sum() if weeks else np.nan}


# ---- 모델 ----

def weights(T, how):
    """'운전 같게'는 줄이 많은 운전이 더 세지 않도록 운전마다 무게 합을 같게 한다."""
    if how == "줄 같게":
        return np.ones(len(T))
    w = 1 / T.run_id.map(T.run_id.value_counts()).to_numpy(float)
    return w / w.mean()


def fit(kind, tr, va, cols, how, p, seed=0):
    X, w = tr[cols], weights(tr, how)
    if kind == "로지스틱":
        m = make_pipeline(StandardScaler(), LogisticRegression(alpha=p["alpha"], max_iter=3000))
        return m.fit(X, tr[Y], logisticregression__sample_weight=w)
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.04, num_leaves=p["num_leaves"], min_child_samples=200, subsample=.8, subsample_freq=1,
                           colsample_bytree=.4, reg_lambda=5, random_state=seed, n_jobs=CORES, verbose=-1, deterministic=True, force_row_wise=True)
    return m.fit(X, tr[Y], sample_weight=w, eval_X=va[cols], eval_y=va[Y], callbacks=[lgb.early_stopping(60, verbose=False)])


def prob(m, T, cols):
    return m.predict_proba(T[cols])[:, 1]


def rule_score(T, name, slope="s4"):
    """규칙의 점수. 클수록 위험하다."""
    return -T[f"pressure_hours_to_3000_{slope}"].to_numpy(float) if name == "압력 기울기" else T[RULES[name]].to_numpy(float)


def thresholds(T, score, info, pooled=False, strict=False):
    """검증 운전 가운데 안 멈춘 운전으로 호기별 문턱을 정한다. pooled 면 주어진 호기를 모두 합쳐 하나만 정한다.
    strict 면 멈춘 운전에서 정지 8시간보다 일찍 울린 경보도 헛경보로 세어 예산에 넣는다."""
    runs, S = grid(T.run_id, T.time_h, score)
    stop, unit = info.loc[runs].stop_h.to_numpy(float), info.loc[runs].unit.to_numpy()
    calm = np.isnan(stop)
    if strict:
        S[stop[:, None] - (FIRST + STEP * np.arange(S.shape[1])) <= EARLY] = np.nan
        calm[:] = True
    if pooled:
        return dict.fromkeys((1, 2, 3, 4), pick_threshold(S[calm]))
    return {int(u): pick_threshold(S[calm & (unit == u)]) for u in np.unique(unit)}


def judge(T, score, thr, info):
    runs, S = grid(T.run_id, T.time_h, score)
    return score_runs(S, runs, thr, info)


def boot(a, b, groups=None, B=4000, seed=0):
    """같은 운전에서 a 와 b 의 차이. 운전을 호기 안에서 다시 뽑아 95% 구간을 낸다."""
    g, d = np.random.default_rng(seed), np.asarray(a, float) - np.asarray(b, float)
    groups = np.zeros(len(d)) if groups is None else np.asarray(groups)
    total = sum(d[i][g.integers(0, len(i), (B, len(i)))].sum(1) for i in (np.flatnonzero(groups == u) for u in np.unique(groups)))
    return d.mean(), *np.quantile(total / len(d), [.025, .975])


def has(info, n):
    """외란 n 이 들어간 운전."""
    return info.idv.str.split().map(lambda v: any(x.split(":")[0] == str(n) for x in v))


def load(folder, splits):
    info = pd.read_csv(folder / "split.csv", encoding="utf-8-sig", keep_default_na=False, na_values={c: [""] for c in ("stop_h", "fault_factor", "off_spec_h")}).set_index("run_id")
    T = pd.read_parquet(folder / "train_table.parquet", filters=[("split", "in", list(splits))])
    return T, info


def leak_check(T, scores, info):
    """사고 전 줄만 보고도 멈출 운전을 알아맞히거나 시각을 따라 점수가 움직이면 새는 값이 있다는 뜻이다."""
    on, stop = T.run_id.map(info.onset_h), T.run_id.map(info.stop_h)
    before, rows = (T.time_h < on) & ~(stop - T.time_h <= EARLY), []
    for k, x in scores.items():
        x = pd.Series(x, index=T.index)
        m = x[before].groupby(T.run_id).mean()
        y = info.stop_h[m.index].notna()
        per = [roc_auc_score(y[g.index], g) for _, g in m.groupby(info.unit[m.index])]
        calm = T.run_id.map(info.block) == "정상"
        rows.append({"method": k, "runs": len(m), "stopped": y.sum(), "auc_before_onset_unit_mean": np.mean(per), **{f"auc_unit{u}": a for u, a in zip((1, 2, 3, 4), per)},
                     **{f"normal_mean_{a}_{b}h": x[calm & T.time_h.between(a, b, inclusive="left")].mean() for a, b in ((4, 8), (8, 24), (24, 44), (44, 65))}})
    print(pd.DataFrame(rows).round(4).to_string())
    return pd.DataFrame(rows)


# ---- 1단계: 설정과 문턱 ----

def select(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    T, info = load(folder, ["train", "valid"])
    tr, va = T[T.split == "train"].reset_index(drop=True), T[T.split == "valid"].reset_index(drop=True)
    plans = [(k, s, w, p) for k, ps in (("LightGBM", [{"num_leaves": 15}, {"num_leaves": 31}]), ("로지스틱", [{"alpha": 30.0}, {"alpha": 1.0}, {"alpha": .03}]))
             for s in SETS for w in ("줄 같게", "운전 같게") for p in ps]
    logit = [x for x in plans if x[0] == "로지스틱"]
    models = {i: fit(k, tr, va, SETS[s], w, p) for i, (k, s, w, p) in enumerate(plans) if k == "LightGBM"}
    models |= dict(zip((plans.index(x) for x in logit), Parallel(CORES)(delayed(fit)(k, tr, None, SETS[s], w, p) for k, s, w, p in logit)))
    rows, kept = [], {}
    for i, (k, s, w, p) in enumerate(plans):
        score = prob(models[i], va, SETS[s])
        thr = thresholds(va, score, info)
        P = judge(va, score, thr, info)
        rows.append({"model": k, "inputs": s, "weight": w, **p, "trees": getattr(models[i], "best_iteration_", None),
                     "valid_pr_auc": average_precision_score(va[Y], score), **tally(P)})
        kept[i] = P, thr
    tune = pd.DataFrame(rows)
    tune.to_csv(out / "tuning.csv", index=False, encoding="utf-8-sig")
    print(tune[["model", "inputs", "weight", "num_leaves", "alpha", "trees", "valid_pr_auc", "on_8_4", "new_8_4", "false_per_week"]].round(3).to_string())

    # 종류마다 검증 PR-AUC 가 가장 높은 설정. 두 종류의 주 지표 차이 구간이 0 을 넘지 못하면 로지스틱을 쓴다
    best = {k: int(tune[tune.model == k].valid_pr_auc.idxmax()) for k in ("LightGBM", "로지스틱")}
    a, b = (kept[best[k]][0].query("stopped") for k in ("LightGBM", "로지스틱"))
    diff = boot(a.on_8_4, b.on_8_4, a.unit)
    print("검증 주 지표 LightGBM - 로지스틱", np.round(diff, 3))
    C = {"main_model": "LightGBM" if diff[1] > 0 else "로지스틱", "valid_diff": diff, "plans": {k: plans[i] for k, i in best.items()}, "fits": {}, "rules": {}}
    C["fits"]["기본"] = {k: (models[i], kept[i][1]) for k, i in best.items()}

    slope_ap = {s: average_precision_score(va[Y], rule_score(va, "압력 기울기", s)) for s in ("s1", "s4")}
    C["slope"] = max(slope_ap, key=slope_ap.get)
    print("기울기 창 검증 PR-AUC", slope_ap)
    n = tr[tr.run_id.map(info.block) == "정상"]
    C["fixed"] = {"압력 문턱": n.groupby("unit").reactor_pressure_m30.max().astype(float).to_dict(), "압력 기울기": dict.fromkeys((1, 2, 3, 4), -EARLY), "응축기 밸브": dict.fromkeys((1, 2, 3, 4), 95.0)}
    C["rules"]["기본"] = {r: thresholds(va, rule_score(va, r, C["slope"]), info) for r in RULES}
    vs = {k: prob(m, va, SETS[C["plans"][k][1]]) for k, (m, _) in C["fits"]["기본"].items()} | {r: rule_score(va, r, C["slope"]) for r in RULES}
    C["strict"] = {k: thresholds(va, x, info, strict=True) for k, x in vs.items()}
    leak_check(va, vs, info).to_csv(out / "leak_check.csv", index=False, encoding="utf-8-sig")

    jobs = {}
    for d in UNSEEN:
        gone = set(info.index[has(info, d)])
        jobs[f"외란 {d} 빼고"] = (tr[~tr.run_id.isin(gone)], va[~va.run_id.isin(gone)], False)
    for u in (1, 2, 3, 4):
        jobs[f"{u}호기만"] = (tr[tr.unit == u], va[va.unit == u], False)
        jobs[f"{u}호기 빼고"] = (tr[tr.unit != u], va[va.unit != u], True)
    lr = C["plans"]["로지스틱"]
    logits = dict(zip(jobs, Parallel(CORES)(delayed(fit)("로지스틱", a, None, SETS[lr[1]], lr[2], lr[3]) for a, _, _ in jobs.values())))
    for name, (a, v, pooled) in jobs.items():
        C["fits"][name] = {}
        for k in ("LightGBM", "로지스틱"):
            _, s, w, p = C["plans"][k]
            m = logits[name] if k == "로지스틱" else fit(k, a, v, SETS[s], w, p)
            C["fits"][name][k] = (m, thresholds(v, prob(m, v, SETS[s]), info, pooled))
            if pooled:  # 처음 보는 호기라도 안 멈춘 운전 기록은 있다고 보고 그 호기로 다시 잡은 문턱
                own = va[va.unit == int(name[0])]
                C["fits"][name + ", 문턱은 그 호기"] = C["fits"].get(name + ", 문턱은 그 호기", {}) | {k: (m, thresholds(own, prob(m, own, SETS[s]), info))}
        C["rules"][name] = {r: thresholds(v, rule_score(v, r, C["slope"]), info, pooled) for r in RULES}
    joblib.dump(C, out / "models.joblib", compress=3)
    pd.DataFrame([{"fit": f, "method": k, "unit": u, "threshold": x} for f, g in C["fits"].items() for k, (_, th) in g.items() for u, x in th.items()]
                 + [{"fit": f, "method": k, "unit": u, "threshold": x} for f, g in {**C["rules"], "고정값": C["fixed"], STRICT: C["strict"]}.items() for k, th in g.items() for u, x in th.items()]
                 ).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    print("쓸 모델", C["main_model"], C["plans"])

    # 나누기를 바꿔도 같은지. 학습·검증 운전만 다시 학습/검증/채점으로 나누고 정한 설정을 그대로 쓴다
    dev, rows = info[info.split != "test"], []
    for seed in range(10):
        g = np.random.default_rng(100 + seed)
        part = pd.Series("", index=dev.index)
        for _, i in dev.fillna({"fault_factor": 0}).groupby(["unit", "block", "idv", "cause", "fault_factor"]).groups.items():
            k = g.permutation(np.asarray(i))
            q = np.linspace(0, 1, len(k), endpoint=False) + g.uniform(0, 1 / len(k))
            part[k] = np.select([q < .6, q < .8], ["a", "b"], "c")
        w = T.run_id.map(part)
        a, b, c = (T[w == x] for x in "abc")
        pair = {r: (rule_score(b, r, C["slope"]), rule_score(c, r, C["slope"])) for r in RULES}
        for k in ("LightGBM", "로지스틱"):
            _, s, how, p = C["plans"][k]
            m = fit(k, a, b, SETS[s], how, p, seed)
            pair[k] = prob(m, b, SETS[s]), prob(m, c, SETS[s])
        rows += [{"seed": seed, "method": k, "threshold": STRICT if strict else "기본", "pr_auc": average_precision_score(c[Y], y),
                  **tally(judge(c, y, thresholds(b, x, info, strict=strict), info))} for k, (x, y) in pair.items() for strict in (False, True)]
    L = pd.DataFrame(rows)
    L.to_csv(out / "resplit.csv", index=False, encoding="utf-8-sig")
    print(L.groupby(["threshold", "method"])[["pr_auc", "on_8_4", "new_8_4", "false_per_week"]].agg(["min", "median", "max"]).round(3).to_string())


# ---- 2단계: 시험 ----

def by_group(P, name):
    main = P.unit != 2
    G = {("합계", "4대"): P, ("합계", "2호기 뺌"): P[main]}
    G |= {("호기", f"{u}호기"): g for u, g in P.groupby("unit")} | {("묶음", b): g for b, g in P.groupby("block")}
    G |= {("호기x묶음", f"{u}호기 {b}"): g for (u, b), g in P.groupby(["unit", "block"])}
    G |= {("정지 이유", r): g for r, g in P[P.stopped].groupby("stop_reason")}
    return [{"method": name, "by": k, "group": v, **tally(g)} for (k, v), g in G.items()]


def test(folder, out):
    if (out / "scores.csv").exists():
        sys.exit("시험 결과가 이미 있다. 시험 운전은 한 번만 잰다")
    C = joblib.load(out / "models.joblib")
    T, info = load(folder, ["test"])
    T = T.reset_index(drop=True)
    col = {k: SETS[C["plans"][k][1]] for k in C["plans"]}
    S = {k: prob(m, T, col[k]) for k, (m, _) in C["fits"]["기본"].items()}
    thr = {k: th for k, (_, th) in C["fits"]["기본"].items()} | C["rules"]["기본"]
    S |= {r: rule_score(T, r, C["slope"]) for r in RULES}
    for r in RULES:
        S[r + " 고정"], thr[r + " 고정"] = S[r], C["fixed"][r]
    for k, th in C["strict"].items():
        S[f"{k}, {STRICT}"], thr[f"{k}, {STRICT}"] = S[k], th
    P = {k: judge(T, S[k], thr[k], info) for k in S}
    pd.DataFrame([x for k, p in P.items() for x in by_group(p, k)]).to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
    pd.concat({k: p for k, p in P.items()}, names=["method"]).reset_index().to_csv(out / "test_runs.csv", index=False, encoding="utf-8-sig")
    rows = T[["run_id", "unit", "time_h", Y, "hours_to_stop"]].assign(**{k: S[k] for k in (*C["plans"], *RULES)})
    rows.to_parquet(out / "test_rows.parquet", index=False)

    ap = [{"method": k, "unit": u, "rows": len(g), "positive": g[Y].mean(), "pr_auc": average_precision_score(g[Y], g[k]), "roc_auc": roc_auc_score(g[Y], g[k])}
          for k in (*C["plans"], *RULES) for u, g in [("4대", rows), ("2호기 뺌", rows[rows.unit != 2]), *rows.groupby("unit")]]
    pd.DataFrame(ap).to_csv(out / "row_scores.csv", index=False, encoding="utf-8-sig")

    def compare(where, A, B, name_a, name_b):
        s, calm = A.stopped, ~A.stopped
        r = {"where": where, "a": name_a, "b": name_b, "n_stop": int(s.sum()), "n_no_stop": int(calm.sum())}
        for c in ("on_8_4", "new_8_4"):
            r[c], r[c + "_lo"], r[c + "_hi"] = boot(A.loc[s, c], B.loc[s, c], A.unit[s])
        w = WEEK / A.watch_h[calm].mean()
        r["false_per_week"], r["false_lo"], r["false_hi"] = (x * w for x in boot(A.loc[calm, "false_alarms"], B.loc[calm, "false_alarms"], A.unit[calm]))
        return r

    D = [compare("기본", P[a], P[b], a, b) for a in C["plans"] for b in (*RULES, *(r + " 고정" for r in RULES))]
    D.append(compare("기본", P["LightGBM"], P["로지스틱"], "LightGBM", "로지스틱"))
    D += [compare(STRICT, P[f"{a}, {STRICT}"], P[f"{b}, {STRICT}"], a, b) for a in C["plans"] for b in (*RULES, "로지스틱") if a != b]
    E = []
    for f, g in C["fits"].items():
        if f == "기본":
            continue
        pick = T.run_id.isin(info.index[has(info, int(f.split()[1]))]) if f.startswith("외란") else T.unit == int(f[0])
        t = T[pick]
        Q = {k: judge(t, prob(m, t, col[k]), th, info) for k, (m, th) in g.items()}
        Q |= {k + " (기본 학습)": P[k].loc[q.index] for k, q in list(Q.items())}
        if f in C["rules"]:
            Q |= {r: judge(t, rule_score(t, r, C["slope"]), th, info) for r, th in C["rules"][f].items()}
        E += [{"fit": f, "method": k, **tally(q)} for k, q in Q.items()]
        for k in C["plans"]:
            D += [compare(f, Q[k], Q[b], k, b) for b in (k + " (기본 학습)", *RULES) if b in Q]
    pd.DataFrame(D).to_csv(out / "differences.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(E).to_csv(out / "other_fits.csv", index=False, encoding="utf-8-sig")

    A = []  # 위험한 줄부터 일정 비율만 경보로 낼 때
    for k in (*C["plans"], *RULES):
        for u, g in [("4대", rows), *rows.groupby("unit")]:
            for q in (.01, .03, .05, .1):
                hit = g.loc[g[k].rank(ascending=False, method="first") <= round(len(g) * q)]
                stops = g.loc[g.hours_to_stop.between(LATE, EARLY), "run_id"].unique()
                got = hit.loc[hit.hours_to_stop.between(LATE, EARLY), "run_id"].nunique()
                A.append({"method": k, "unit": u, "alarm_share": q, "precision": hit[Y].mean(), "row_recall": hit[Y].sum() / g[Y].sum(),
                          "n_stop": len(stops), "caught_8_4": got, "missed": len(stops) - got})
    pd.DataFrame(A).to_csv(out / "alarm_share.csv", index=False, encoding="utf-8-sig")

    cal = [{"method": k, "bin": str(b), "rows": len(g), "predicted": g[k].mean(), "observed": g[Y].mean()}
           for k in C["plans"] for b, g in rows.groupby(pd.cut(rows[k], [0, .01, .05, .1, .2, .4, .6, .8, 1], include_lowest=True), observed=True)]
    pd.DataFrame(cal).to_csv(out / "calibration.csv", index=False, encoding="utf-8-sig")
    m = C["fits"]["기본"]["LightGBM"][0]
    pd.DataFrame({"input": col["LightGBM"], "gain": m.booster_.feature_importance("gain")}).sort_values("gain", ascending=False).to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
