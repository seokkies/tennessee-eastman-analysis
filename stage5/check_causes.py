"""원인 찾기 시험.

python check_causes.py <추가 데이터 폴더> <본 데이터 폴더> <출력 폴더>   (causes.py fit 을 먼저 돌린다)

학습 이력만 읽는다. 채점 결과(ranks.csv)가 있으면 그 개수도 맞춘다."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import causes as c


def main(src, main_, out):
    s = pd.read_csv(src / "summary.csv")
    q = s[s.block == "원인 찾기"]
    parts = c.split(q)
    size = parts.groupby([parts.part, parts.cause == c.NONE]).size()
    assert len(q) == 1728 and len(parts) == 288 and parts.history.is_unique
    assert size["채점"].tolist() == [144, 32] and size["학습"].tolist() == [96, 16]
    cell = parts.groupby(["unit", "cause", "cause_level", "part"]).size().unstack()
    assert all((r["채점"], r["학습"]) == ((8, 4) if k[1] == c.NONE else (3, 2)) for k, r in cell.iterrows())
    assert parts.equals(c.split(q.sample(frac=1, random_state=0))) and parts.equals(pd.read_csv(out / "split.csv"))
    runs = q.merge(parts[["history", "part"]], on="history")
    assert (runs.groupby("history").size() == 6).all() and (runs.groupby("history")[["part", "unit", "cause", "cause_level"]].nunique() == 1).all().all()
    print("이력 288개, 채점 144+32, 학습 96+16, 갈라진 이력 없음")

    base_seeds, trace = pd.read_csv(main_ / "summary.csv").seed, pd.read_csv(c.TRACES, encoding="utf-8-sig")
    assert q.seed.is_unique and not set(q.seed) & (set(base_seeds) | set(trace.seed) | set(s[s.block != "원인 찾기"].seed))
    print("시드: 원인 찾기 1,728개가 모두 다르고 본 데이터·흔적 표와 겹치지 않음")

    banned = ("time", "unit", "seed", "run", "block", "idv", "cause", "level_", "loss", "fault", "onset", "stop", "history", "_set", "_actual", "cost", "inlet")
    assert not [v for v in c.SENSORS if any(b in v for b in banned)] and not set(c.WATCH) - set(c.SENSORS) and not set(c.INLET) & set(c.SENSORS)
    f = joblib.load(out / "method.joblib")
    g = np.random.default_rng(0)
    for i in q[q.history.isin(parts.history[parts.part == "학습"])].run_id.iloc[[0, 301, 671]]:
        with np.load(src / "runs" / f"{i}.npz") as z:
            d, cols = z["data"].copy(), list(z["cols"])
        before = c.run_features(d, cols, f["base"][1]["limits"])
        hide = [j for j, v in enumerate(cols) if v not in c.SENSORS + c.INLET]
        d[:, hide] = g.normal(size=(len(d), len(hide)))
        after = c.run_features(d, cols, f["base"][1]["limits"])
        assert hide and all(np.array_equal(before[k], after[k]) for k in before)
    print("입력", len(c.SENSORS), "개에 금지 열 없음, 나머지 열을 잡음으로 바꿔도 특징이 같음")

    a = np.full(7200, 0.25)
    assert c.loss_start(a) is None
    a[3000:3150] = 0  # 잠깐 0 이었다가 돌아온 것은 상실이 아니다
    assert c.loss_start(a) is None
    a[5000:] = 0
    assert abs(c.loss_start(a) - 5000) <= 10
    assert all(h["loss_wrong"] == 0 for h in f["train"])
    print("A 상실 찾기: 예시 셋, 학습 이력 672회에서 틀린 운전 없음")

    x = np.zeros((30, 1))
    x[2:6], x[10:15], x[20:27] = 9, 9, 9  # 4표본은 경보가 아니다
    n, hours = c.count_alarms(x, np.array([-1]), np.array([1]))
    assert n[0] == 2 and np.isclose(hours[0], (1 + 3) / c.HOUR)
    S = np.array([[3, 3, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [5, 4, 3, 2, 1, 0]], float)
    y = np.array([c.CAUSES[0], c.CAUSES[5], c.CAUSES[3]])
    assert np.allclose(c.credit(S, y, 1), [0.5, 1 / 6, 0]) and np.allclose(c.credit(S, y, 3), [1, 0.5, 0])
    assert c.threshold(np.arange(1, 101)) == 95
    print("경보 세기, 동점 채점, 문턱 예시 통과")

    # 정답을 섞으면 우연(1순위 1/6, 3순위 1/2)으로 떨어져야 한다
    H = [h for h in f["train"] if h["cause"] != c.NONE]
    y, pick = c.labels(H), f["pick"]
    fixed = {"증상": c.by_symptom(H, pick["증상"])[0], "특성표": c.by_table(H, pick["특성표"])[0]}
    got = {m: [] for m in (*fixed, "분류 모델")}
    for k in range(200):
        z = g.permutation(y)
        for m, S in fixed.items():
            got[m].append((c.credit(S, z, 1).mean(), c.credit(S, z, 3).mean()))
        if k < 20:
            none = [h for h in f["train"] if h["cause"] == c.NONE]
            mixed = [h | {"cause": v} for h, v in zip(H, z)] + none
            S = c.cv_model(mixed, *pick["분류 모델"], seed=k)[0][:len(H)]
            got["분류 모델"].append((c.credit(S, z, 1).mean(), c.credit(S, z, 3).mean()))
    for m, v in got.items():
        one, three = np.mean(v, axis=0)
        print(f"정답 섞기 {m}: 1순위 {one:.3f}, 3순위 {three:.3f} ({len(v)}번)")
        assert abs(one - 1 / 6) < 0.04 and abs(three - 1 / 2) < 0.05

    # 채점 표 만들기를 학습 이력으로 끝까지 돌려 본다
    R = c.rows_of(f["train"], c.rank_all(f["train"], f), f["cut"])
    scores, units, conf, diff = c.score_tables(R)
    assert len(R) == 112 * R.method.nunique()
    for _, r in scores[scores.subset == "전체"].iterrows():
        t = R[(R.method == r.method) & (R.cause != c.NONE)]
        assert np.isclose(r.top1, t.top1_credit.mean()) and r.top1_lo <= r.top1 <= r.top1_hi and r.top1 <= r.top3 and r.found <= r.top1
        assert np.isclose(r.false_named, R[(R.method == r.method) & (R.cause == c.NONE)].named.mean())
    by_unit = units.groupby("method").apply(lambda t: (t.top1 * t.cause_histories).sum() / t.cause_histories.sum())
    whole = scores[scores.subset == "전체"].set_index("method").top1
    assert np.allclose(by_unit.loc[whole.index], whole)
    assert np.allclose(conf[[*c.CAUSES, c.NONE]].sum(axis=1), conf.histories)
    print("채점 표: 따로 센 값과 같고 호기별 합이 전체와 맞음")

    if (out / "ranks.csv").exists():
        R = pd.read_csv(out / "ranks.csv")
        assert set(R.history) == set(parts.history[parts.part == "채점"]) and (R.groupby("method").history.nunique() == 176).all()
        assert (R.drop_duplicates("history").cause == c.NONE).sum() == 32
        print("채점 결과: 144+32 이력, 학습 이력 없음")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
