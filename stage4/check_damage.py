"""기록 훼손 실험과 흔적 찾기를 확인한다.
python check_damage.py <본 데이터> <학습표> <정지 예측 결과> <작업 폴더> <출력 폴더>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import damage as D
import traces as T
from damage import INPUTS, LEVELS, VARS, Y

src, folder, models, work, out = map(Path, sys.argv[1:6])
D.LEVEL_FILE[0] = folder / "baseline.csv"
info = D.run_info(src, folder)
K, X = D.base_table(folder)
fails = []


def check(what, ok, note=""):
    print("통과" if ok else "실패", what, note, flush=True)
    if not ok:
        fails.append(what)


def same(a, b):
    return len(a[0]) == len(b[0]) and (a[0].to_numpy() == b[0].to_numpy()).all() and np.array_equal(a[1], b[1])


# ---- 훼손이 없으면 학습표와 같은가 ----
some = [g.index[i] for _, g in info[info.split != "test"].groupby("block") for i in (0, len(g) // 2, -1)]
p = D.plan(D.BASE, 0, 0, info)
t0 = D.build({**p, "scatter": dict.fromkeys(some, 0)}, src, info, K, X)
use = (K.split != "test").to_numpy()
check("지운 것이 없을 때 원자료에서 다시 만든 줄과 평소 값이 학습표와 같다", same(t0, (K[use].reset_index(drop=True), X[use])), f"다시 만든 운전 {len(some)}")

# ---- 시험 운전, 지운 양, 라벨 ----
real_read, junk = D.read, {}


def dirty_read(s, run):
    """지우거나 덮을 자리에 엉뚱한 값을 넣어 준다. 그 값이 특징에 남으면 결과가 달라진다."""
    t, d = real_read(s, run)
    d = d.copy()
    for a, b in junk.get(run, []):
        d[a:b] = 1e6
    return t, d


A, swapped, untouched, labels_ok, no_leak, hit_ok = {}, {}, True, True, True, True
test_before = X[~use].copy()
for level in (LEVELS if "--all" in sys.argv else (.1, .5)):
    for name in D.DAMAGE:
        p = D.plan(name, level, 0, info)
        runs = {*p["drop"], *p["lost"], *p["scatter"], *(r for r, *_ in p["gone"]), *(r for r, *_ in p["put"]), *(x[3] for x in p["put"])}
        untouched &= not (info.split[list(runs)] == "test").any()
        hit_ok &= all(info.split[a] == info.split[x[3]] and info.unit[a] == info.unit[x[3]] and info.block[x[3]] == "정상" and a != x[3] for a, x in ((x[0], x) for x in p["put"]))
        key, new, now, usual, cut = D.build(p, src, info, K, X)
        untouched &= not (key.split == "test").any() and not (now.split == "test").any()
        A[name, level] = pd.DataFrame(D.amounts(p, info, key, cut, K)).set_index("split")
        left = now.stop_h[key.run_id].to_numpy() - key.time_h.to_numpy()
        labels_ok &= ((left > 0) | np.isnan(left)).all() and (key[Y].to_numpy() == np.where(left <= 8, 1, 0)).all() and not key[Y][key.run_id.isin(p["lost"])].any()
        if level == .5 and (p["gone"] or p["put"]):
            junk = {}
            donors = {x[3] for x in p["put"]}  # 다른 운전에 값을 내준 운전은 원래 값이 쓰이는 것이 맞아 뺀다
            for r, a, b, *_ in p["gone"] + p["put"]:
                if r not in donors:
                    junk.setdefault(r, []).append((a, b))
            swapped[name] = len(junk)
            D.read = dirty_read
            no_leak &= same((key, new), D.build(p, src, info, K, X))
            D.read, junk = real_read, {}
check("시험 운전은 훼손 계획에도 학습·검증표에도 없다", untouched and np.array_equal(test_before, X[~use]))
check("라벨은 남은 정지 기록만으로 정해졌고 기록이 사라진 운전에는 정지 라벨이 없다", labels_ok)
check("지우거나 덮은 자리의 원래 값을 바꿔도 학습표가 같다 (50%)", no_leak and min(swapped.values()) > 10, f"값을 바꾼 운전 {list(swapped.values())}")
check("덮은 값은 같은 나눔·같은 호기의 다른 정상 운전에서 왔다", hit_ok)
eq = lambda a, b, cols: all((A[a, v][cols].to_numpy() == A[b, v][cols].to_numpy()).all() for v in (.1, .5))  # noqa: E731
check("난수 결측은 짝이 되는 삭제와 같은 표본 수를 지웠다", all((A[a, v].scattered_samples == A[b, v][c]).all() for v in (.1, .5) for a, b, c in ((D.MISS_T, D.TAIL, "span_samples"), (D.MISS_W, D.WHOLE, "dropped_samples"))))
check("무작위 구간은 짝이 되는 삭제와 구간 수·길이 합이 같다", eq(D.GAP_T, D.TAIL, ["spans", "span_samples"]) and all((A[D.GAP_W, v].span_samples == A[D.WHOLE, v].dropped_samples).all() for v in (.1, .5)))
check("정상 구간 덮기는 덮어쓰기와 구간 수·길이 합이 같고 정지 기록을 잃지 않는다", eq(D.OVER_C, D.OVER_ALL, ["spans", "span_samples"]) and all(A[D.OVER_C, v].stop_records_lost.sum() == 0 for v in (.1, .5)))
check("정지 수를 맞춘 자료에는 세 훼손과 같은 수의 정지가 남았다", all(eq(D.MATCH, c, ["stops_left"]) for c in (D.TAIL, D.TAIL_ALL, D.WHOLE, D.OVER_ALL)))
lens = lambda n: sorted(b - a for _, a, b, *_ in (lambda p: p["gone"] + p["put"])(D.plan(n, .5, 1, info)))  # noqa: E731
check("구간 하나하나의 길이도 같다", lens(D.TAIL) == lens(D.GAP_T) == lens(D.OVER_C) == lens(D.OVER_ALL))
a, b = (D.build(D.plan(n, .5, 0, info), src, info, K, X)[:2] for n in (D.OVER, D.TAIL_ALL))
both = a[0].merge(b[0].assign(at=range(len(b[0]))), how="left", on=["run_id", "time_h", Y])
miss = both["at"].isna().to_numpy()
check("덮어쓴 운전에서 끝 8시간을 빼면 삭제 뒤 끝까지 쓴 표와 같다 (경계에 걸린 줄 몇 개는 빼고)", miss.sum() + len(b[0]) - (~miss).sum() <= 3 and np.array_equal(a[1][~miss], b[1][both["at"][~miss].astype(int)]), f"한쪽에만 있는 줄 {miss.sum() + len(b[0]) - (~miss).sum()} / {len(b[0]):,}")
b = [D.build({**D.plan(D.WHOLE, .5, 0, info)}, src, info, K, X), D.build({**D.plan(D.TAIL, .5, 0, info), "drop": D.plan(D.WHOLE, .5, 0, info)["drop"], "gone": []}, src, info, K, X)]
check("짧은 기록을 빼는 읽기는 사고 운전 전체 삭제와 같다", same(*b))

few = info[info.split != "test"].groupby(["split", "block", "unit"]).head(1).index
I2 = info[info.index.isin(few) | (info.split == "test")]
K2 = K.run_id.isin(few).to_numpy()
cuts = {n: D.build(D.plan(n, 1., 0, I2), src, I2, K[K2].reset_index(drop=True), X[K2])[4] for n in D.GRID}
check("무작위 제거는 이상치 제거와 같은 수의 점을 지웠다", all(cuts[f"{m}분 이상치 제거"]["removed"] == cuts[f"{m}분 같은 수 무작위 제거"]["removed"] > 0 for m in (3, 15)), str({k: v["removed"] for k, v in cuts.items()}))

# ---- 채우기와 성적 계산 ----
x = np.array([[1.], [2], [3], [4]], "float32")
check("빈 곳은 앞 값으로 채우고 맨 앞만 처음 남은 값을 쓴다", D.hold(x, np.array([[1], [0], [1], [1]], bool)).ravel().tolist() == [2, 2, 2, 2])
g = np.random.default_rng(0)
y, s, code, W = g.random(3000) < .2, g.random(3000).round(2), g.integers(0, 40, 3000), g.integers(0, 4, (3, 40)).astype("float32")
check("무게를 준 PR-AUC 가 scikit-learn 과 같다", np.allclose(D.weighted_ap(y, s, code, W), [average_precision_score(y, s, sample_weight=w[code]) for w in W], atol=1e-9))

# ---- 훼손 0% 와 3단계 시험 성적 ----
z, R = np.load(D.part_file(work / "test", D.BASE, 0., 0)), pd.read_parquet(models / "test_rows.parquet")
order = K[K.split == "test"].reset_index(drop=True)
check("시험 줄의 순서와 라벨이 3단계와 같다", (order.run_id == R.run_id).all() and (order.time_h == R.time_h).all() and (order[Y] == R[Y]).all())
for m in D.MODELS:
    check(f"훼손 0% 의 시험 줄 점수가 3단계와 같다: {m}", np.abs(z[m] - R[m]).max() < 1e-5, f"최대 차이 {np.abs(z[m] - R[m]).max():.1e}")
S = pd.read_csv(out / "scores.csv", encoding="utf-8-sig")
base = S[(S.condition == D.BASE) & (S.repeat == 0) & (S.threshold_from == "훼손된 검증")].set_index(["method", "by", "group"])
old = pd.read_csv(models / "scores.csv", encoding="utf-8-sig").set_index(["method", "by", "group"])
cols = [c for c in old.columns if c in base.columns]
both = base.index.intersection(old.index)
gap = np.abs(base.loc[both, cols].astype(float) - old.loc[both, cols].astype(float))
check("훼손 0% 의 성적표가 3단계 시험 성적과 같다", len(both) >= 24 and gap.max().max() < 1e-9 and (base.loc[both, cols].isna() == old.loc[both, cols].isna()).all().all(), f"{len(both)}줄 x {len(cols)}칸")
rows = pd.read_csv(models / "row_scores.csv", encoding="utf-8-sig").set_index(["method", "unit"]).pr_auc
check("훼손 0% 의 줄 PR-AUC 가 3단계와 같다", all(abs(base.pr_auc[m, "합계", "4대"] - rows[m, "4대"]) < 1e-6 for m in (*D.MODELS, "압력 문턱")))
check("성적표에 빠진 조건이 없다", len(S.drop_duplicates(["condition", "level", "repeat"])) == len(D.tasks()) + len(D.SAME_AS) * len(LEVELS) * D.REPEATS)

# ---- 흔적 찾기 ----
I = info[info.split != "test"]
ref = T.usual(src, I)
seen, truth = T.gap_cases("valid", 0, src, I[(I.split != "valid") | (I.block == "정상") | I.index.isin(I.index[I.split == "valid"][::8])])
check("공백 관측물에는 앞뒤 값과 호기만 있다", all(set(o) == {"unit", "before", "after"} for o in seen) and all(o["before"].shape == o["after"].shape == (100, 40) for o in seen))
stop = [t for t in truth if t["kind"] == "삭제"]
check("공백의 길이는 종류와 상관없이 같다", len({t["gap_end"] - t["gap_start"] for t in truth}) == 1 and len(stop) > 5)
saved = pd.read_csv(out / "gap_cases.csv", encoding="utf-8-sig")
check("흔적 찾기는 시험 운전을 쓰지 않았다", not saved.run_id.isin(info.index[info.split == "test"]).any() and not pd.read_csv(out / "cover_cases.csv", encoding="utf-8-sig").run_id.isin(info.index[info.split == "test"]).any())
g = np.random.default_rng(1)
run = next(r for r in I.index[(I.split == "valid") & I.stop_h.notna()])
pool = I.index[(I.split == "valid") & (I.block == "정상") & (I.unit == I.unit[run])][:2]
arch = {r: ({x.tobytes() for x in D.read(src, r)[1]}, *T.spectra(D.read(src, r)[1])) for r in pool}
o, t = T.cover_case(run, "그대로 복사", src, I, ref, g)
a = T.cover_scores(o, ref, arch)
check("덮어쓰기 관측물에 덮은 자리와 원본 운전이 없다", set(o) == {"unit", "values", "skip"} and o["skip"] == [run], f"이음매 {t['seam']}, 찾은 자리 {a['seam_jump_at']}")
d, (v, F, sq) = D.read(src, pool[0])[1], arch[pool[0]]
probe = {"unit": I.unit[run], "values": d[1234:1234 + 301], "skip": []}
check("자료에서 오려 낸 조각은 같은 잡음으로 찾는다", T.cover_scores(probe, ref, {pool[0]: (v, F, sq)})["noise_match"] > .999)
print("실패", len(fails), fails)
sys.exit(bool(fails))
