"""averted.py 확인. python check_averted.py <본 실행 묶음> <추가 묶음> <학습표> <정지 예측 결과> <작업 폴더> [출력 폴더]
작업 폴더에는 'averted.py run ... test' 가 남긴 점수가 있어야 한다."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import averted as A
from train import Y

first, more, folder, models, work = map(Path, sys.argv[1:6])
fails = []


def check(name, ok):
    print("통과" if ok else "실패", name, flush=True)
    if not ok:
        fails.append(name)


info, cuts, T, cut = A.load(more, folder, work)
seeds = pd.concat([pd.read_csv(d / "summary.csv", encoding="utf-8-sig") for d in (first, more)]).query("block != '개입'").set_index("run_id")
info["seed"] = seeds.seed.reindex(info.index)
plans = joblib.load(models / "models.joblib")["plans"]
test, parts = T[T.split == "test"].reset_index(drop=True), {t: A.part_file(work / "test", *t) for t in A.tasks()}

# 시드
check(f"기본 운전 {len(info):,}회의 시드는 모두 다르다", info.seed.notna().all() and info.seed.is_unique)
check("감산 운전의 호기·시드·이상 시각이 바탕 운전과 같다", all((cuts[c].to_numpy() == info.loc[cuts.base, c].to_numpy()).all() for c in ("unit", "seed", "onset_h")))
check("같은 시드의 감산 운전이 한 구분에만 있다", (cuts.groupby("seed").split.nunique() == 1).all())
check("감산 시드마다 감산 시점이 네 가지다", (cuts.groupby("base").delay.agg(sorted).map(tuple) == A.DELAYS).all())
kept = {}
for dose in A.DOSES:
    for condition in A.CONDITIONS:
        for r in range(A.REPEATS):
            B = A.training(T, cut, cuts, info, dose, condition, r)
            runs = B[["run_id", "base", "split"]].drop_duplicates()
            kept[dose, condition, r] = runs
            check(f"{dose} {condition} {r}: 시험 시드가 없고 시드마다 운전이 하나다", not runs.base.map(info.split).eq("test").any() and runs.base.is_unique and (runs.base.map(info.split) == runs.split).all())
    for r in range(A.REPEATS):
        a, b, c, d = (kept[dose, k, r] for k in A.CONDITIONS)
        check(f"{dose} {r}: 감산 자료와 대응 없는 자료의 시드 차례가 같고, 뺀 자료는 감산 시드만 빠졌다",
              a.base.tolist() == b.base.tolist() == c.base.tolist() and d.base.tolist() == [x for x in a.base if x not in set(cuts.base)])
        check(f"{dose} {r}: 감산 시드는 모두 감산 운전이고 나머지는 기본 운전이다", (b.run_id.str.startswith("c") == b.base.isin(cuts.base)).all())
gone = kept["모두 대응", A.NO_LOG, 0]
check("모두 대응 자료에 대응하지 않은 A 원료 상실이 없다", not A.has(info.loc[gone.run_id[~gone.run_id.str.startswith("c")]], A.A_LOSS).any())

# 조작 기록과 정답
check("기본 운전에는 조작 기록이 없다", (T[A.RECORD] == 0).all().all())
move = cut.run_id.map(cuts.move_start_h)
check("기록은 감산을 시작한 뒤에만 켜지고 지난 시간과 같다", ((cut.cut_on == 1) == (cut.time_h > move)).all() and np.allclose(cut.cut_hours, (cut.time_h - move).clip(lower=0), atol=1e-4))
saved = cut.run_id.map(cuts.stop_h).isna()
check("안 멈춘 감산 운전의 학습 정답은 모두 0이다", (cut.loc[saved, Y] == 0).all() and cut.loc[~saved, Y].sum() > 0)
same = cut.merge(T, left_on=["base", "time_h"], right_on=["run_id", "time_h"], suffixes=("", "_b"))
same = same[same.time_h < same.run_id.map(cuts.move_start_h)]
check(f"감산 전 {len(same):,}줄의 입력이 같은 시드의 기본 운전과 같다", np.allclose(same[A.INPUTS], same[[f"{c}_b" for c in A.INPUTS]], rtol=1e-5, atol=1e-4))
hidden = A.would_stop(cut, cuts)
now = cut[hidden].merge(T, left_on=["base", "time_h"], right_on=["run_id", "time_h"], suffixes=("", "_b"))
check("감산으로 가려진 줄은 기록 정답이 0, 같은 시드·시각의 대응 없는 정답이 1이다", hidden.sum() == len(now) and (now[Y] == 0).all() and (now[f"{Y}_b"] == 1).all())

# 감산 짝이 있는 시드를 대응 없이 돌린 운전
raw = pd.read_parquet(folder / "train_table.parquet", columns=["run_id", "time_h", Y]).merge(info[["split"]], left_on="run_id", right_index=True)
raw = raw[raw.split == "test"].reset_index(drop=True)
check("채점하는 줄은 학습표의 시험 줄 그대로이고 감산 운전이 없다", raw.run_id.tolist() == test.run_id.tolist() and (raw[Y] == test[Y]).all() and not test.run_id.str.startswith("c").any())
left = test.run_id.map(info.stop_h) - test.time_h
check("채점 정답은 대응하지 않은 운전의 정지 시각에서 나왔다", ((left > 0) & (left <= 8) == (test[Y] == 1)).all())

# 남긴 점수
check("계산할 것이 모두 끝났다", all(f.exists() for f in parts.values()))
cols = {t: np.load(f)["cols"].tolist() for t, f in parts.items() if f.exists()}
check("조작 기록을 뺀 모델의 입력에 조작 열이 없다", not any(set(A.RECORD) & set(c) or any("cut" in x for x in c) for t, c in cols.items() if t[2] != A.LOG))
check("기록을 넣은 모델은 조작 열 둘만 더 쓴다", all(c == cols[(*t[:2], A.NO_LOG, *t[3:])] + A.RECORD for t, c in cols.items() if t[2] == A.LOG))
check("유량을 뺀 모델의 입력에 유량 계기가 없다", not any(x.startswith(tuple(f"{v}_" for v in A.FLOWS)) for t, c in cols.items() if t[1] == "유량 뺌" for x in c))
check("기록을 뺀 모델은 감산 기록을 지워도 점수가 같다", all(np.array_equal(z["cut"], z["cut_unlogged"]) for z in (np.load(f) for t, f in parts.items() if f.exists() and t[2] != A.LOG)))

# stage3 과 같은지
old = pd.read_parquet(models / "test_rows.parquet")
cut_off = pd.read_csv(models / "thresholds.csv", encoding="utf-8-sig").query("fit == '기본'")
score = pd.read_csv(models / "scores.csv", encoding="utf-8-sig").query("by == '합계' and group == '4대'").set_index("method")
for kind in A.MODELS:
    z = np.load(parts["일부 대응", "전체 입력", A.NONE, kind, 0])
    meta = {int(u): v for u, v in json.loads(str(z["meta"]))["thr"].items()}
    gap = np.abs(z["base"] - old[kind]).max()
    check(f"감산을 안 넣으면 {kind} 시험 줄 점수가 stage3 과 같다 (가장 큰 차이 {gap:.1e})", old.run_id.tolist() == test.run_id.tolist() and gap < 1e-5)
    want = cut_off[cut_off.method == kind].set_index("unit").threshold
    check(f"감산을 안 넣으면 {kind} 문턱이 stage3 과 같다", np.allclose([meta[u] for u in want.index], want, atol=1e-5))
    got = A.tally(A.judge(test, z["base"], meta, info))
    both = [c for c in got if c in score.columns]
    check(f"감산을 안 넣으면 {kind} 시험 성적 {len(both)}칸이 stage3 과 같다", np.allclose([float(got[c]) for c in both], score.loc[kind, both].astype(float), rtol=1e-3, equal_nan=True))

# 표
if len(sys.argv) > 6:
    D = pd.read_csv(Path(sys.argv[6]) / "differences.csv", encoding="utf-8-sig")
    main = D[D.main]
    near = test.run_id.isin(cuts.base) & (test[Y] == 1)
    by_hand = {c: np.mean([np.load(parts[(*A.MAIN[:2], c, A.MAIN[2], r)])["base"][near].mean() for r in range(A.REPEATS)]) for c in A.MAIN[5:]}
    check("먼저 볼 견줌은 한 줄이고 점수에서 바로 낸 값과 같다", len(main) == 1 and np.isclose(main.difference.iloc[0], by_hand[A.NO_LOG] - by_hand[A.LOG]))
print("실패", len(fails), fails)
sys.exit(bool(fails))
