"""학습표와 채점 함수를 확인한다. python check.py <본 데이터 폴더> <학습표 폴더>. 하나라도 어긋나면 멈춘다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from table import CONC, INPUTS, LABELS, SENSORS, SPLIT, features, labels, row_times
from train import alarm_rate, grid, has, load, pick_threshold, score_runs, starts, thresholds

SRC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
nan = np.nan

# 정답 경계. 36.69h 에 멈추면 28.5h 는 8.19시간 남아 0, 29.0h 는 7.69시간 남아 1
t = row_times(36.69, 36.69)
y = labels(t, 36.69, None).set_index(t)
assert t[0] == 4 and t[-1] == 36.5 and y.stop_within_8h[28.5] == 0 and y.stop_within_8h[29.0] == 1
assert y.stop_within_4h[32.5] == 0 and y.stop_within_4h[33.0] == 1 and y.stop_within_12h[24.5] == 0 and y.stop_within_12h[25.0] == 1
t = row_times(None, 72.0)
y = labels(t, None, 30.2).set_index(t)
assert t[-1] == 64 and y.stop_within_12h[60] == 0 and np.isnan(y.stop_within_12h[60.5]) and not y.stop_within_8h.any()
assert y.off_spec_within_8h[22.0] == 0 and y.off_spec_within_8h[22.5] == 1 and np.isnan(y.off_spec_within_8h[30.5])
print("정답 경계 통과")

# 시각 t 뒤의 원자료를 엉뚱한 값으로 바꿔도 t 줄은 그대로. 쓰지 않기로 한 열을 바꿔도 전부 그대로
g = np.random.default_rng(0)
for run in ("b0001", "b0700", "b1000", "b1600"):
    with np.load(SRC / "runs" / f"{run}.npz") as z:
        d, cols = z["data"], list(z["cols"])
    at = np.array([4.0, 10.5, len(d) // 50 * .5 - .5])
    a = features(d, cols, at)
    for i, x in enumerate(at):
        e = d.copy()
        e[round(x * 100):] = g.normal(0, 1e4, e[round(x * 100):].shape)
        pd.testing.assert_frame_equal(features(e, cols, at[i:i + 1]), a.iloc[[i]].reset_index(drop=True), check_exact=True)
        e[round(x * 100) - 1] += 1  # 바로 그 시각의 값은 들어가야 한다
        assert (features(e, cols, at[i:i + 1]).iloc[0] != a.iloc[i]).any()
    e = d.copy()
    e[:, [i for i, c in enumerate(cols) if c not in SENSORS + CONC]] = -1
    pd.testing.assert_frame_equal(features(e, cols, at), a, check_exact=True)
print("미래 값 차단 통과")

banned = ("time", "unit", "seed", "run_id", "block", "idv", "cause", "side", "fault", "onset", "_set", "_actual", "operating_cost", "cooling_water_flow", "split")
assert not [c for c in INPUTS if any(b in c for b in banned)] and not set(INPUTS) & set(LABELS) and len(set(INPUTS)) == len(INPUTS)
print("입력", len(INPUTS), "개에 금지 열 없음")

# 채점: 문턱 1, 30분 줄. 꺼진 줄 2개는 잇고 3개면 새 경보
on = np.array([[1, 0, 0, 1, 0, 0, 0, 1, 1, 0]], bool)
assert starts(on).nonzero()[1].tolist() == [0, 7]
info = pd.DataFrame({"unit": 1, "block": "x", "idv": "", "cause": "", "fault_factor": nan, "stop_reason": "", "onset_h": [6., 20.25, 20.], "stop_h": [nan, 30., 23.5]}, index=["a", "b", "c"])
T = pd.DataFrame([(r, h) for r, end in (("a", 64), ("b", 29.5), ("c", 23)) for h in np.arange(4, end + .1, .5)], columns=["run_id", "time_h"])
fire = {"a": [10, 11.5, 13.5, 40], "b": [12, 21, 25, 25.5, 28], "c": [23]}
T["s"] = [float(h in fire[r]) for r, h in zip(T.run_id, T.time_h)]
for frame in (T, T.sample(frac=1, random_state=1)):  # 줄 순서가 섞여도 같다
    runs, S = grid(frame.run_id, frame.time_h, frame.s)
    P = score_runs(S, runs, {1: 1.0}, info)
    # a: 10·11.5 는 한 경보, 13.5 와 40 은 새 경보
    assert P.false_alarms.tolist() == [3, 0, 0] and P.watch_h.tolist() == [60.5, 0, 0]
    # b: 12h 는 사고 전, 21h 는 사고 뒤지만 9시간 전이라 이르다. 25h(5시간 전)에 새로 울렸고 미리 알린 시간 5시간
    assert (P.early_before_onset["b"], P.early_after_onset["b"], P.new_8_4["b"], P.on_8_4["b"], P.lead_h["b"]) == (1, 1, True, True, 5.0)
    # c: 사고 3.5시간 뒤 정지라 8~4시간 전에는 사고가 없다. 30분 전 경보는 주 지표에 안 든다
    assert (P.feasible["c"], P.on_8_4["c"], P.lead_h["c"]) == (False, False, .5)
long = score_runs(*grid(T.run_id, T.time_h, np.where((T.run_id == "b") & (T.time_h >= 18), 1., 0.))[::-1], {1: 1.0}, info)
assert long.on_8_4["b"] and not long.new_8_4["b"] and long.lead_h["b"] == 8  # 일찍 켜져 계속 켜져 있던 경보
assert long.alarm_after_onset_h["b"] == .25  # 20.25h 사고 뒤 첫 줄인 20.5h 에 이미 켜져 있다

# 문턱. 안 멈춘 운전 셋(1.08주)에 1점 한 번, 멈춘 b 는 정지 9시간 전에 2점, 5시간 전에 3점
U = pd.concat([T[T.run_id == "a"].assign(run_id=r) for r in ("a", "d", "e")] + [T[T.run_id == "b"]], ignore_index=True)
low = np.select([(U.run_id == "a") & (U.time_h == 10), (U.run_id == "b") & (U.time_h == 21), (U.run_id == "b") & (U.time_h == 25)], [1., 2., 3.], 0.)
more = info.loc[["a", "a", "a", "b"]].set_axis(["a", "d", "e", "b"])
assert thresholds(U, low, more)[1] == 1 and thresholds(U, low, more, strict=True)[1] == 2  # 이른 경보도 세면 2점에서 예산이 찬다

S = np.zeros((1, 136))
S[0, [0, 10, 20]] = 3, 2, 1  # 136줄은 0.405주라 한 번만 울려도 2.47회
assert pick_threshold(S) == np.inf and abs(alarm_rate(S, 2) - 2 / (68 / 168)) < 1e-9
S = np.zeros((3, 136))
S[0, [0, 10, 20]] = 3, 2, 1  # 1.214주. 문턱 3 이면 0.82회, 2 면 1.65회
assert pick_threshold(S) == 3
print("경보 채점 통과")

# 원자료 숫자와 대조
T, info = load(TAB, ["train", "valid", "test"])
M = pd.read_csv(SRC / "summary.csv", encoding="utf-8-sig").set_index("run_id").loc[info.index]
late = info.stop_h - info.onset_h
assert info.unit.value_counts().to_dict() == {1: 500, 2: 440, 3: 440, 4: 440}
assert info.stop_h.notna().sum() == 612 and np.allclose(info.stop_h.fillna(-1), M.stop_h.fillna(-1), atol=1e-3)
assert info.unit[late <= 40].value_counts().sort_index().tolist() == [121, 80, 132, 239] and (late.dropna() > 0).all()
assert info.stop_h[info.block.isin(["정상", "멀쩡한 흔들림"])].notna().sum() == 0 and (info.block == "정상").sum() == 160 and (info.block == "멀쩡한 흔들림").sum() == 240
off = info.off_spec_h.notna()
assert off.sum() == 89 and set(info.block[off]) == {"D·E 원료 사고"} and (off & info.stop_h.notna()).sum() == 50 and (off == M.off_spec_40h).all()
assert np.allclose((info.off_spec_h - info.onset_h)[off], M.off_spec_after_h[off], atol=2e-3)
feed = info[info.block == "D·E 원료 사고"]
assert feed[feed.fault_factor == .8].stop_h.notna().sum() == 80 and feed[feed.fault_factor > .8].stop_h.notna().sum() == 0
x = late[feed.index].dropna()
assert round(x.min(), 1) == 3.4 and round(x.max(), 1) == 11.6
print("사고~정지 중앙값(40시간 안 / 전체):", {b: (round(v[v <= 40].median(), 2), round(v.median(), 2)) for b, v in late.dropna().groupby(info.block)})
assert info.onset_h.between(24, 32).all() and M.seed.is_unique

# 줄과 나누기
assert T.groupby("run_id").split.nunique().max() == 1 and (T.split == T.run_id.map(info.split)).all() and T.run_id.nunique() == 1820
assert not T.duplicated(["run_id", "time_h"]).any()
for _, c in info.fillna({"fault_factor": 0}).groupby(["unit", "block", "idv", "cause", "fault_factor"]):
    assert tuple((c.split == s).sum() for s in ("train", "valid", "test")) == SPLIT[len(c)]
stop = T.run_id.map(info.stop_h)
assert (T.stop_within_8h == ((stop - T.time_h) <= 8)).all() and T.time_h[stop.isna()].max() == 64 and (T.time_h < stop.fillna(99)).all()
assert has(info, 1).sum() == 60 + 80 + 80 + 100 and has(info, 13).sum() == 60 + 80 + 80 + 100  # 1 을 찾을 때 13 이 섞이지 않는다
base = pd.read_csv(TAB / "baseline.csv", encoding="utf-8-sig", index_col=0)
assert np.allclose(T.reactor_pressure_dev, T.reactor_pressure_m1 - T.unit.map(base.reactor_pressure), atol=1e-2)
print("숫자 대조와 나누기 통과")
