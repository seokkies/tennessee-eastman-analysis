"""live/predict.py 가 학습한 모델과 같은 값을 내는지 본다.
python check_predict.py <train.py 출력 폴더> <학습표 폴더> <본 데이터 폴더>
train.py 를 돌린 것과 같은 판의 scikit-learn, LightGBM, pandas 가 있어야 한다."""
import json
import sys
import tempfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train import Y, grid, starts

sys.path.insert(0, str(Path(__file__).parents[1] / "live"))
from predict import MODEL, load, predict, score  # noqa: E402

SAME = 1e-9  # 둘 다 float64 로 계산할 때 확률의 최대 차이
ROUNDED = 3e-4  # 한쪽이 float32 일 때. 학습표와 학습 때 계산이 float32 라 반올림 차이가 1e-4 안팎으로 남는다
COOLING = ["reactor_cooling_water_inlet_temperature", "condenser_cooling_water_inlet_temperature"]
failed = []


def check(name, ok, note=""):
    print("통과" if ok else "실패", "|", name, "|", note, flush=True)
    if not ok:
        failed.append(name)


def record(src, run_id):
    """원본을 조건 화면의 기록 모양(시각, 센서 41, 밸브 12)으로 자르고 냉각수 입구 온도 두 열을 붙인다."""
    with np.load(src / "runs" / f"{run_id}.npz") as z:
        d, cols = z["data"], [str(c) for c in z["cols"]]
    names = cols[:54] + COOLING
    return d[:, [cols.index(c) for c in names]], names


def run_points(job, src):
    run_id, unit = job
    out = predict(*record(src, run_id), unit)
    return pd.DataFrame([(run_id, p["time_h"], p["probability"], p["alarm"], p["alarm_started"]) for p in out["points"] if p["ready"]],
                        columns=["run_id", "time_h", "p", "alarm", "alarm_started"])


def error_of(*args, **more):
    try:
        predict(*args, **more)
    except ValueError as e:
        return str(e)
    return ""


def main(trained, table_dir, src):
    m = load(str(MODEL))
    names = [v["name"] for v in m["inputs"]]
    pipe, threshold = joblib.load(trained / "models.joblib")["fits"]["기본"]["로지스틱"]
    check("모델 파일의 대상과 문턱이 학습 결과와 같음", m["target"]["key"] == Y and {int(u): v["threshold"] for u, v in m["plants"].items()} == threshold)

    stored = pd.read_parquet(trained / "test_rows.parquet")
    T = pd.read_parquet(table_dir / "train_table.parquet", filters=[("split", "==", "test")]).reset_index(drop=True)
    assert (T[["run_id", "time_h"]] == stored[["run_id", "time_h"]]).all().all()
    cut = T.unit.map(threshold).to_numpy()
    sk, sk64, mine = pipe.predict_proba(T[names])[:, 1], pipe.predict_proba(T[names].astype(float))[:, 1], score(m, T[names].to_numpy())[0]
    for text, other, limit in (("scikit-learn(float64)", sk64, SAME), ("scikit-learn(학습 때와 같은 float32)", sk, ROUNDED), ("저장된 test_rows", stored["로지스틱"].to_numpy(), ROUNDED)):
        gap = np.abs(mine - other).max()
        check(f"학습표 -> numpy 확률이 {text} 확률과 같음", gap < limit, f"{len(T):,}줄, 최대 차이 {gap:.2e}, 경보가 다른 줄 {((mine >= cut) != (other >= cut)).sum()}")

    jobs = list(T.groupby("run_id").unit.first().items())
    with Pool(3) as pool:
        P = pd.concat(pool.imap(partial(run_points, src=src), jobs, chunksize=10))
    J = T[["run_id", "time_h"]].assign(sk=sk, cut=cut).merge(P, on=["run_id", "time_h"], how="left")
    gap = (J.p - J.sk).abs()
    check("원본 기록 -> predict 확률이 scikit-learn 확률과 같음", J.p.notna().all() and gap.max() < ROUNDED,
          f"운전 {len(jobs)}회 {len(J):,}줄, 최대 차이 {gap.max():.2e}, 경보가 다른 줄 {(J.alarm != (J.sk >= J.cut)).sum()}")
    S, C = (grid(J.run_id, J.time_h, v)[1] for v in (J.sk, J.cut))
    began = grid(J.run_id, J.time_h, J.alarm_started.astype(float))[1] == 1
    check("경보가 시작된 줄이 train.py 채점과 같음", (began == starts(S >= C)).all(), f"{began.sum()}번")

    stop = T[T.hours_to_stop.notna()].run_id.iloc[0]
    unit = int(T[T.run_id == stop].unit.iloc[0])
    d, cols = record(src, stop)
    base = [p["probability"] for p in predict(d, cols, unit)["points"] if p["ready"]]

    def moved(d, cols):
        return np.abs(np.subtract([p["probability"] for p in predict(d, cols, unit)["points"] if p["ready"]], base)).max()

    shift = {}
    for c in m["columns"]:
        bad, i = d.copy(), cols.index(c)
        bad[:, i] = d[:, i % (len(cols) - 1) + 1]  # 옆 열의 값을 넣는다
        shift[c] = moved(bad, cols)
    low = min(shift, key=shift.get)
    check("열 하나에 옆 열의 값을 넣으면 허용 차이를 넘음", shift[low] > ROUNDED, f"열 {len(shift)}개를 하나씩. 가장 작은 변화 {shift[low]:.2e} ({low})")
    order = np.random.default_rng(0).permutation(len(cols))
    check("열 순서가 바뀌어도 이름을 따라가 같은 값", moved(d[:, order], [cols[i] for i in order]) == 0)

    text = error_of(d[:, :54], cols[:54], unit)
    check("냉각수 입구 온도 두 열이 없으면 그 이름을 알리고 멈춤", all(c in text for c in COOLING), text)
    check("모르는 호기와 어긋난 시각에서 멈춤", "호기" in error_of(d, cols, 9) and "간격" in error_of(d[::2], cols, unit))

    few, just = predict(d[:399], cols, unit)["points"], predict(d[:400], cols, unit)["points"]
    check("앞 4시간이 없으면 예측하지 않음", not any(p["ready"] or p["probability"] is not None for p in few) and [p["ready"] for p in just] == [False] * 7 + [True]
          and predict([], cols, unit)["points"] == [], few[-1]["message"])
    hole = d.copy()
    hole[1000, cols.index("reactor_level")] = np.nan
    blank = [p["time_h"] for p in predict(hole, cols, unit)["points"] if not p["ready"] and p["time_h"] >= 4]
    check("빈 값이 창에 든 시각만 예측하지 않음", blank == [10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14], str(blank))
    check("뒤 기록이 앞 시각의 예측을 바꾸지 않음", predict(d[:3000], cols, unit)["points"] == predict(d, cols, unit)["points"][:60])

    # 입력 3개, 12시간 앞, 1시간 간격, 앞 구간 2시간인 가짜 모델
    def one(name, column, calc, hours, coef, mean, scale):
        return {"name": name, "label": name, "unit": "", "column": column, "calc": calc, "hours": hours, "every": 1, "coef": coef, "mean": mean, "scale": scale}

    fake = {"kind": "logistic", "target": {"key": "x", "name": "12시간 안에 불량", "description": "", "unit": "확률(0~1)"}, "horizon_h": 12, "step_h": 1, "history_h": 2,
            "rows_per_hour": 10, "time_column": "t", "alarm": {"merge_gap_steps": 0}, "plants": {"7": {"threshold": .5, "usual": {"b": 2.0}}}, "intercept": -.3,
            "inputs": [one("a 평균", "a", "mean", 2, 1.5, 1, 2), one("a 기울기", "a", "slope", 1, -.7, 0, 1), one("b 차이", "b", "minus_usual", 1, 2, .1, .5)]}
    a, b = np.random.default_rng(1).normal([[1], [2]], 1, (2, 55))
    t = np.arange(1, 56) / 10
    hand = []
    for n in (20, 30, 40, 50):
        z = 1.5 * (a[n - 20:n].mean() - 1) / 2 - .7 * np.polyfit(t[n - 10:n], a[n - 10:n], 1)[0] + 2 * (b[n - 10:n].mean() - 2 - .1) / .5 - .3
        hand.append(1 / (1 + np.exp(-z)))
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "model.json").write_text(json.dumps(fake, ensure_ascii=False), encoding="utf-8")
        got = predict(np.c_[b, t, a], ["b", "t", "a"], 7, folder=folder)
    ready = [p for p in got["points"] if p["ready"]]
    check("predict.py 를 안 고치고 다른 모델 파일로 돎", [p["time_h"] for p in ready] == [2, 3, 4, 5] and np.allclose([p["probability"] for p in ready], hand, atol=1e-6)
          and got["horizon_h"] == 12 and got["target"]["name"] == "12시간 안에 불량", f"손으로 푼 값과 최대 차이 {np.abs(np.subtract([p['probability'] for p in ready], hand)).max():.1e}")

    print("모두 통과" if not failed else f"실패 {len(failed)}건: {failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
