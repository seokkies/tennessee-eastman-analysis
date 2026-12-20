"""운전 기록으로 정지 예측 학습표를 만든다. python table.py <본 데이터 폴더> <출력 폴더>
본 데이터 폴더에는 runs/ 와 summary.csv 가 있어야 한다. 한 줄은 운전 하나의 30분마다 한 시점이다."""
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = 100  # 1시간 표본 수(36초 간격)
STEP, FIRST, END, KEEP_OUT = 0.5, 4.0, 72.0, 8.0  # 줄 간격, 첫 줄, 기록 길이, 안 멈춘 운전의 끝에서 빼는 시간(h)
SPLIT_SEED = 20261220
SPLIT = {40: (20, 8, 12), 20: (10, 4, 6), 15: (8, 3, 4), 5: (3, 1, 1)}  # 칸 크기: (학습, 검증, 시험)
OFF_SPEC, OFF_WATCH = 5.0, 40  # stage2/summary.py 의 불량 기준(mol%)과 사고 뒤 보는 시간(h)

# 모델이 볼 수 있는 열. 여기에 없는 열은 특징을 만들 때 읽지 않는다
SENSORS = [
    "feed_A_flow", "feed_D_flow", "feed_E_flow", "feed_AC_flow", "a_feed_valve", "reactor_feed_flow", "recycle_flow",
    "reactor_pressure", "reactor_level", "reactor_temperature", "reactor_cooling_water_valve",
    "reactor_cooling_water_outlet_temperature_meas", "separator_cooling_water_valve", "condenser_cooling_water_outlet_temperature",
    "separator_temperature", "separator_level", "separator_underflow", "compressor_work", "purge_flow", "purge_valve",
    "stripper_level", "stripper_temperature", "stripper_steam_flow", "stripper_underflow",
    "reactor_cooling_water_inlet_temperature", "condenser_cooling_water_inlet_temperature"]
CONC = [f"reactor_feed_{c}_concentration" for c in "ABCDEF"] + [f"purge_{c}_concentration" for c in "ABCDEFGH"]
SPREAD = ["reactor_pressure", "reactor_temperature", "reactor_level", "stripper_level", "feed_A_flow", "purge_valve",
          "reactor_cooling_water_valve", "separator_cooling_water_valve"]
LIMIT = {"reactor_pressure": 3000, "purge_valve": 100, "separator_cooling_water_valve": 100, "reactor_cooling_water_valve": 100, "a_feed_valve": 100}
REACTOR_T = 120.4
FAR = 48.0  # 압력이 안 오르거나 3,000 까지 한참 남았을 때 적는 시간(h)

NOW_PARTS = ["now", "m30", "m1", "m4", "s1", "s4"]
CONC_PARTS = ["now", "m1", "m4", "s4"]
SENSOR_INPUTS = ([f"{v}_{p}" for p in NOW_PARTS for v in SENSORS] + [f"{v}_sd1" for v in SPREAD] + [f"{v}_room" for v in LIMIT]
                 + ["reactor_temperature_off", "pressure_hours_to_3000_s1", "pressure_hours_to_3000_s4"] + [f"{v}_dev" for v in SENSORS])
CONC_INPUTS = [f"{v}_{p}" for p in CONC_PARTS for v in CONC] + [f"{v}_dev" for v in CONC]
INPUTS = SENSOR_INPUTS + CONC_INPUTS
LABELS = ["stop_within_8h", "stop_within_4h", "stop_within_12h", "hours_to_stop", "off_spec_within_8h"]


def slope(w, h):
    """창 안 직선의 기울기(시간당). h 는 표본 간격(시간)."""
    k = (np.arange(w.shape[1]) - (w.shape[1] - 1) / 2) * h
    return np.einsum("tkv,k->tv", w, k) / (k @ k)


def features(d, cols, times):
    """times 의 각 시각까지 나온 표본만으로 만든 특징. 평소 값과의 차이는 나중에 붙인다."""
    n = np.round(np.asarray(times) * HOUR).astype(int)
    back = n[:, None] + np.arange(-4 * HOUR, 0)
    w = d[:, [cols.index(v) for v in SENSORS]].astype(float)[back]
    at = {v: i for i, v in enumerate(SENSORS)}
    h1 = w[:, -HOUR:]
    m30 = w[:, -HOUR // 2:].mean(1)
    s1, s4 = slope(h1, 1 / HOUR), slope(w, 1 / HOUR)
    top = h1.max(1)
    p = at["reactor_pressure"]
    room = 3000 - m30[:, p]
    reach = [np.clip(np.divide(room, s[:, p], out=np.full(len(n), FAR), where=s[:, p] > 0), 0, FAR) for s in (s1, s4)]
    # 공급·퍼지 농도는 6분마다 바뀐다. 되풀이되는 값을 빼고 6분에 하나씩만 쓴다
    c = d[:, [cols.index(v) for v in CONC]].astype(float)[back[:, ::10]]
    out = np.hstack([
        w[:, -1], m30, h1.mean(1), w.mean(1), s1, s4,
        h1[:, :, [at[v] for v in SPREAD]].std(1, ddof=1),
        np.array(list(LIMIT.values())) - top[:, [at[v] for v in LIMIT]],
        np.abs(h1[:, :, [at["reactor_temperature"]]] - REACTOR_T).max(1), np.array(reach).T,
        c[:, -1], c[:, -10:].mean(1), c.mean(1), slope(c, 0.1)])
    return pd.DataFrame(out, columns=[v for v in INPUTS if not v.endswith("_dev")])


def row_times(stop, last):
    """멈춘 운전은 정지 직전까지, 안 멈춘 운전은 끝에서 8시간 앞까지."""
    t = np.arange(FIRST, END + STEP / 2, STEP)
    return t[t <= last - KEEP_OUT] if stop is None else t[t < stop]


def labels(t, stop, off, last=END):
    left = np.full(len(t), np.nan) if stop is None else stop - t
    y = pd.DataFrame({f"stop_within_{h}h": np.where(left <= h, 1.0, 0.0) for h in (8, 4, 12)})
    if stop is None:
        y.loc[t > last - 12, "stop_within_12h"] = np.nan
    y["hours_to_stop"] = left
    y["off_spec_within_8h"] = 0.0 if off is None else np.where(t >= off, np.nan, np.where(off - t <= 8, 1.0, 0.0))
    return y[LABELS]


def off_spec_time(t, g, onset):
    """제품 G 농도의 1시간 평균이 사고 전 평균에서 5 mol% 넘게 벗어난 첫 시각. 사고 뒤 40시간까지와 그 뒤를 따로 준다."""
    dev = np.abs(np.convolve(g.astype(float), np.ones(HOUR) / HOUR, "valid") - g[(t >= 12) & (t < onset)].mean())
    tg = t[HOUR - 1:]
    hit = tg[(tg > onset) & (dev > OFF_SPEC)]
    return (float(hit[0]) if len(hit) and hit[0] <= onset + OFF_WATCH else None), bool(len(hit) and hit[0] > onset + OFF_WATCH)


def one_run(run_id, src):
    r = json.loads((src / f"{run_id}.json").read_text(encoding="utf-8"))
    with np.load(src / f"{run_id}.npz") as z:
        d, cols = z["data"], list(z["cols"])
    j, stop = r["job"], r["trip"][0] if r["trip"] else None
    t = row_times(stop, round(float(d[-1, 0]), 2))
    n = np.round(t * HOUR).astype(int)
    assert np.abs(d[n - 1, 0] - t).max() < 1e-3, run_id  # n 번째 표본이 정확히 시각 t 여야 뒤 값이 안 섞인다
    off, late = off_spec_time(d[:, 0], d[:, cols.index("stripper_underflow_G_concentration")], j["onset"])
    X = pd.concat([labels(t, stop, off), features(d, cols, t)], axis=1).astype("float32")
    X.insert(0, "time_h", t)
    X.insert(0, "unit", j["unit"])
    X.insert(0, "run_id", run_id)
    usual = d[24 * HOUR:, [cols.index(v) for v in SENSORS + CONC]].astype(float).mean(0) if j["block"] == "정상" else None
    info = {"run_id": run_id, "unit": j["unit"], "block": j["block"], "idv": " ".join(f"{k}:{v}" for k, v in j["idv"].items()),
            "cause": j.get("cause", ""), "fault_factor": next(iter({**j.get("valve", {}), **j.get("meter", {})}.values()), None),
            "onset_h": j["onset"], "stop_h": stop, "stop_reason": r["trip"][1].split("!!")[0] if r["trip"] else "",
            "off_spec_h": off, "off_spec_after_40h": late}
    return info, X, usual


def make_split(R):
    """칸(호기 x 묶음 x 외란·원인 x 세기)마다 운전을 무작위로 나눈다."""
    g = np.random.default_rng(SPLIT_SEED)
    out = pd.Series("", index=R.index)
    for _, i in R.fillna({"fault_factor": 0}).groupby(["unit", "block", "idv", "cause", "fault_factor"], sort=True).groups.items():
        out[g.permutation(np.sort(i))] = np.repeat(["train", "valid", "test"], SPLIT[len(i)])
    return out


def describe(col):
    base = next((v for v in sorted(SENSORS + CONC, key=len, reverse=True) if col.startswith(v + "_")), "reactor_pressure")
    part = col[len(base) + 1:]
    return base, {"now": "그 시각의 값", "m30": "최근 30분 평균", "m1": "최근 1시간 평균", "m4": "최근 4시간 평균", "s1": "최근 1시간 기울기(시간당)",
                  "s4": "최근 4시간 기울기(시간당)", "sd1": "최근 1시간 표준편차", "room": "한계에서 최근 1시간 최댓값을 뺀 남은 여유",
                  "off": "최근 1시간에 120.4도에서 가장 멀리 벗어난 폭", "dev": "최근 1시간 평균에서 그 호기의 평소 값을 뺀 차이"}.get(
                      part, f"30분 평균 압력을 {'1' if col.endswith('s1') else '4'}시간 기울기로 이었을 때 3,000 kPa 에 닿기까지(h, 최대 {FAR:.0f})")


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (src / "runs").glob("*.npz"))
    # 나눈 표를 먼저 저장한다. 특징이나 성적을 보기 전에 정해진다
    S = pd.read_csv(src / "summary.csv", encoding="utf-8-sig", keep_default_na=False, na_values={"fault_factor": [""]}).set_index("run_id").loc[ids].reset_index()
    S["split"] = make_split(S)
    with Pool(4) as p:
        info, X, usual = zip(*p.map(partial(one_run, src=src / "runs"), ids, chunksize=20))
    R = pd.DataFrame(info)
    R.insert(3, "split", R.run_id.map(S.set_index("run_id").split))
    assert (R[["unit", "block", "idv"]] == S[["unit", "block", "idv"]]).all().all()
    R.to_csv(out / "split.csv", index=False, encoding="utf-8-sig")

    normal = R.index[(R.block == "정상") & (R.split == "train")]
    base = pd.DataFrame([usual[i] for i in normal], columns=SENSORS + CONC).groupby(R.unit[normal].to_numpy()).mean().rename_axis("unit")
    base.to_csv(out / "baseline.csv", encoding="utf-8-sig")
    T = pd.concat(X, ignore_index=True)
    del X
    T.insert(2, "split", T.run_id.map(R.set_index("run_id").split))
    b = base.loc[T.unit].to_numpy()
    m1 = T[[f"{v}_m1" for v in SENSORS + CONC]].to_numpy(dtype=float)
    T = pd.concat([T, pd.DataFrame((m1 - b).astype("float32"), columns=[f"{v}_dev" for v in SENSORS + CONC])], axis=1)
    T = T[["run_id", "unit", "split", "time_h"] + LABELS + INPUTS]
    assert np.isfinite(T[INPUTS].to_numpy()).all()
    T.to_parquet(out / "train_table.parquet", index=False)

    note = {"run_id": "운전 번호", "unit": "호기. 묶어 볼 때만 쓴다", "split": "학습(train)·검증(valid)·시험(test)", "time_h": "줄의 시각(h). 정렬과 채점에만 쓴다",
            "stop_within_8h": "8시간 안에 정지하면 1", "stop_within_4h": "4시간 안에 정지하면 1", "stop_within_12h": "12시간 안에 정지하면 1. 뒤 12시간을 다 못 보면 빈칸",
            "hours_to_stop": "정지까지 남은 시간(h). 안 멈춘 운전은 빈칸", "off_spec_within_8h": "8시간 안에 불량이 처음 나면 1. 이미 불량이 된 뒤는 빈칸"}
    rows = [(c, "정답" if c in LABELS else "묶음", "", note[c]) for c in T.columns[:4 + len(LABELS)]]
    rows += [(c, "입력(농도)" if c in CONC_INPUTS else "입력", *describe(c)) for c in INPUTS]
    pd.DataFrame(rows, columns=["column", "role", "source", "meaning"]).to_csv(out / "columns.csv", index=False, encoding="utf-8-sig")

    print("운전", len(R), "| 줄", len(T), "| 입력", len(INPUTS), "| 정지", R.stop_h.notna().sum(), "| 불량", R.off_spec_h.notna().sum(),
          "| 40시간 뒤에야 불량", R.off_spec_after_40h.sum())
    print(R.groupby("split").agg(runs=("run_id", "size"), stopped=("stop_h", "count")).to_string())
    print(T.groupby("split")[LABELS].agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
