"""도커 안에서: 운전마다 남은 json·npz 를 읽어 한 줄씩 CSV 로 모은다. python collect.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import alarm_time, base_jobs, long_jobs

OUT = Path("/work/out")
NAMES = {"base": "감산 없음", "cut": "감산 30%", "same": "감산 50%", "fast": "빠른 감산 30%", "long": "빠른 감산 30%, 144시간"}


def load(folder, run_id):
    result = json.loads((OUT / folder / f"{run_id}.json").read_text(encoding="utf-8"))
    with np.load(OUT / folder / f"{run_id}.npz") as z:
        return result, pd.DataFrame(z["data"], columns=list(z["cols"]))


plans = {"base": base_jobs(), "long": long_jobs(0.7)}
for kind, file in (("cut", "plan_cut.json"), ("same", "plan_same.json"), ("fast", "plan_fast.json")):
    plans[kind] = json.loads((OUT / file).read_text(encoding="utf-8"))

base = {j["run_id"]: load("base", j["run_id"]) for j in base_jobs()}
alarms = {j["run_id"]: alarm_time(j) for j in base_jobs()}
rows = []
for kind in NAMES:
    for j in plans[kind]:
        b_id = j.get("base", j["run_id"])
        b_result, b_data = base[b_id]
        row = {"방식": NAMES[kind], "run_id": j["run_id"], "기준운전": b_id, "원인": j["cause"], "호기": j["unit"], "시드": j["seed"],
               "사고시각": j["onset"], "경보시각": alarms[b_id], "시작기준": j.get("clock"), "시작지연_h": j.get("delay"),
               "감산시각": j["moves"][0][0] if j["moves"] else None,
               "기준_정지시각": b_result["trip"][0], "기준_정지사유": b_result["trip"][1].split("!")[0]}
        if j.get("skip"):
            row["결과"] = "안 돌림: " + j["skip"]
        else:
            r, d = load(kind, j["run_id"])
            assert r["job"]["seed"] == b_result["job"]["seed"] and r["job"]["onset"] == b_result["job"]["onset"]
            if kind != "base":  # 감산하기 전까지는 기준 운전과 값이 같아야 짝이 맞는 것이다
                n = int((b_data["time_h"] <= row["감산시각"]).sum())
                row["감산전_같음"] = bool(np.array_equal(d.iloc[:n].to_numpy(), b_data.iloc[:n].to_numpy()))
            row["기록끝_h"] = float(d["time_h"].iloc[-1])
            if r["error"]:
                row["결과"] = "실패"
            elif r["trip"]:
                row |= {"결과": "정지", "정지시각": r["trip"][0], "정지사유": r["trip"][1].split("!")[0]}
            else:
                row["결과"] = "기록 끝까지 안 멈춤"
                last = d[d["time_h"] > row["기록끝_h"] - 12]  # 마지막 12시간이 한계에 가까운지 본다
                row |= {"끝12h_압력최대": last["reactor_pressure"].max(), "끝12h_반응기액위최소": last["reactor_level"].min(),
                        "끝12h_반응기액위최대": last["reactor_level"].max(), "끝12h_스트리퍼액위최소": last["stripper_level"].min(),
                        "끝12h_스트리퍼액위최대": last["stripper_level"].max(), "끝12h_분리기액위최소": last["separator_level"].min(),
                        "끝12h_분리기액위최대": last["separator_level"].max(), "끝12h_생산량평균": last["stripper_underflow"].mean(),
                        "사고전_생산량평균": d.loc[(d["time_h"] > 12) & (d["time_h"] < j["onset"]), "stripper_underflow"].mean()}
        rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(OUT / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
print(T.groupby(["방식", "결과"], sort=False).size())
print("감산 전까지 기준 운전과 같은 운전", (T["감산전_같음"] == True).sum(), "/", T["감산전_같음"].notna().sum())
