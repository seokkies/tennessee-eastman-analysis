"""본 실행 점검과 운전별 요약. python summary.py <실행 폴더> <요약 csv>. 파일이 빠지거나 값이 깨졌으면 멈춘다."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from run import all_jobs
from sim import COLS

SRC = Path(sys.argv[1])
WATCH, OFF_SPEC, HOUR = 40, 5.0, 100  # 사고 뒤 보는 시간(h), 불량 기준(mol%), 1시간 표본 수
G = COLS.index("stripper_underflow_G_concentration")


def row(j):
    r = json.loads((SRC / f"{j['run_id']}.json").read_text(encoding="utf-8"))
    with np.load(SRC / f"{j['run_id']}.npz") as z:
        d, cols = z["data"], list(z["cols"])
    assert r["job"] == json.loads(json.dumps(j)) and cols == COLS, j["run_id"]
    t, on = d[:, 0], j["onset"]
    stop = r["trip"][0] if r["trip"] else None
    g = np.convolve(d[:, G].astype(float), np.ones(HOUR) / HOUR, "valid")
    dev = np.abs(g - d[(t >= 12) & (t < on), G].mean())
    tg = t[HOUR - 1:]
    bad = np.flatnonzero((tg > on) & (tg <= on + WATCH) & (dev > OFF_SPEC))
    return {"run_id": j["run_id"], "block": j["block"], "unit": j["unit"], "seed": j["seed"], "onset_h": on,
            "idv": " ".join(f"{n}:{v}" for n, v in j["idv"].items()), "cause": j.get("cause", ""), "side": j.get("side", ""),
            "fault_factor": next(iter({**j.get("valve", {}), **j.get("meter", {})}.values()), None),
            "stop_h": stop, "stop_after_h": None if stop is None else stop - on,
            "stopped_40h": stop is not None and 0 <= stop - on <= WATCH, "stopped_before": stop is not None and stop < on,
            "off_spec_after_h": tg[bad[0]] - on if len(bad) else None, "off_spec_40h": len(bad) > 0,
            "rows": len(d), "end_h": float(t[-1]), "finite": bool(np.isfinite(d).all()), "error": r["error"]}


if __name__ == "__main__":
    with Pool(4) as p:
        T = pd.DataFrame(p.map(row, all_jobs(), chunksize=20))
    T.to_csv(sys.argv[2], index=False, encoding="utf-8-sig", float_format="%.4f")
    print("운전", len(T), "| 엔진 오류", (T.error != "").sum(), "| 깨진 값", (~T.finite).sum(), "| 사고 전 정지", T.stopped_before.sum(),
          "| 정지 없는데 72시간 못 채움", (T.stop_h.isna() & (T.end_h < 71.99)).sum(), "| 행", T.rows.sum())
    T["조건"] = T.block + " " + T.idv + T.cause + T.fault_factor.map(lambda v: "" if pd.isna(v) else f" {v}")
    for what in ("stopped_40h", "off_spec_40h"):
        print("\n" + what, T[what].sum())
        print(T.pivot_table(index="조건", columns="unit", values=what, aggfunc=lambda s: f"{s.sum()}/{len(s)}", sort=False).to_string())
    print("\n사고 40시간 뒤에 정지", ((T.stop_after_h > WATCH)).sum())
