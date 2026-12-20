"""추가 묶음 점검과 요약. python more_summary.py <추가 실행 폴더> <요약 csv> <기본 실행 폴더>. 파일이 빠지면 멈춘다."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from more import more_jobs
from sim import COLS
from summary import SRC, WATCH, row

MAIN = Path(sys.argv[3])
PRODUCT, PURGE = COLS.index("stripper_underflow"), COLS.index("purge_valve")


def more_row(j):
    r = row(j) | {k: j.get(k) for k in ("base", "action", "delay", "size", "cause_level", "history", "loss")}
    if not j["moves"]:
        return r
    start, end = j["moves"][0][:2]
    with np.load(SRC / f"{j['run_id']}.npz") as z:
        d = z["data"]
    t = d[:, 0]
    before = d[(t > start - 1) & (t < start)]
    usual = d[(t >= 12) & (t < j["onset"]), PRODUCT].mean()
    r |= {"move_start_h": start, "move_after_fault_h": start - j["onset"], "moved": bool(t[-1] > start),
          "purge_before": before[:, PURGE].mean() if len(before) else None,
          # 생산량은 목표를 바꿔도 하루 넘게 걸려 따라간다. 그래서 두 시점을 같이 적는다
          **{f"product_ratio_{h}h": d[m, PRODUCT].mean() / usual if (m := (t > start + h - 1) & (t < min(start + h, end))).any() else None
             for h in (5, 30)}}
    if "base" in j:
        b = json.loads((MAIN / f"{j['base']}.json").read_text(encoding="utf-8"))
        with np.load(MAIN / f"{j['base']}.npz") as z:
            bd = z["data"]
        n, m = int((t < start - 0.02).sum()), int((bd[:, 0] < start - 0.02).sum())
        stop = b["trip"][0] if b["trip"] else None
        r |= {"base_stop_h": stop, "base_stopped_40h": stop is not None and 0 <= stop - j["onset"] <= WATCH,
              "same_before_move": n == m and np.array_equal(d[:n], bd[:n], equal_nan=True)}
    return r


if __name__ == "__main__":
    with Pool(4) as p:
        T = pd.DataFrame(p.map(more_row, more_jobs(MAIN), chunksize=20))
    T.to_csv(sys.argv[2], index=False, encoding="utf-8-sig", float_format="%.4f")
    C = T[T.block == "개입"].copy()
    print("운전", len(T), "| 엔진 오류", (T.error != "").sum(), "| 깨진 값", (~T.finite).sum(), "| 사고 전 정지", T.stopped_before.sum(),
          "| 정지 없는데 72시간 못 채움", (T.stop_h.isna() & (T.end_h < 71.99)).sum(), "| 행", T.rows.sum(),
          "| 손대기 전이 기본 실행과 다른 개입", (C.same_before_move != True).sum(), "| 손대기 전에 이미 정지한 개입", (C.moved == False).sum())  # noqa: E712
    C["칸"] = C.unit.astype(str) + "호기 " + C.idv
    C["조작"] = C.action + " " + C.delay.map("{:.2f}h".format)
    # 값은 "40시간 안 정지 / 전체 (손대기 전에 이미 정지)". 맨 앞 열은 손대지 않은 같은 시드
    base = C.drop_duplicates(["칸", "base"]).groupby("칸", sort=False).base_stopped_40h.agg(lambda s: f"{s.sum()}/{len(s)}")
    C["값"] = list(zip(C.stopped_40h, C.moved))
    tab = C.pivot_table(index="칸", columns="조작", values="값", sort=False, aggfunc=lambda s: (
        f"{sum(a for a, _ in s)}/{len(s)}" + (f" ({sum(not m for _, m in s)})" if not all(m for _, m in s) else "")))
    tab.insert(0, "그대로", base)
    print("\n개입\n" + tab.to_string(na_rep="-"))
    for h in (5, 30):
        print(f"\n조작 {h}시간 뒤 생산량 / 사고 전\n" + C.groupby("조작", sort=False)[f"product_ratio_{h}h"].describe()[["count", "min", "50%", "max"]].round(3).to_string())
    H = T[T.block == "원인 찾기"]
    print("\n원인 찾기: 40시간 안 정지\n" + H.pivot_table(index=["cause", "cause_level"], columns=["loss", "unit"], values="stopped_40h", sort=False,
          aggfunc=lambda s: f"{s.sum()}/{len(s)}").to_string())
    S = T[T.block == "튄 값"].assign(사고=lambda x: x.idv != "")
    print("\n튄 값: 40시간 안 정지\n" + S.pivot_table(index=["action", "size", "사고"], columns="unit", values="stopped_40h", sort=False,
          aggfunc=lambda s: f"{s.sum()}/{len(s)}").to_string())
    print("\n퍼지 조작 전 밸브가 목표보다 이미 더 열려 있던 운전",
          S[(S.action == "퍼지 밸브") & (S.purge_before > S["size"].map({1: 60, 2: 80}))].groupby("사고").size().to_dict())
