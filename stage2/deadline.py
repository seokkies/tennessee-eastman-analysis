"""감산 시한과 오조작 결과. python deadline.py <추가 묶음 폴더>. 폴더에 runs/ 와 summary.csv 가 있어야 한다."""
import json
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
D = Path(sys.argv[1])
T = pd.read_csv(D / "summary.csv", encoding="utf-8-sig")
J = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in (D / "runs").glob("*.json")}
on = T.run_id.map(lambda r: J[r]["job"]["onset"])
trip = T.run_id.map(lambda r: J[r]["trip"][0] if J[r]["trip"] else float("nan"))
assert ((trip - on).between(0, 40) == T.stopped_40h).all(), "요약과 json 의 정지가 다르다"
print("40시간을 넘겨 정지:", (trip.notna() & ~T.stopped_40h).groupby([T.block, T.action.fillna("-")]).sum().to_dict())
C = T[T.block == "개입"].copy()
C["cell"] = C.unit.astype(str) + "호기 " + C.idv
C["경보"] = C.run_id.map(lambda r: J[r]["job"]["alarm"]) - C.onset_h  # 사고 뒤 경보까지
C["여유"] = C.base_stop_h - C.move_start_h  # 손대지 않으면 조작 뒤 몇 시간에 멈추나
C["당김"] = C.base_stop_h - C.stop_h
b = C.drop_duplicates(["cell", "base"]).assign(정지=lambda x: x.base_stop_h - x.onset_h, 경보뒤정지=lambda x: x.base_stop_h - x.onset_h - x.경보)
print("\n손대지 않은 운전\n", b.groupby("cell", sort=False)[["경보", "정지", "경보뒤정지"]].agg(["min", "median", "max", "count"]).round(2).to_string())
G = C[(C.action == "감산 30%") & C.moved & C.base_stop_h.notna()]
print("\n감산: 정지까지 남은 여유별 정지 / 전체\n", G.groupby([pd.cut(G.여유, [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 60]), "unit"], observed=True).stopped_40h.agg(["sum", "count"]).unstack().to_string())
print("\n여유 짧은 순\n", G.sort_values("여유").head(45)[["cell", "delay", "여유", "stopped_40h", "당김", "purge_before"]].round(2).to_string())
W = C[C.action != "감산 30%"].assign(뒤=lambda x: x.stop_h - x.move_start_h)
print("\n오조작\n", W.groupby(["action", "unit"], sort=False).agg(
    운전=("뒤", "size"), 정지=("stopped_40h", "sum"), 조작뒤중앙=("뒤", "median"), 조작뒤최대=("뒤", "max"), 원래정지40=("base_stopped_40h", "sum"),
    원래안멈춤=("base_stop_h", lambda s: s.isna().sum()), 당김최소=("당김", "min"), 당김중앙=("당김", "median"),
    퍼지최소=("purge_before", "min"), 퍼지중앙=("purge_before", "median"), 퍼지최대=("purge_before", "max")).round(2).to_string())
P = W[W.action == "퍼지 80%"]
print("\n퍼지 80%: 조작 전 밸브가 80 보다 더 열림", (P.purge_before > 80).sum(), "/", len(P))
