"""감산 없는 운전 80회가 본 데이터(stage2/run.py, 1,820회)의 같은 운전과 같은지 본다.
실행: py 본데이터_견주기.py split.csv경로   (split.csv 는 Release data-v1 의 hakseup.zip 안에 있다)"""
import ast
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
main = pd.read_csv(sys.argv[1], encoding="utf-8-sig").set_index("run_id")
main = main[main["block"] == "D·E 원료 사고"]

print("[본 데이터의 D·E 원료 사고, 감산 없음] 크기별 운전 수와 정지 수")
print(main.groupby("fault_factor")["stop_h"].agg(운전="size", 정지="count").to_string())

# base.log 한 줄: "1/80 b1624 [28.97649999997782, 'High Reactor Pressure!!  Shutting down.']  15.4초"
log = {}
for line in (HERE / "logs" / "base.log").read_text(encoding="utf-8").splitlines():
    found = re.match(r"\d+/80 (b\d+) (\[.*\]) ", line)
    if found:
        stop, reason = ast.literal_eval(found[2])
        log[found[1]] = (stop, reason.split("!")[0])
log = pd.DataFrame.from_dict(log, orient="index", columns=["stop_h", "stop_reason"])
main80 = main[main["fault_factor"] == 0.8]
assert len(log) == 80 and set(log.index) == set(main80.index)
main80 = main80.loc[log.index]

T = pd.read_csv(HERE / "운전별_결과.csv")
table = T[T["방식"] == "감산 없음"].set_index("run_id").loc[log.index]

print("\n[크기 80%, 같은 운전 80회끼리]")
print("원인·호기·사고 시각이 같은 운전:", ((table["원인"] == main80["cause"]) & (table["호기"] == main80["unit"]) & (table["사고시각"] == main80["onset_h"])).sum(), "/ 80")
print("정지 사유가 같은 운전:", (log["stop_reason"] == main80["stop_reason"]).sum(), "/ 80")
print(f"정지 시각 차이 최대, logs/base.log 의 원래 값: {(log['stop_h'] - main80['stop_h']).abs().max():.1e}시간")
print(f"정지 시각 차이 최대, 소수 4자리로 적은 운전별_결과.csv: {(table['정지시각'] - main80['stop_h']).abs().max():.1e}시간")
