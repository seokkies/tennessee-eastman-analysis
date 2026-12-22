"""운전 결과를 표로 모은다. py 요약.py 로 돌린다.

runs/ 에 운전 기록(JSON)이 있으면 운전별_결과.csv(운전 1회 한 줄)와 운전별_예측점.csv(30분마다 모델 확률)를 새로 만들고, 없으면 저장된 두 CSV 를 읽는다.
만드는 표: 요약표.csv(카드 선택마다 한 줄), 경계_요약표.csv(감산 시각마다 한 줄), 경계_호기별.csv
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SEEDS = [7001, 7002, 7003, 7004]
ORDER = ["대표 사고(손대지 않음)", "늦게 1시간", "늦게 4시간", "늦게 8시간", "늦게 12시간", "잘못 퍼지 20%", "잘못 둘 다", "잘못 10% 증산"]
VERDICTS = ["미리 맞힘", "늦게 알림", "놓침", "판정 못 함", "안 멈춤, 감산 뒤 경보 남음", "헛경보", "정지 없음 맞힘"]
OLD_NAMES = {"감산 뒤 경보가 남음": "안 멈춤, 감산 뒤 경보 남음"}  # live/forecast.py 의 이름이 바뀌기 전에 돌린 기록도 같은 판정으로 센다

rows, points = [], []
for f in sorted((HERE / "runs").glob("*_u*_s*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    stop = r.get("stopped") or {}
    P = [p for p in r.get("points", []) if p[3]]  # ready: 기록이 4시간 쌓여 예측을 낸 점
    end, horizon = r.get("end_h"), r.get("horizon")
    judged = [p for p in P if p[0] <= end - horizon] if P else []
    # about.json 의 alarm_time: 판정에 쓰는 점(끝에서 8시간 전까지) 가운데 모델 경보가 켜진 비율. 안 멈춘 운전만
    alarm_time = sum(bool(p[2]) for p in judged) / len(judged) if judged and not stop else None
    # 정지 8~4시간 전에 모델 경보가 켜져 있었나(about 의 alarm_before, judge 의 "미리 맞힘"과 같은 창)
    before = None
    if stop.get("kind") == "shutdown":
        before = any(p[2] and horizon / 2 <= stop["hours"] - p[0] <= horizon for p in P if p[0] <= stop["hours"])
    rows.append({"카드 선택": r["choice"], "호기": r["unit"], "시드": r["seed"], "실패이유": r["error"] or None,
                 "결과": "정지" if stop.get("kind") == "shutdown" else ("발산" if stop else "48시간까지 안 멈춤"),
                 "정지시각_h": stop.get("hours"), "정지사유": stop.get("message"), "압력경보_h": r.get("pressure_alarm_at"),
                 "감산시작_h": r.get("cut_at"), "모델첫경보_h": r.get("model_alarm_at"), "판정": r.get("verdict"),
                 "정지8~4h전_경보": before, "경보켜진비율": alarm_time, "판정창_점수": len(judged), "끝_h": end,
                 "비교운전": r.get("reference_kind"), "비교운전_정지_h": (r.get("reference_stopped") or {}).get("hours"), "계산초": r.get("sec")})
    points += [{"카드 선택": r["choice"], "호기": r["unit"], "시드": r["seed"], "시각_h": p[0], "확률": p[1], "경보": p[2]} for p in P]

if rows:
    t, points = pd.DataFrame(rows), pd.DataFrame(points)
    t["판정"] = t["판정"].replace(OLD_NAMES)
    points.to_csv(HERE / "운전별_예측점.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    t.sort_values(["카드 선택", "호기", "시드"]).to_csv(HERE / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
else:
    print("runs/ 에 운전 기록이 없어 저장된 운전별_결과.csv 와 운전별_예측점.csv 를 읽는다")
    t, points = (pd.read_csv(HERE / name, encoding="utf-8-sig") for name in ("운전별_결과.csv", "운전별_예측점.csv"))

print("== 시드 찾기: 대표 사고 카드, 정지 8~4h 전 경보가 있던 운전 수 (about.json: 16회 중 정지 16, 미리 경보 3)")
rep = t[t["카드 선택"] == ORDER[0]]
for name, s in (("1~4", [1, 2, 3, 4]), ("7001~7004", SEEDS)):
    x = rep[rep["시드"].isin(s)]
    print(f"시드 {name}: {len(x)}회, 정지 {(x['결과'] == '정지').sum()}, 미리 경보 {int(x['정지8~4h전_경보'].sum())}, 판정 미리 맞힘 {(x['판정'] == '미리 맞힘').sum()}")

for choice in ("늦게 1시간", "늦게 4시간"):
    for name, s in (("1~4", [1, 2, 3, 4]), ("7001~7004", SEEDS)):
        x = t[(t["카드 선택"] == choice) & t["시드"].isin(s)]
        print(f"{choice} 시드 {name}: {len(x)}회, 정지 {(x['결과'] == '정지').sum()}, 경보 켜진 비율 평균 {x['경보켜진비율'].mean():.4f}")

full = t.copy()  # 경계 실험(시드 20개)은 맨 아래에서 따로 센다
t = t[t["시드"].isin(SEEDS)]
base = t[t["카드 선택"] == ORDER[0]].set_index(["호기", "시드"])["정지시각_h"]
summary = []
for choice in ORDER:
    x = t[t["카드 선택"] == choice]
    stops = x[x["결과"] == "정지"]
    diff = (stops.set_index(["호기", "시드"])["정지시각_h"] - base).dropna()
    cut_before_stop = x["감산시작_h"].notna().sum()
    summary.append({"카드 선택": choice, "운전": len(x), "실패": x["실패이유"].notna().sum(), "정지": len(stops),
                    "정지시각_중앙값": stops["정지시각_h"].median(), "정지시각_최소": stops["정지시각_h"].min(), "정지시각_최대": stops["정지시각_h"].max(),
                    "손대지않음_대비_정지시각차_최소": diff.min() if len(diff) else None, "손대지않음_대비_정지시각차_최대": diff.max() if len(diff) else None,
                    "압력경보_중앙값": x["압력경보_h"].median(), "압력경보_최소": x["압력경보_h"].min(), "압력경보_최대": x["압력경보_h"].max(),
                    "감산이_들어간_운전": cut_before_stop, "정지8~4h전_경보": int(x["정지8~4h전_경보"].fillna(False).sum()),
                    "경보켜진비율_평균(안멈춘운전)": x["경보켜진비율"].mean(), "경보켜진비율_최소": x["경보켜진비율"].min(), "경보켜진비율_최대": x["경보켜진비율"].max(),
                    **{f"판정_{v}": (x["판정"] == v).sum() for v in VERDICTS}})
s = pd.DataFrame(summary)
other = set(t["판정"]) - set(VERDICTS)
assert not other, f"목록에 없는 판정: {other}"
assert (s[[f"판정_{v}" for v in VERDICTS]].sum(axis=1) == s["운전"]).all(), "판정 합이 운전 수와 다름"
assert (s["운전"] == 16).all() and (s["실패"] == 0).all()
s.to_csv(HERE / "요약표.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
pd.set_option("display.width", 250, "display.max_columns", 40)
print("\n== 카드 선택별 (시드 7001~7004 x 호기 1~4 = 16회)")
print(s.T.to_string())

print("\n== 재현 대조 (about.json screen.cards)")
about = {"대표 사고(손대지 않음)": (16, 3, None), "늦게 1시간": (0, None, 0.72), "늦게 4시간": (0, None, 0.67), "잘못 10% 증산": (16, 0, None)}
for choice, (stops, before, at) in about.items():
    r = s.set_index("카드 선택").loc[choice]
    got_at = None if pd.isna(r["경보켜진비율_평균(안멈춘운전)"]) else round(r["경보켜진비율_평균(안멈춘운전)"], 2)
    ok = r["정지"] == stops and (before is None or r["정지8~4h전_경보"] == before) and got_at == at
    print(f"{choice}: about 정지 {stops}, 미리 경보 {before}, alarm_time {at} | 다시 돌림 정지 {r['정지']}, 미리 경보 {r['정지8~4h전_경보']}, 경보 켜진 비율 {got_at} -> {'같음' if ok else '다름'}")

print("\n== 경보에서 정지까지 (손대지 않은 운전): ", (t[t["카드 선택"] == ORDER[0]]["정지시각_h"] - t[t["카드 선택"] == ORDER[0]]["압력경보_h"]).describe().round(2).to_dict())
for choice in ("늦게 8시간", "늦게 12시간"):
    x = t[t["카드 선택"] == choice]
    print(choice, "감산 들어간 운전", x["감산시작_h"].notna().sum(), "| 감산 시각 - 손대지 않은 정지 시각:",
          (x.set_index(["호기", "시드"])["압력경보_h"] + int(choice.split()[1][:-2]) - base).round(2).describe().round(2).to_dict())

# ---- 경계 실험: 손대지 않음 + 경보 뒤 4~8시간 감산 30%, 호기 1~4 x 시드 20개 = 80회씩
SEEDS20 = [7001, 7002, 7003, 7004, *range(40001, 40017)]
B_ORDER = ["대표 사고(손대지 않음)", *(f"감산 경보 {h}시간 뒤" for h in (4, 5, 6, 7, 8))]
b = full[full["카드 선택"].isin(B_ORDER) & full["시드"].isin(SEEDS20)]
none = b[b["카드 선택"] == B_ORDER[0]].set_index(["호기", "시드"])
out, by_unit = [], []
for choice in B_ORDER:
    x = b[b["카드 선택"] == choice]
    stops = x[x["결과"] == "정지"]
    diff = stops.set_index(["호기", "시드"])["정지시각_h"] - none["정지시각_h"]
    out.append({"조건": choice, "운전": len(x), "실패": x["실패이유"].notna().sum(), "정지": len(stops),
                "멈춘_시드_수": stops["시드"].nunique(), "모든_호기가_멈춘_시드_수": int((x.groupby("시드")["결과"].apply(lambda r: (r == "정지").all())).sum()),
                "정지시각_최소": stops["정지시각_h"].min(), "정지시각_중앙값": stops["정지시각_h"].median(), "정지시각_최대": stops["정지시각_h"].max(),
                "손대지않음_대비_최소": diff.min(), "손대지않음_대비_최대": diff.max(),
                "감산이_들어간_운전": x["감산시작_h"].notna().sum(), "압력경보_최소": x["압력경보_h"].min(), "압력경보_최대": x["압력경보_h"].max(),
                **{f"판정_{v}": (x["판정"] == v).sum() for v in VERDICTS}})
    for unit, g in x.groupby("호기"):
        by_unit.append({"조건": choice, "호기": unit, "운전": len(g), "정지": (g["결과"] == "정지").sum(),
                        "정지시각_최소": g["정지시각_h"].min(), "정지시각_최대": g["정지시각_h"].max(),
                        "판정_미리맞힘": (g["판정"] == "미리 맞힘").sum()})
bs, bu = pd.DataFrame(out), pd.DataFrame(by_unit)
assert (bs["운전"] == 80).all() and (bs["실패"] == 0).all(), "80회가 다 있지 않음"
assert (bs[[f"판정_{v}" for v in VERDICTS]].sum(axis=1) == bs["운전"]).all()
assert (bu.groupby("조건", sort=False)["정지"].sum() == bs.set_index("조건")["정지"]).all(), "호기별 합 != 전체"
bs.to_csv(HERE / "경계_요약표.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
bu.to_csv(HERE / "경계_호기별.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
print("\n== 경계 실험 (호기 1~4 x 시드 20개 = 80회씩)")
print(bs.T.to_string())
print("\n== 경계 실험 호기별 (20회씩)")
print(bu.to_string(index=False))
print("\n손대지 않음 경보→정지(h):", (none["정지시각_h"] - none["압력경보_h"]).describe().round(2)[["min", "50%", "max"]].to_dict())

# ---- 감산을 시작한 때, 그대로 두었으면 정지까지 남았던 시간 (짝: 같은 호기·시드의 손대지 않은 운전). 묶음은 stage2/README.md "개입 결과"의 남은 시간 묶음과 같다
cut = b[b["감산시작_h"].notna()].set_index(["호기", "시드"])
assert len(cut) == 400 and none.index.is_unique, "감산 5조건 x 80회가 아님"
cut["남은시간_h"] = none["정지시각_h"].reindex(cut.index) - cut["감산시작_h"]
assert cut["남은시간_h"].notna().all() and (cut["남은시간_h"] > 0).all(), "짝이 없거나 정지 뒤에 감산함"
cut["정지함"] = cut["결과"] == "정지"
print("\n== 감산을 시작한 때 그대로 두었으면 정지까지 남았던 시간 (정지 / 운전)")
print(cut.groupby("카드 선택", sort=False)["남은시간_h"].describe()[["count", "min", "50%", "max"]].round(2).to_string())
print(cut.groupby(pd.cut(cut["남은시간_h"], [0, 2, 4, 48], labels=["2시간 이하", "2~4시간", "4시간 넘음"]), observed=False)["정지함"].agg(["sum", "count"]).to_string())
print("멈춘 운전의 남은 시간 최대:", round(cut.loc[cut["정지함"], "남은시간_h"].max(), 2), "| 안 멈춘 운전의 남은 시간 최소:", round(cut.loc[~cut["정지함"], "남은시간_h"].min(), 2))
late = points[points["카드 선택"].isin(B_ORDER[1:4]) & points["시드"].isin(SEEDS20) & (points["시각_h"] >= 20)]
print("안 멈춘 4·5·6시간 조건의 20시간 이후 모델 확률: 운전", late.groupby(["카드 선택", "호기", "시드"]).ngroups, "회, 최소", round(late["확률"].min(), 4))

# ---- 왜 stage2 보다 시한이 짧은가: 저장소 stage1 표에서 B 조성 세기만 다른 운전 (모두 8시간 시작, 냉각수 흔들림 없음, 손대지 않음)
table = HERE.parents[1] / "stage1" / "tables" / "runs.csv"
if not table.exists():  # 이 폴더만 저장소 밖으로 꺼내 돌릴 때. 저장소의 stage1/tables/runs.csv 를 이 폴더 안 repo/ 에 직접 복사해 둬야 읽힌다(repo/ 는 저장소에 없다)
    table = HERE / "repo" / "runs.csv"
r = pd.read_csv(table, encoding="utf-8-sig")
r = r[(r["a_loss_level"] == 1) & (r["other_idv"] == 2) & (r["cooling_swing"] == 0)]
print("\n== 저장소 stage1 runs.csv: A 상실 1.0 + B 조성 세기별, 압력 경보에서 정지까지(h)")
print((r["trip_h"] - r["first_alarm_h"]).groupby([r["other_idv_level"], r["unit"]]).agg(["count", "min", "max"]).round(2).to_string())
