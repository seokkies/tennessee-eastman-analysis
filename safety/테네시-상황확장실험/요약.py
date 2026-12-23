"""운전 결과를 표로 모은다. py 요약.py 로 돌린다.

runs/ 에 운전 기록(JSON)이 있으면 운전별_결과.csv(운전 1회 한 줄)를 새로 만들고, 없으면 저장된 CSV 를 읽는다.
카드 하나일 때의 결과는 옆 폴더 두 실험(테네시-카드실험, 테네시-환경카드실험)의 운전별_결과.csv 에서 읽어 견준다.
만드는 표: 요약표.csv (카드·감산·호기마다 한 줄), 감산크기_견주기.csv (같은 호기·시드에서 감산 크기만 다른 운전), 생산량_따라가기.csv (감산 뒤 시간마다 목표와 실제 생산량),
빠른감산_견주기.csv (같은 호기·시드·감산 시각에서 30%를 1·3·6시간 만에 줄인 운전과 원래대로 24시간에 걸쳐 줄인 운전)
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
KEY = ["카드", "감산", "호기", "시드"]
AFTER = (2, 4, 8, 12, 24)  # 감산 뒤 몇 시간에 생산량을 볼지. 그 시각까지 1시간 평균
AFTER_FAST = (1, 2, 3, 4, 6, 8, 12, 24)  # 빨리 줄인 운전은 앞쪽을 더 촘촘히 본다
SLOW = 24  # 원래 제어기가 30%를 내리는 데 걸리는 시간(h)
TRIP = 3000
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)


def hour_mean(series, at):
    """0.1시간 간격 기록에서 at 시각까지 1시간 평균. 그때까지 기록이 없으면 빈칸"""
    end = round(at * 10)
    return sum(series[end - 10:end]) / 10 if end <= len(series) else None


def parts_at(r, key):
    """같은 호기·시드·시각에 30%를 24시간에 걸쳐 줄인 운전과 기록(key)이 처음 달라지는 때(감산 뒤 h). 그 운전이 runs/ 에 없으면 빈칸, 끝까지 같으면 inf"""
    fast = r.get("ramp", SLOW) != SLOW
    twin = HERE / "runs" / (r["name"].replace(f"감산 {r['cut']}%", "감산 30%").replace(f" {r['ramp']}시간 만에" if fast else "", "") + ".json")
    if (r["cut"] in (0, 30) and not fast) or r["cut_at"] is None or not twin.exists():
        return None
    b = json.loads(twin.read_text(encoding="utf-8"))
    first = 1 if key == "target" else 0  # 목표는 0.1시간부터, 압력은 0시간부터 0.1시간 간격
    # 상황 4의 빠른 운전은 멈추지 않고 짝은 멈추기도 한다. 그때는 겹치는 데까지만 본다
    return next(((i + first) / 10 - r["cut_at"] for i, (x, y) in enumerate(zip(r[key], b[key])) if x != y), float("inf") if len(r[key]) == len(b[key]) else None)


rows = []
for f in sorted((HERE / "runs").glob("*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    row = {"카드": r["card"], "감산": r["act"], "호기": r["unit"], "시드": r["seed"], "운전시간_h": r["hours"], "때_%": r["fouling"], "감산크기_%": r["cut"], "경보뒤_h": r["after"], "실패이유": r["error"] or None}
    if not r["error"]:
        stop = r["stopped"] or {}
        assert stop.get("kind") != "error", f"{f.name}: 계산 발산"
        row |= {"결과": "정지" if stop else "끝까지 안 멈춤", "정지시각_h": stop.get("hours"), "정지사유": stop.get("message"), "압력경보_h": r["pressure_alarm_at"], "감산시작_h": r["cut_at"],
                "모델첫경보_h": r["model_alarm_at"], "판정": r["verdict"], "최고압력_kPa": r["peak"], "최고압력_h": r["peak_at"],
                "사고전압력_kPa": sum(r["pressure"][20:81]) / 61, "응축기밸브_사고전_%": r["before"]["separator_cooling_water_valve"], "응축기밸브_최대_%": r["valve_max"], "끝1시간압력_kPa": sum(r["pressure"][-10:]) / 10,
                "사고전생산량_m3/h": r["rate_before"], "끝1시간생산량_%": sum(r["production"][-10:]) / 10, "끝목표_%": r["target"][-1], "비교운전_정지_h": (r["reference_stopped"] or {}).get("hours"), "계산초": r["sec"],
                "30%와_목표가_갈라짐_감산뒤_h": parts_at(r, "target"), "30%와_압력이_갈라짐_감산뒤_h": parts_at(r, "pressure"),
                "감산걸린시간_h": r.get("ramp", SLOW) if r["cut"] else None}
        if r["cut_at"]:
            down = [i for i, x in enumerate(r["production"]) if i / 10 >= r["cut_at"]]  # 6분 평균이 처음 이 값 아래로 간 때
            row |= {f"생산량_{x}%까지_감산뒤_h": next(((i + 1) / 10 - r["cut_at"] for i in down if r["production"][i] <= x), None) for x in (90, 80, 75)}
        if "levels" in r and r["cut_at"]:  # 액위는 0.05시간 간격
            for c, korean in (("stripper_level", "스트리퍼액위"), ("separator_level", "분리기액위"), ("reactor_level", "반응기액위")):
                part = r["levels"][c][round(r["cut_at"] * 20):]
                row |= {f"{korean}_감산뒤최소_%": min(part), f"{korean}_감산뒤최대_%": max(part)}
        for h in sorted({*AFTER, *AFTER_FAST}) if r["cut_at"] else ():
            row |= {f"감산{h}h뒤_목표_%": hour_mean(r["target"], r["cut_at"] + h), f"감산{h}h뒤_생산량_%": hour_mean(r["production"], r["cut_at"] + h)}
    rows.append(row)
if rows:
    pd.DataFrame(rows).sort_values([*KEY, "운전시간_h"]).to_csv(HERE / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
else:
    print("runs/ 에 운전 기록이 없어 저장된 운전별_결과.csv 를 읽는다")
every = pd.read_csv(HERE / "운전별_결과.csv", encoding="utf-8-sig")
print(f"운전 {len(every)}회 = 끝남 {every['실패이유'].isna().sum()} + 실패 {every['실패이유'].notna().sum()} | 48시간 {(every['운전시간_h'] == 48).sum()}, 72시간 {(every['운전시간_h'] == 72).sum()}")
assert every["실패이유"].isna().all() and not every.duplicated([*KEY, "운전시간_h"]).any()
new = (every["감산걸린시간_h"].notna() & (every["감산걸린시간_h"] != SLOW)) | (every["경보뒤_h"] == 10)  # 상황 4. 10시간 뒤는 원래 속도도 이때 처음 돌렸다
fast = every[new].copy()
print(f"상황 1~3 {(~new).sum()}회(정지 {(every.loc[~new, '결과'] == '정지').sum()}), 상황 4(빨리 줄이기) {new.sum()}회(정지 {(fast['결과'] == '정지').sum()})")
whole, every = every, every[~new]  # 아래는 상황 1~3. 상황 4는 끝에서 따로 본다
other = every[every["정지사유"].notna() & (every["정지사유"] != "반응기 압력 높음")]
print(f"상황 1~3의 정지 사유: {every['정지사유'].value_counts().to_dict()}")
print(other[["카드", "감산", "호기", "시드", "정지시각_h", "정지사유", "감산시작_h", "최고압력_kPa", "최고압력_h"]].to_string(index=False))
t = every[every["운전시간_h"] == 48].copy()

# ---- 앞 두 실험의 저장본을 같은 이름으로 맞춘다
one = pd.read_csv(HERE.parent / "테네시-카드실험" / "운전별_결과.csv", encoding="utf-8-sig")
one["감산"] = one["카드 선택"].map({"대표 사고(손대지 않음)": "손대지 않음", "늦게 1시간": "경보 1시간 뒤 감산 30%", **{f"감산 경보 {h}시간 뒤": f"경보 {h}시간 뒤 감산 30%" for h in (4, 5, 6, 7, 8)}})
one = one[one["감산"].notna() & (one["시드"] >= 7001)].assign(카드="카드 없음")
two = pd.read_csv(HERE.parent / "테네시-환경카드실험" / "운전별_결과.csv", encoding="utf-8-sig")
two = two[two["카드"].isin(["한여름", "때가 낀 설비"]) & (two["상황"] != "사고 없음")].rename(columns={"응축기냉각밸브_최대": "응축기밸브_최대_%"})
two["카드"] = two["카드"].replace({"때가 낀 설비": "때 12.5%"})
two["감산"] = two["상황"].map(lambda x: re.sub(r"대표 사고, (경보 \d시간 뒤 감산)", r"\1 30%", x).replace("대표 사고, ", ""))
old = pd.concat([one, two], ignore_index=True)[[*KEY, "결과", "정지시각_h", "정지사유", "압력경보_h", "감산시작_h", "모델첫경보_h", "판정", "최고압력_kPa", "응축기밸브_최대_%"]]
old["결과"] = old["결과"].replace({"48시간까지 안 멈춤": "끝까지 안 멈춤"})
assert not old.duplicated(KEY).any()

print("\n== 앞 실험과 같은 운전인지: 겹치는 운전 가운데 저장본과 같은 회수 (최고 압력은 저장본에 있는 것만)")
m = t.merge(old, on=KEY, suffixes=("", "_앞"))
for (card, act), g in m.groupby(["카드", "감산"], sort=False):
    same = {c: int(((g[c] == g[c + "_앞"]) | (g[c].isna() & g[c + "_앞"].isna())).sum()) for c in ("결과", "정지시각_h", "압력경보_h", "감산시작_h", "모델첫경보_h", "판정")}
    print(f"{card}, {act} {len(g)}회: {same}, 최고 압력 {((g['최고압력_kPa'] - g['최고압력_kPa_앞']).abs() < 1e-3).sum()}/{g['최고압력_kPa_앞'].notna().sum()}")
    assert set(same.values()) == {len(g)}
print(f"모두 {len(m)}회")
assert ((m["최고압력_kPa"] - m["최고압력_kPa_앞"]).abs().dropna() < 1e-3).all()
hands = pd.concat([t, old]).drop_duplicates(KEY).query("감산 == '손대지 않음'").set_index(["카드", "호기", "시드"])["정지시각_h"]
gap = (t["비교운전_정지_h"] - hands.reindex(pd.MultiIndex.from_frame(t[["카드", "호기", "시드"]])).to_numpy())[t["감산크기_%"] > 0]
print(f"감산 운전 옆에서 서버가 같이 돌린 '손대지 않았다면' 운전과 따로 돌린 운전의 정지 시각 차이: {gap.notna().sum()}쌍(짝 없음 {gap.isna().sum()}), 최대 {gap.abs().max():.4f}h")
assert gap.abs().max() < 1e-6


def span(x, digits=2):
    x = x.dropna()
    return "-" if x.empty else f"{x.median():.{digits}f} ({x.min():.{digits}f}~{x.max():.{digits}f})"


def line(x):
    stopped = x["결과"] == "정지"
    return {"시드수": x["시드"].nunique(), "운전": len(x), "정지": int(stopped.sum()), "압력이_아닌_까닭으로_정지": int((x["정지사유"].notna() & (x["정지사유"] != "반응기 압력 높음")).sum()), "정지시각_h": span(x["정지시각_h"]), "경보에서_정지까지_h": span(x["정지시각_h"] - x["압력경보_h"]),
            "감산전에_멈춤": int((stopped & x["감산시작_h"].isna()).sum()) if x["감산"].iloc[0] != "손대지 않음" else "-",
            "안멈춘운전_최고압력_kPa": span(x.loc[~stopped, "최고압력_kPa"], 1), "안멈춘운전_최고압력_h": span(x.loc[~stopped, "최고압력_h"], 1), "안멈춘운전_끝1시간압력_kPa": span(x.loc[~stopped, "끝1시간압력_kPa"], 1),
            "응축기밸브_최대_%": span(x["응축기밸브_최대_%"], 1), "응축기밸브_100%_운전": int((x["응축기밸브_최대_%"] >= 99.95).sum())}


# ---- 요약표: 이번 운전에 앞 실험의 카드 하나짜리 결과를 나란히 둔다
both = pd.concat([t.assign(출처="이번"), fast.assign(출처="이번"), old.assign(출처="앞 실험")], ignore_index=True)
s = pd.DataFrame([{"출처": src, "카드": card, "감산": act, "호기": unit, **line(g)} for (src, card, act, unit), g in both.groupby(["출처", "카드", "감산", "호기"], sort=False)])
s = s.sort_values(["출처", "카드", "호기", "감산"])
s.to_csv(HERE / "요약표.csv", index=False, encoding="utf-8-sig")
for src, g in s.groupby("출처"):
    print(f"\n== [{src}] 카드·호기·감산마다")
    print(g.drop(columns="출처").to_string(index=False))

# 손대지 않은 정지 시각. 시드를 늘릴 때 손대지 않은 운전을 따로 돌리지 않은 때 5~10% 는, 감산 운전 옆에서 서버가 같이 돌린 "손대지 않았다면" 운전의 값을 쓴다 (위에서 둘이 같은 것을 확인했다)
alone = pd.concat([t, old]).drop_duplicates(KEY)
alone["정지"] = alone["정지시각_h"].where(alone["감산"] == "손대지 않음", alone["비교운전_정지_h"])
alone = alone.dropna(subset="정지").drop_duplicates(["카드", "호기", "시드"]).set_index(["호기", "시드", "카드"])[["정지", "압력경보_h"]].unstack("카드")
print("\n== 손대지 않았을 때 정지 시각(h), 경보에서 정지까지(h), 같은 호기·시드의 다른 카드와의 차이(h, 빼기가 빨리 멈춘 쪽)")
for card, units in (("한여름 + 때 12.5%", (1, 3, 4)), *((f"때 {x}%", (4,)) for x in ("2.5", "5", "7.5", "10", "12.5"))):
    for u in units:
        x = alone.loc[u]
        x = x[x["정지", card].notna()]
        diff = {other: x["정지", card] - x["정지", other] for other in (("카드 없음", "한여름", "때 12.5%") if "한여름" in card else ("카드 없음",))}
        print(f"{card} {u}호기, 시드 {len(x)}개: 정지 {span(x['정지', card])}, 경보에서 {span(x['정지', card] - x['압력경보_h', card])} | " + ", ".join(f"{k}과 차이 {span(d)} (0.5시간 넘게 빠름 {(d < -0.5).sum()}회)" for k, d in diff.items()))

print("\n== 사고 전(2~8시간) 응축기 냉각수 밸브 평균(%)과 반응기 압력 평균(kPa)")
print(t.drop_duplicates(["카드", "호기", "시드"]).groupby(["카드", "호기"])[["응축기밸브_사고전_%", "사고전압력_kPa"]].agg(["count", "mean", "min", "max"]).round(1).to_string())
print("\n== 앞 두 실험에서 멈춘 까닭:", old["정지사유"].value_counts().to_dict())

g = t[(t["카드"] == "한여름 + 때 12.5%") & (t["호기"] == 1)].merge(old[(old["카드"] == "한여름") & (old["호기"] == 4)], on=["감산", "시드"], suffixes=("", "_앞"))
same = ((g["정지시각_h"] == g["정지시각_h_앞"]) | (g["정지시각_h"].isna() & g["정지시각_h_앞"].isna())) & ((g["최고압력_kPa"] - g["최고압력_kPa_앞"]).abs() < 1e-3)
print(f"\n== 1호기에 두 카드 = 4호기에 한여름만 (응축기 열전달 저하가 둘 다 12.5%): 같은 감산·시드 {len(g)}쌍 가운데 정지 시각과 최고 압력이 같은 것 {same.sum()}쌍")

print("\n== 시드 4개에서 갈렸는데(모두도 0도 아님) 늘리지 않은 조건")
split = s[(s["출처"] == "이번") & (s["시드수"] < 20) & (s["정지"] > 0) & (s["정지"] < s["운전"])]
print(split[["카드", "감산", "호기", "운전", "정지"]].to_string(index=False) if len(split) else "없음")

print("\n== 48시간까지 안 멈춘 운전을 72시간까지")
long = every[every["운전시간_h"] == 72]
if len(long):
    print(pd.DataFrame([{"카드": c, "감산": a, "호기": u, **line(g)} for (c, a, u), g in long.groupby(["카드", "감산", "호기"], sort=False)]).to_string(index=False))

# ---- 감산 크기: 같은 카드·호기·시드·시각에서 30% 와 견준다. 30% 는 이번에 다시 돌린 것이 없으면 앞 실험 저장본을 쓴다
print("\n== 감산 크기만 다른 운전을 같은 호기·시드의 30% 와 견줌")
c = t[t["감산크기_%"].isin([10, 20, 40, 50])].copy()
base = pd.concat([t, old]).drop_duplicates(KEY).set_index(KEY)
at30 = base.reindex(pd.MultiIndex.from_frame(c.assign(감산=c["감산"].str.replace(r"\d+%", "30%", regex=True))[KEY]))
c["30%_결과"], c["30%_정지시각_h"], c["30%_최고압력_kPa"] = at30["결과"].to_numpy(), at30["정지시각_h"].to_numpy(), at30["최고압력_kPa"].to_numpy()
c["정지시각차_h"] = c["정지시각_h"] - c["30%_정지시각_h"]
c["최고압력차_kPa"] = c["최고압력_kPa"] - c["30%_최고압력_kPa"]
c[[*KEY, "결과", "정지시각_h", "30%_결과", "30%_정지시각_h", "정지시각차_h", "최고압력_kPa", "30%_최고압력_kPa", "최고압력차_kPa"]].to_csv(HERE / "감산크기_견주기.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
print(pd.DataFrame([{"카드": k[0], "감산": k[1], "호기": k[2], "운전": len(g), "정지": (g["결과"] == "정지").sum(), "30%_짝이_있는_운전": g["30%_결과"].notna().sum(), "그중_정지": (g["30%_결과"].notna() & (g["결과"] == "정지")).sum(), "30%로는_정지": (g["30%_결과"] == "정지").sum(), "정지시각이_30%와_같음": (g["정지시각차_h"] == 0).sum(),
                     "정지시각차_h": span(g["정지시각차_h"], 3), "최고압력차_kPa": span(g["최고압력차_kPa"], 3)} for k, g in c.groupby(["카드", "감산", "호기"], sort=False)]).to_string(index=False))

print("\n== 감산 10%·20%")
for size in (10, 20):
    g = t[(t["감산크기_%"] == size)]
    late = g["정지시각_h"] - g["비교운전_정지_h"]
    print(f"{size}% {len(g)}회: 정지 {(g['결과'] == '정지').sum()}, 정지 시각 {span(g['정지시각_h'])}h, 손대지 않았을 때보다 {span(late)}h 늦음 | 안 멈춘 운전의 끝 1시간 평균 압력 {span(g.loc[g['결과'] != '정지', '끝1시간압력_kPa'], 1)}")
g = t[(t["감산크기_%"] == 30) & (t["카드"] == "카드 없음") & (t["경보뒤_h"] <= 6)]
print(f"견줄 30%, 카드 없음, 경보 1·4·6시간 뒤 {len(g)}회: 정지 {(g['결과'] == '정지').sum()}, 끝 1시간 평균 압력 {span(g['끝1시간압력_kPa'], 1)}")
g = c[c["감산크기_%"] >= 40]
print(f"40·50% {len(g)}회: 정지 {(g['결과'] == '정지').sum()}, 같은 시드의 30%와 결과가 같음 {(g['결과'] == g['30%_결과']).sum()}, 정지 시각까지 같음 {(g['정지시각차_h'] == 0).sum()}")

print("\n== 30% 운전과 생산 목표·압력 기록(0.1시간 간격)이 처음 달라진 때, 감산 뒤 h. inf 는 멈출 때까지 똑같음. 30% 를 이번에 같이 돌린 운전만")
g = t[t["30%와_목표가_갈라짐_감산뒤_h"].notna()].groupby("감산크기_%")
print(pd.DataFrame({"운전": g.size(), **{f"{x}_{how}": g[f"30%와_{x}_갈라짐_감산뒤_h"].agg(how).round(2) for x in ("목표가", "압력이") for how in ("min", "max")}}).to_string())

print("\n== 감산했는데 압력으로 멈춘 운전: 멈출 때 제어기의 생산 목표와 마지막 1시간 실제 생산량(%)")
for (card, act), g in t[t["감산시작_h"].notna() & (t["정지사유"] == "반응기 압력 높음") & t["카드"].isin(["카드 없음", "때 12.5%"])].groupby(["카드", "감산"], sort=False):
    print(f"{card}, {act} {len(g)}회: 목표 {span(g['끝목표_%'], 1)}, 실제 {span(g['끝1시간생산량_%'], 1)}, 감산에서 정지까지 {span(g['정지시각_h'] - g['감산시작_h'])}h")

# ---- 생산량이 목표를 얼마나 빨리 따라가나
print("\n== 감산 뒤 시간마다 제어기의 목표와 실제 생산량 (사고 전 평균 = 100%, 그 시각까지 1시간 평균, 운전들의 평균)")
rows = []
for (card, act), g in t[t["감산시작_h"].notna()].groupby(["카드", "감산"], sort=False):
    for h in AFTER:
        want, got = g[f"감산{h}h뒤_목표_%"], g[f"감산{h}h뒤_생산량_%"]
        if got.notna().any():
            rows.append({"카드": card, "감산": act, "감산뒤_h": h, "운전": len(g), "그때까지_돈_운전": got.notna().sum(), "목표_%": want.mean(), "생산량_%": got.mean(), "생산량_최소_%": got.min(), "생산량_최대_%": got.max()})
for (card, act), g in fast[fast["감산시작_h"].notna()].groupby(["카드", "감산"], sort=False):
    for h in AFTER_FAST:
        want, got = g[f"감산{h}h뒤_목표_%"], g[f"감산{h}h뒤_생산량_%"]
        if got.notna().any():
            rows.append({"카드": card, "감산": act, "감산뒤_h": h, "운전": len(g), "그때까지_돈_운전": got.notna().sum(), "목표_%": want.mean(), "생산량_%": got.mean(), "생산량_최소_%": got.min(), "생산량_최대_%": got.max()})
follow = pd.DataFrame(rows)
follow.to_csv(HERE / "생산량_따라가기.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
print(follow[follow["카드"].isin(["카드 없음", "때 12.5%"])].round(1).to_string(index=False))

# ---- 상황 4: 30%를 더 빨리 줄이면
print("\n== 상황 4: 감산 30%를 1·3·6시간 만에 줄인 운전과, 같은 호기·시드·감산 시각에 원래대로(24시간에 걸쳐) 줄인 운전")
slow = pd.concat([t, fast[fast["감산걸린시간_h"] == SLOW], old]).drop_duplicates(KEY)
slow = slow[slow["감산"].str.fullmatch(r"경보 \d+시간 뒤 감산 30%")].copy()
slow["경보뒤_h"], slow["감산걸린시간_h"] = slow["감산"].str.extract(r"경보 (\d+)시간")[0].astype(float), SLOW
f = fast[fast["감산걸린시간_h"] != SLOW]
tested = f[["카드", "호기", "경보뒤_h"]].drop_duplicates()
every4 = pd.concat([f, slow.merge(tested, on=["카드", "호기", "경보뒤_h"])], ignore_index=True)
rows = []
for (card, unit, after, ramp), g in every4.groupby(["카드", "호기", "경보뒤_h", "감산걸린시간_h"]):
    ok, why = g[g["결과"] != "정지"], g["정지사유"].value_counts().to_dict()
    rows.append({"카드": card, "호기": unit, "경보뒤_h": after, "줄이는_시간_h": ramp, "운전": len(g), "정지": len(g) - len(ok), "까닭": why or "-", "정지시각_h": span(g["정지시각_h"]), "감산에서_정지까지_h": span(g["정지시각_h"] - g["감산시작_h"]),
                 "안멈춘_최고압력": span(ok["최고압력_kPa"], 1), "안멈춘_끝1시간압력": span(ok["끝1시간압력_kPa"], 1), "안멈춘_스트리퍼액위_최대": span(ok["스트리퍼액위_감산뒤최대_%"], 1), "안멈춘_스트리퍼액위_최소": span(ok["스트리퍼액위_감산뒤최소_%"], 1),
                 "안멈췄는데_스트리퍼액위_100%넘음": int((ok["스트리퍼액위_감산뒤최대_%"] > 100).sum()) if ramp != SLOW else "-"})
print(pd.DataFrame(rows).to_string(index=False))
print(f"빨리 줄인 {len(f)}회: 정지 {(f['결과'] == '정지').sum()}, 안 멈춘 운전의 스트리퍼 액위 최대 {f.loc[f['결과'] != '정지', '스트리퍼액위_감산뒤최대_%'].max():.1f}%, 멈춘 운전의 최대 {span(f.loc[f['결과'] == '정지', '스트리퍼액위_감산뒤최대_%'], 1)}%")
print("줄이는 시간마다 (운전, 정지):", {f"{int(ramp)}시간": (len(g), int((g["결과"] == "정지").sum())) for ramp, g in f.groupby("감산걸린시간_h")}, f"| 안 멈췄는데 스트리퍼 액위가 100%를 넘은 운전 {((f['결과'] != '정지') & (f['스트리퍼액위_감산뒤최대_%'] > 100)).sum()}회")
print("상황 4의 정지 사유:", fast.groupby("감산걸린시간_h")["정지사유"].value_counts().to_dict())
odd = f[f["정지사유"].notna()]
print(odd[["카드", "감산", "호기", "시드", "정지시각_h", "정지사유", "감산시작_h", "끝목표_%", "끝1시간생산량_%", "최고압력_kPa", "최고압력_h", "스트리퍼액위_감산뒤최소_%", "스트리퍼액위_감산뒤최대_%"]].round(2).to_string(index=False))

pair = f.merge(slow, on=["카드", "호기", "시드", "경보뒤_h"], how="left", suffixes=("", "_24h"))
pair["짝"] = pair["결과"] + " / 24시간: " + pair["결과_24h"].fillna("짝 없음")
print("\n같은 호기·시드·감산 시각끼리 (빠른 감산 / 원래 감산)")
print(pair.groupby(["카드", "호기", "경보뒤_h", "감산걸린시간_h"])["짝"].value_counts().unstack(fill_value=0).to_string())
pair[["카드", "호기", "시드", "경보뒤_h", "감산걸린시간_h", "감산시작_h", "결과", "정지시각_h", "정지사유", "최고압력_kPa", "끝1시간압력_kPa", "결과_24h", "정지시각_h_24h", "정지사유_24h", "최고압력_kPa_24h", "끝1시간압력_kPa_24h"]].to_csv(HERE / "빠른감산_견주기.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
both4 = pair["감산시작_h_24h"].notna()
print(f"감산 시각이 같음 {(pair['감산시작_h'] == pair['감산시작_h_24h'])[both4].sum()}/{both4.sum()}쌍 | 압력 기록이 짝과 처음 달라진 때(감산 뒤 h, 짝이 runs/ 에 있는 {f['30%와_압력이_갈라짐_감산뒤_h'].notna().sum()}회): {span(f['30%와_압력이_갈라짐_감산뒤_h'])}")
assert (pair["감산시작_h"] == pair["감산시작_h_24h"])[both4].all() and not (f["30%와_압력이_갈라짐_감산뒤_h"] < 0).any()

won, lost = pair["결과"] != "정지", pair["결과_24h"] == "정지"
print(f"짝이 있는 {both4.sum()}쌍: 원래 감산이 멈춤 {lost.sum()} | 원래 감산은 멈췄는데 빠른 감산은 안 멈춤 {(won & lost).sum()}, 둘 다 멈춤 {(~won & lost).sum()}, 둘 다 안 멈춤 {(won & ~lost & both4).sum()}, 빠른 감산만 멈춤 {(~won & ~lost & both4).sum()}")
left = f["비교운전_정지_h"] - f["감산시작_h"]
print("감산을 시작한 때, 손대지 않으면 몇 시간 뒤에 멈추나 (최소~최대):", {f"{card}, 경보 {after:g}시간 뒤": f"{x.min():.1f}~{x.max():.1f}" for (card, after), x in left.groupby([f["카드"], f["경보뒤_h"]])})
print("\n실제 생산량이 목표를 따라간 속도 (목표는 줄이는 시간의 1/3·2/3·5/6 지점에 90·80·75%)")
print(pd.DataFrame([{"카드": c, "줄이는_시간_h": r, "운전": len(g), **{f"실제_{x}%까지_h": span(g[f"생산량_{x}%까지_감산뒤_h"], 1) for x in (90, 80, 75)}} for (c, r), g in f[f["결과"] != "정지"].groupby(["카드", "감산걸린시간_h"])]).to_string(index=False))
print(follow[follow["감산"].str.contains("만에")].round(1).to_string(index=False))
every = whole

# ---- 다른 방법: logs/ 의 줄에서 정지 수를 따로 세어 표와 맞춘다
print("\n== 로그에서 따로 센 정지 수")
seen = {}
for f in sorted((HERE / "logs").glob("*.log")):
    text = f.read_text(encoding="utf-8")
    print(f"{f.name}: {' / '.join(x for x in text.splitlines() if x.startswith('끝:'))}")
    for name, stop in re.findall(r"^\d+/\d+ (.+?_u\d_s\d+(?:_72h)?) (정지 [\d.]+h|정지 없음)", text, re.M):
        assert seen.get(name, stop) == stop, f"{name}: 로그끼리 다름"
        seen[name] = stop
count = {}
for name, stop in seen.items():
    card, act, unit, *rest = name.split("_")
    k = (card, act, int(unit[1:]), 72 if rest[-1] == "72h" else 48)
    n = count.setdefault(k, [0, 0])
    n[0] += 1
    n[1] += stop != "정지 없음"
table = {k: [len(g), int((g["결과"] == "정지").sum())] for k, g in every.groupby(["카드", "감산", "호기", "운전시간_h"])}
print(f"로그의 서로 다른 운전 {len(seen)}회, 정지 {sum(n[1] for n in count.values())}회 | 표 {len(every)}회, 정지 {(every['결과'] == '정지').sum()}회 | 조건 {len(count)}가지 가운데 같은 것 {sum(table.get(k) == n for k, n in count.items())}")
assert count == table
