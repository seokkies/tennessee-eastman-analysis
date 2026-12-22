"""운전별_결과.csv 로 요약표.csv 를 만들고, 결과.md 에 옮길 표를 찍는다. 실행: py 요약.py"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
runs = pd.read_csv(HERE / "운전별_결과.csv", dtype={"IDV": str})
runs["사고뒤정지_h"] = runs["정지시각"] - runs["사고시각"]
runs["경보뒤정지_h"] = runs["정지시각"] - runs["경보시각"]


def summarize(g):
    """운전 묶음 하나를 한 줄로 줄인다. 시간은 멈춘 운전만의 값이다."""
    stop = g[g["결과"] == "정지"]
    keep = g[g["결과"] == "기록 끝까지 안 멈춤"]
    reasons = stop["정지사유"].value_counts()
    row = {"운전": len(g), "정지": len(stop), "안멈춤": len(keep), "실패": (g["결과"] == "실패").sum(),
           "정지사유": ", ".join(f"{name} {n}" for name, n in reasons.items())}
    for name in ("사고뒤정지_h", "경보뒤정지_h"):
        row[name + "_중앙값"] = stop[name].median()
        row[name + "_최소"] = stop[name].min()
        row[name + "_최대"] = stop[name].max()
    left = stop["경보뒤정지_h"]
    row["정지_경보뒤_4시간초과"] = (left > 4).sum()
    row["정지_경보뒤_2~4시간"] = ((left > 2) & (left <= 4)).sum()
    row["정지_경보뒤_2시간이하"] = (left <= 2).sum()
    row["정지_경보없음"] = left.isna().sum()
    rang = keep[keep["경보시각"].notna()]
    row["안멈춤_경보울림"] = len(rang)
    row["안멈춤_사고부터경보_h_중앙값"] = (rang["경보시각"] - rang["사고시각"]).median()
    row["안멈춤_경보켜짐_h_중앙값"] = rang["사고뒤_경보켜짐_h"].median()
    row["안멈춤_경보켜짐_1시간초과"] = (rang["사고뒤_경보켜짐_h"] > 1).sum()
    row["안멈춤_끝12시간에도_경보"] = (rang["끝12h_경보켜짐_h"] > 0).sum()
    row["안멈춤_압력최대"] = keep["사고뒤_압력최대"].max()
    row["안멈춤_스트리퍼액위최소"] = keep["사고뒤_stripper_액위최소"].min()
    row["안멈춤_스트리퍼액위최대"] = keep["사고뒤_stripper_액위최대"].max()
    return row


rows = []
for (kind, idv), g in runs.groupby(["묶음", "IDV"], sort=False):
    for unit in (1, 2, 3, 4):
        rows.append({"묶음": kind, "IDV": idv, "호기": str(unit)} | summarize(g[g["호기"] == unit]))
    rows.append({"묶음": kind, "IDV": idv, "호기": "전체"} | summarize(g))
table = pd.DataFrame(rows)
table.to_csv(HERE / "요약표.csv", index=False, encoding="utf-8-sig", float_format="%.2f")

# 확인: 운전 수가 맞는지, 네 호기를 더하면 전체와 같은지
whole, units = table[table["호기"] == "전체"], table[table["호기"] != "전체"]
assert whole["운전"].sum() == units["운전"].sum() == len(runs)
assert (table["운전"] == table["정지"] + table["안멈춤"] + table["실패"]).all()
assert whole["정지"].sum() == units["정지"].sum() == runs["정지시각"].notna().sum()
buckets = ["정지_경보뒤_4시간초과", "정지_경보뒤_2~4시간", "정지_경보뒤_2시간이하", "정지_경보없음"]
assert (table[buckets].sum(axis=1) == table["정지"]).all()
assert (runs["사고전_압력최대"].max() < 3000) and runs["run_id"].is_unique

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 60)
print("운전", len(runs), "정지", runs["정지시각"].notna().sum(), "실패", (runs["결과"] == "실패").sum())
units = units.assign(칸=units["정지"].astype(str) + "/" + units["운전"].astype(str))
print(units.pivot(index=["묶음", "IDV"], columns="호기", values="칸").to_string())
print(table[table["정지"] > 0].drop(columns=["안멈춤_압력최대"]).round(2).to_string())
print(whole[["묶음", "IDV", "정지"] + [c for c in whole if c.startswith("안멈춤")]].round(2).to_string())
print("경보 울린 운전", runs["경보시각"].notna().sum(), "/", len(runs), " 사고 전에 경보가 켜진 운전", (runs["사고전_경보켜짐_h"] > 0).sum())
print(units.pivot(index=["묶음", "IDV"], columns="호기", values="안멈춤_경보울림").to_string())

# 결과.md 한계·주석에 옮기는 숫자
late = runs["끝12h_압력최대"] == runs["사고뒤_압력최대"]  # 사고 뒤 최고 압력이 마지막 12시간(60~72h)에 나온 운전
print("최고 압력이 마지막 12시간에 나온 운전", late.sum(), "/", len(runs), " 사고 가짓수", runs.loc[late, "IDV"].nunique())
print(runs[late].groupby("IDV").agg(운전=("run_id", "size"), 시드=("시드", "nunique")).sort_values("운전", ascending=False).to_string())
pre = runs["사고전_압력최대"] > 2708
print("사고 전(2시간~사고 시각) 압력이 2,708 kPa 를 한 번이라도 넘은 운전", pre.sum(), "/", len(runs),
      " 최대", runs["사고전_압력최대"].max(), " 사고 전 경보", (runs["사고전_경보켜짐_h"] > 0).sum())
rang = runs[runs["경보시각"].notna()]
print("경보가 켜진 시간 합이 1시간 넘는 운전", (rang["사고뒤_경보켜짐_h"] > 1).sum(), "/", len(rang))
print(rang[rang["IDV"] == "14"].assign(사고부터경보_h=lambda x: x["경보시각"] - x["사고시각"])[["run_id", "호기", "시드", "사고시각", "경보시각", "사고부터경보_h"]].round(2).to_string())
