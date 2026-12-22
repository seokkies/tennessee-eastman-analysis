"""운전별_결과.csv 를 읽어 표(요약표.csv)와 그림을 만든다. 어느 폴더에서 돌려도 이 파일 옆에 저장한다. 실행: py 분석.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 200, "display.max_rows", 300, "display.max_columns", 30)

HERE = Path(__file__).parent
CAUSES = ["D 밸브 고착", "E 밸브 고착", "D 유량계 오차", "E 유량계 오차"]
LATER, EARLIER, SAFE = "멈춤: 그대로 둘 때와 같거나 늦게", "멈춤: 그대로 둘 때보다 일찍", "기록 끝(72시간)까지 안 멈춤"
COLORS = {SAFE: "#2a78d6", LATER: "#e8a33d", EARLIER: "#c8452f"}

T = pd.read_csv(HERE / "운전별_결과.csv")
T["당김_h"] = T["기준_정지시각"] - T["정지시각"]            # 양수면 감산해서 더 일찍 멈췄다
T["남은시간_h"] = T["기준_정지시각"] - T["감산시각"]        # 그대로 두면 감산 시각부터 몇 시간 뒤에 멈추나
T["분류"] = T["결과"]
T.loc[T["결과"] == "정지", "분류"] = LATER
T.loc[(T["결과"] == "정지") & (T["당김_h"] > 0), "분류"] = EARLIER
T.loc[T["결과"] == "기록 끝까지 안 멈춤", "분류"] = SAFE

# 1. 운전 수가 맞는지
print("[운전 수] 계획 = 안 돌림 + 끝남 + 실패")
for way, g in T.groupby("방식", sort=False):
    skipped = g["결과"].str.startswith("안 돌림").sum()
    failed = (g["결과"] == "실패").sum()
    done = g["결과"].isin(["정지", "기록 끝까지 안 멈춤"]).sum()
    assert len(g) == skipped + done + failed
    print(f"  {way}: {len(g)} = {skipped} + {done} + {failed}")
pairs = T["감산전_같음"].dropna()  # collect.py 가 감산 시각까지의 기록을 기준 운전과 견준 결과. 감산한 운전에만 있다
print("  감산 전 기록이 기준 운전과 같은 운전:", (pairs == True).sum(), "/", len(pairs))
assert (pairs == True).all()

# 2. 감산을 시작한 때별 표. 정지 / 돌린 운전
C = T[T["방식"].isin(["감산 30%", "빠른 감산 30%"])].copy()
keys = ["방식", "시작기준", "시작지연_h", "원인"]
table = C.groupby(keys).agg(
    계획=("run_id", "size"),
    경보없음=("결과", lambda s: (s == "안 돌림: 경보 없음").sum()),
    감산전_정지=("결과", lambda s: (s == "안 돌림: 감산 전에 정지").sum()),
    돌린운전=("결과", lambda s: s.isin(["정지", "기록 끝까지 안 멈춤"]).sum()),
    정지=("결과", lambda s: (s == "정지").sum()),
    안멈춤=("분류", lambda s: (s == SAFE).sum()),
    늦게멈춤=("분류", lambda s: (s == LATER).sum()),
    일찍멈춤=("분류", lambda s: (s == EARLIER).sum()),
    당김중앙_h=("당김_h", "median")).reset_index()
assert (table["계획"] == table["경보없음"] + table["감산전_정지"] + table["돌린운전"]).all()
assert (table["돌린운전"] == table["안멈춤"] + table["늦게멈춤"] + table["일찍멈춤"]).all()
assert table["계획"].sum() == len(C)
table.to_csv(HERE / "요약표.csv",index=False, encoding="utf-8-sig", float_format="%.2f")
print("\n[요약표]\n", table.round(2).to_string(index=False))

print("\n[호기별 정지/돌린 운전, 빠른 감산]")
F = C[(C["방식"] == "빠른 감산 30%") & C["결과"].isin(["정지", "기록 끝까지 안 멈춤"])]
print(F.pivot_table(index=["시작기준", "시작지연_h", "원인"], columns="호기", values="결과",
                    aggfunc=lambda s: f"{(s == '정지').sum()}/{len(s)}").to_string())

print("\n[정지 사유]")
print(T[T["결과"].eq("정지")].groupby(["방식", "원인", "정지사유"], sort=False).size().to_string())
print("\n[감산 없음: 사고 뒤 경보, 경보 뒤 정지 (최소, 중앙, 최대)]")
B = T[T["방식"] == "감산 없음"].copy()
B["사고_경보"], B["경보_정지"], B["사고_정지"] = B["경보시각"] - B["사고시각"], B["정지시각"] - B["경보시각"], B["정지시각"] - B["사고시각"]
print("경보 없음", B["경보시각"].isna().sum(), "/", len(B))
print(B.groupby("원인", sort=False)[["사고_경보", "경보_정지", "사고_정지"]].agg(["min", "median", "max"]).round(2).to_string())

print("\n[안 멈춘 운전의 마지막 12시간]")
S = T[T["결과"] == "기록 끝까지 안 멈춤"]
print(S.filter(like="끝12h").join(S[["방식", "사고전_생산량평균"]]).groupby("방식").agg(["min", "max"]).round(1).T.to_string())
print("\n[밸브 고착, 빠른 감산: 남은 시간과 결과]")
V = F[F["원인"].str.contains("밸브")]
print(V.groupby(["원인", pd.cut(V["남은시간_h"], [0, 0.5, 1, 1.5, 2, 2.5, 3, 4])], observed=True)["결과"].value_counts().unstack(fill_value=0).to_string())

# 3. 그림: 사고 뒤 0~3시간에 시작한 것만. 막대 높이는 운전 수(칸마다 20회)
fig, axes = plt.subplots(2, 4, figsize=(13, 7), sharex=True, sharey=True)
G = table[table["시작기준"] == "사고"]
for r, way in enumerate(["감산 30%", "빠른 감산 30%"]):
    for c, cause in enumerate(CAUSES):
        ax = axes[r, c]
        g = G[(G["방식"] == way) & (G["원인"] == cause)].sort_values("시작지연_h")
        assert (g["돌린운전"] == 20).all() and len(g) == 4
        bottom = pd.Series(0, index=g.index)
        for name, col in ((SAFE, "안멈춤"), (LATER, "늦게멈춤"), (EARLIER, "일찍멈춤")):
            bars = ax.bar(g["시작지연_h"], g[col], 0.6, bottom=bottom, color=COLORS[name], edgecolor="white", linewidth=1.5, label=name)
            ink = "#1a1a1a" if name == LATER else "white"
            ax.bar_label(bars, labels=[str(v) if v else "" for v in g[col]], label_type="center", color=ink, fontsize=11)
            bottom += g[col]
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([0, 1, 2, 3])
        if r == 0:
            ax.set_title(cause, fontsize=12)
        if r == 1:
            ax.set_xlabel("사고 뒤 감산을 시작한 때 (시간)")
        if c == 0:
            label = "원래 감산 30%\n(24시간에 걸쳐 내림)" if r == 0 else "빠른 감산 30%\n(1시간 만에 내림)"
            ax.set_ylabel(label + "\n\n운전 수 (회)")
fig.suptitle("원래 감산은 정지를 못 막았고, 빠른 감산도 밸브 고착에서 일찍 시작할 때만 막았다\n"
             "막대 높이 = 운전 수(막대마다 20회), 색 = 감산한 결과", fontsize=14)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(HERE / "그림_감산시각별_결과.png", dpi=130)
