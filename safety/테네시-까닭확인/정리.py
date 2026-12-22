"""why.py 가 남긴 운전 기록(runs/)으로 표를 만든다. py 정리.py

앞 실험의 저장본(../테네시-상황확장실험/runs, 읽기만)은 물음 2의 액위 표에서 시드 20개를 볼 때만 쓴다.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
BEFORE = HERE.parent / "테네시-상황확장실험" / "runs"
S4 = (7001, 7002, 7003, 7004)
S20 = (*S4, *range(40001, 40017))
FULL, RELEASED = 95, 90  # 응축기 냉각수 밸브의 30분 평균이 95% 이상이면 "다 열림", 그 뒤 90% 아래로 내려오면 "풀림"
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)


def smooth(v, hours=0.5, step=0.01):
    """앞쪽 30분 평균. 36초마다 흔들리는 잡음을 줄인다"""
    n = round(hours / step)
    out = np.convolve(v, np.ones(n) / n, "full")[: len(v)]
    out[: n - 1] = np.nan
    return out


def first(t, on, hold=1.0, step=0.01):
    """on 이 hold 시간 넘게 이어진 첫 구간의 시작. 멈추기 직전이라 hold 를 못 채우면 끝까지 이어진 구간(6분 넘게)의 시작"""
    run = 0
    for i, x in enumerate(on):
        run = run + 1 if x else 0
        if run == round(hold / step):
            return float(t[i - run + 1])
    return float(t[len(t) - run]) if run > 10 else np.nan


def load(name):
    with np.load(RUNS / f"{name}.npz") as z:
        d = pd.DataFrame(z["data"], columns=list(z["cols"])).astype(float)
    return d, json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))


def span(v, digits=1):
    v = pd.Series(v).dropna()
    return "-" if v.empty else f"{v.min():.{digits}f}~{v.max():.{digits}f}"


def measure(name):
    d, j = load(name)
    t, get = d.time_h.to_numpy(), lambda c: d[c].to_numpy()
    stop = j["stopped"]["hours"] if j["stopped"] else np.nan
    cond, after8 = smooth(get("separator_cooling_water_valve")), t > 8
    full = first(t, (cond >= FULL) & after8)
    out = first(t, (cond < RELEASED) & (t > full), 0.5) if full == full else np.nan
    start = j["cut_at"] or 8.0
    later = t > start
    r = {"이름": name, "묶음": j["label"], "호기": j["unit"], "시드": j["seed"], "정지_h": stop, "까닭": j["stopped"]["message"] if j["stopped"] else "", "끝_h": j["end_h"],
         "압력경보_h": j["alarm_at"], "감산_h": j["cut_at"], "남은시간_h": round(j["base_stop"] - j["cut_at"], 3) if j.get("base_stop") and j["cut_at"] else np.nan,
         "퍼지_다열림_h": first(t, (smooth(get("purge_valve")) >= 99) & after8), "응축기밸브_다열림_h": full, "응축기밸브_풀림_h": out,
         "분리기온도목표_최저": float(get("separator_temperature_sp")[after8].min()), "반응기액위_최고": float(np.nanmax(smooth(get("reactor_level"))[after8])),
         "분리기액위_최저": float(get("separator_level")[later].min()), "스트리퍼액위_최고": float(get("stripper_level")[later].max()), "스트리퍼액위_최저": float(get("stripper_level")[later].min()),
         "최고압력": float(get("reactor_pressure").max()), "끝1시간_압력": float(get("reactor_pressure")[t > t[-1] - 1].mean())}
    if j["cut_at"]:
        w, w1 = (t > start - 0.5) & (t <= start), (t > start - 1.5) & (t <= start - 1)
        p = smooth(get("reactor_pressure"))
        top = int(np.nanargmax(np.where(later, p, -1)))
        r |= {"감산때_압력": get("reactor_pressure")[w].mean(), "감산때_압력오름_1시간": get("reactor_pressure")[w].mean() - get("reactor_pressure")[w1].mean(),
              "감산때_응축기밸브": get("separator_cooling_water_valve")[w].mean(), "감산때_퍼지B": get("purge_B_concentration")[w].mean(), "감산때_퍼지C": get("purge_C_concentration")[w].mean(),
              "감산뒤_최고압력_h": float(t[top] - start), "그때_생산목표": float(get("production_target")[top] / get("production_target")[t <= 8].mean() * 100),
              "끝날때_생산목표": float(get("production_target")[-1] / get("production_target")[t <= 8].mean() * 100)}
    return r


def heading(text):
    print(f"\n===== {text}")


def main():
    names = sorted(f.stem for f in RUNS.glob("*.json"))
    T = pd.DataFrame([measure(n) for n in names])
    saved = json.loads((HERE / "saved.json").read_text(encoding="utf-8"))
    J = {n: json.loads((RUNS / f"{n}.json").read_text(encoding="utf-8")) for n in names}

    heading("회수")
    done = {f.stem: re.search(r"끝: 계획 (\d+) = 끝남 (\d+) \+ 실패 (\d+)", f.read_text(encoding="utf-8")) for f in sorted((HERE / "logs").glob("*.log"))}
    for k, m in done.items():
        print(f"{k}: 계획 {m[1]} = 끝남 {m[2]} + 실패 {m[3]}")
    plan, ok, bad = (sum(int(m[i]) for m in done.values()) for i in (1, 2, 3))
    print(f"모두: 계획 {plan} = 끝남 {ok} + 실패 {bad} | 운전 기록 {len(T)}개, 오류가 적힌 기록 {sum(j['error'] != '' for j in J.values())}개")
    assert plan == ok + bad == len(T)
    both = [n for n in names if n in saved]
    same = [n for n in both if saved[n] == ([J[n]["stopped"]["hours"], J[n]["stopped"]["message"]] if J[n]["stopped"] else None)]
    print(f"저장본과 견준 운전 {len(both)}회 가운데 정지 시각과 까닭이 같은 것 {len(same)}회 (그 가운데 안 멈춘 것 {sum(saved[n] is None for n in both)}회)")
    assert len(same) == len(both)
    T.to_csv(HERE / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    question1(T)
    question2_two_cards(T)
    question2_levels(T)
    question3(saved)


def question1(T):
    heading("물음 1. 손대지 않음: B 조성 변화의 크기만 바꿈 (시드 4개씩)")
    H = T[T.묶음.isin(["B 0.25_손대지 않음", "B 0.5_손대지 않음", "카드 없음_손대지 않음"])].copy()
    H["B"] = H.묶음.map({"B 0.25_손대지 않음": 0.25, "B 0.5_손대지 않음": 0.5, "카드 없음_손대지 않음": 1.0})
    for (u, b), g in H.groupby(["호기", "B"]):
        print(f"{u}호기 B {b:g}: 정지 {g.정지_h.notna().sum()}/{len(g)} {span(g.정지_h, 2)}h | 경보에서 정지까지 {span(g.정지_h - g.압력경보_h, 2)} | 퍼지 다 열림 {span(g.퍼지_다열림_h, 2)} | "
              f"응축기 밸브 다 열림 {g.응축기밸브_다열림_h.notna().sum()}회 {span(g.응축기밸브_다열림_h, 2)}h, 그 뒤 정지까지 {span(g.정지_h - g.응축기밸브_다열림_h, 2)}h")

    heading("물음 1. 정지 2·3·4시간 전에 감산 30%")
    C = T[T.묶음.str.contains("시간 전 감산")].copy()
    C["B"] = C.묶음.str.extract(r"B ([\d.]+)_")[0].astype(float)
    C["남긴"] = C.묶음.str.extract(r"정지 (\d)시간 전")[0].astype(int)
    rows = []
    for (u, b, left), g in C.groupby(["호기", "B", "남긴"]):
        rows.append({"호기": u, "B": b, "남은시간_h": left, "운전": len(g), "멈춤": int(g.정지_h.notna().sum()), "까닭": ", ".join(sorted(set(g.까닭) - {""})), "감산_h": span(g.감산_h, 2),
                     "감산뒤_정지_h": span(g.정지_h - g.감산_h, 2), "늦춰진_h": span(g.정지_h - g.감산_h - g.남은시간_h, 2), "감산때_압력": span(g.감산때_압력, 0), "1시간에_오르던_압력": span(g.감산때_압력오름_1시간, 1),
                     "감산때_응축기밸브": span(g.감산때_응축기밸브, 0), "감산때_퍼지B": span(g.감산때_퍼지B), "감산때_퍼지C": span(g.감산때_퍼지C), "최고압력": span(g.최고압력, 1),
                     "압력이_꺾이기까지_h": span(g.감산뒤_최고압력_h[g.정지_h.isna()]), "그때_생산목표": span(g.그때_생산목표[g.정지_h.isna()]), "멈춘때_생산목표": span(g.끝날때_생산목표[g.정지_h.notna()]), "끝1시간_압력": span(g.끝1시간_압력[g.정지_h.isna()], 0)})
    Q1 = pd.DataFrame(rows)
    print(Q1.to_string(index=False))
    Q1.to_csv(HERE / "물음1_감산.csv", index=False, encoding="utf-8-sig")

    print("앞 실험 저장본, B 1, 카드 없음, 4호기, 감산 30%로 막은 운전: 압력이 꺾이기까지")
    for h in (4, 6):
        turn, goal, left = [], [], []
        for s in S4:
            r = json.loads((BEFORE / f"카드 없음_경보 {h}시간 뒤 감산 30%_u4_s{s}.json").read_text(encoding="utf-8"))
            assert not r["stopped"]
            pr = smooth(np.array(r["pressure"]), step=0.1)
            t = np.arange(len(pr)) * 0.1
            k = int(np.nanargmax(np.where(t > r["cut_at"], pr, -1)))
            turn.append(t[k] - r["cut_at"]), goal.append(r["target"][k - 1]), left.append(r["reference_stopped"]["hours"] - r["cut_at"])
        print(f"  경보 {h}시간 뒤(정지까지 {span(left, 2)}h 남음): 감산 {span(turn)}h 뒤, 그때 생산 목표 {span(goal)}%")

    heading("물음 1. 경보 1시간 뒤에 5·10%만 감산 (4호기, 72시간까지)")
    print(T[T.묶음.str.contains(r"경보 1시간 뒤 감산 \d+%")][["묶음", "시드", "정지_h", "까닭", "최고압력", "응축기밸브_다열림_h", "끝1시간_압력"]].round(2).to_string(index=False))

    heading("물음 1. B 조성 변화 1에서 B 와 A 를 하나씩 되돌림 (4호기, 손대지 않음)")
    base = T[(T.묶음 == "카드 없음_손대지 않음") & (T.호기 == 4)].set_index("시드").정지_h
    for name, g in T[T.묶음.str.startswith("B 1에서")].groupby("묶음"):
        g = g.set_index("시드")
        x = pd.concat([load(n)[0].query("time_h > 8.1")[["stream4_A", "stream4_B"]] for n in g.이름]) * 100
        print(f"  사고 뒤 A+C 원료: A {x.stream4_A.mean():.2f}%, B {x.stream4_B.mean():.2f}%, C {100 - x.stream4_A.mean() - x.stream4_B.mean():.2f}% | 최고 압력 {span(g.최고압력)}, 끝 1시간 압력 {span(g.끝1시간_압력)}")
        print(f"{name}: 정지 {span(g.정지_h, 2)}h, 원래(둘 다)와의 차이 {span(g.정지_h - base, 2)}h | 응축기 밸브 다 열림 {g.응축기밸브_다열림_h.notna().sum()}/{len(g)}회 {span(g.응축기밸브_다열림_h, 2)}")


def question2_two_cards(T):
    """같은 호기·시드의 카드 없는 운전과 언제부터 벌어지나. 30분 평균의 차이가 1시간 넘게 이어진 첫 때"""
    heading("물음 2. 카드에 따라 무엇이 먼저 갈라지나 (손대지 않음)")
    rows = []
    for u in (3, 4):
        for card in ("카드 없음", "한여름", "때", "두 장", "때 + 응축기 물 +3", "때 + 반응기 물 +3", "때 + 하루 흔들림"):
            for s in S4:
                name = f"{card}_손대지 않음_u{u}_s{s}"
                if name not in set(T.이름):
                    continue
                d, j = load(name)
                b, jb = load(f"카드 없음_손대지 않음_u{u}_s{s}")
                n = min(len(d), len(b))
                t = d.time_h.to_numpy()[:n]
                v, w = (lambda c, x=d: smooth(x[c].to_numpy())[:n]), (lambda c: smooth(b[c].to_numpy())[:n])
                on = t > 8
                far = {f"{label}_{lim:g}": first(t, on & (sign * (v(c) - w(c)) > lim)) for label, c, sign, lims in (
                    ("압력", "reactor_pressure", 1, (5, 10, 20)), ("반응기액위", "reactor_level", 1, (1, 2)), ("분리기로가는액체", "separator_underflow", -1, (0.2, 0.4)),
                    ("스트리퍼액위", "stripper_level", -1, (2, 4))) for lim in lims}
                rows.append({"호기": u, "카드": card, "시드": s, "정지_h": j["stopped"]["hours"], "카드없음과_차이_h": j["stopped"]["hours"] - jb["stopped"]["hours"],
                             "사고전_응축기밸브": d.separator_cooling_water_valve[(d.time_h > 2) & (d.time_h <= 8)].mean(),
                             "응축기밸브_다열림_h": first(t, on & (v("separator_cooling_water_valve") >= FULL)),
                             "온도_못따라감_2도_h": first(t, on & (v("separator_temperature") - v("separator_temperature_sp") > 2)),
                             "온도_못따라감_4도_h": first(t, on & (v("separator_temperature") - v("separator_temperature_sp") > 4)), **far})
    D = pd.DataFrame(rows)
    D.to_csv(HERE / "물음2_갈라진때.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    G = D.groupby(["호기", "카드"], sort=False)
    print(G.agg(운전=("시드", "size"), **{c: (c, lambda x: span(x, 2)) for c in D.columns[3:]}).to_string())
    alone = D[(D.카드 == "때") & (D.호기 == 4)].set_index("시드").정지_h
    print("\n4호기, 때 카드만 켠 같은 시드와의 정지 시각 차이(h), 시드 7001~7004 차례")
    for card in ("때 + 응축기 물 +3", "때 + 반응기 물 +3", "때 + 하루 흔들림", "두 장"):
        g = D[(D.카드 == card) & (D.호기 == 4)].set_index("시드").정지_h - alone
        print(f"  {card}: " + ", ".join(f"{x:+.2f}" for x in g))
    add = sum(D[(D.카드 == c) & (D.호기 == 4)].set_index("시드").정지_h - alone for c in ("때 + 응축기 물 +3", "때 + 하루 흔들림"))
    print("  응축기 물 +3 과 하루 흔들림의 차이를 더하면: " + ", ".join(f"{x:+.2f}" for x in add))
    D = D[D.카드 != "카드 없음"]  # 카드 없는 운전은 자기 자신과 견준 것이라 뺀다
    full, far = D.응축기밸브_다열림_h.notna(), D.압력_5.notna()
    print(f"\n카드를 켠 {len(D)}회. 밸브가 다 열린 운전 {full.sum()}회 가운데 압력이 5 kPa 넘게 벌어진 것 {(full & far).sum()}회, 안 열린 {(~full).sum()}회 가운데 {(~full & far).sum()}회")
    X = D[full & far]
    for c in ("온도_못따라감_2도_h", "온도_못따라감_4도_h", "압력_5", "압력_10", "압력_20", "반응기액위_1", "반응기액위_2", "스트리퍼액위_2"):
        e = X[c] - X.응축기밸브_다열림_h
        print(f"  밸브 다 열림보다 {c}: 먼저 {(e < 0).sum()}회, 나중 {(e >= 0).sum()}회, 없음 {e.isna().sum()}회 | 차이 {span(e, 2)}h")


def question2_levels(T):
    heading("물음 2. 액위로 멈춘 운전과 안 멈춘 운전 (4호기)")
    L = T[T.묶음.str.startswith(("두 장_경보", "때_경보"))]
    cols = ["묶음", "시드", "정지_h", "까닭", "감산_h", "응축기밸브_다열림_h", "응축기밸브_풀림_h", "분리기온도목표_최저", "반응기액위_최고", "분리기액위_최저", "스트리퍼액위_최고", "스트리퍼액위_최저", "최고압력", "끝1시간_압력"]
    print(L[cols].round(2).to_string(index=False))
    L[cols].to_csv(HERE / "물음2_액위.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    heading("물음 2. 때 + 4호기, 4시간 뒤, 6시간 만에: 분리기에서 나간 액체와 스트리퍼에서 나간 액체 (m3/h)")
    for s in (40004, 40006, 7001, 40003, 40009, 7004):
        d, j = load(f"때_경보 4시간 뒤 감산 6시간 만에_u4_s{s}")
        t, a, b = d.time_h, d.separator_underflow, d.stripper_underflow
        parts = [f"{label} {a[w].mean():.1f}-{b[w].mean():.1f}={a[w].mean() - b[w].mean():.1f}" for label, w in [("사고 전", (t > 2) & (t <= 8))] + [(f"감산 {h}시간 뒤", (t > j["cut_at"] + h - 0.5) & (t <= j["cut_at"] + h)) for h in (0, 2, 4, 5, 6)]]
        print(f"  시드 {s} {'액위 높음으로 멈춤' if j['stopped'] else '안 멈춤'}: " + ", ".join(parts))

    print("\n카드 없는 운전(손대지 않음, 3·4호기 8회)에서 분리기 온도 목표가 내려간 최저값(도):", span(T[T.묶음 == "카드 없음_손대지 않음"].분리기온도목표_최저))

    heading("물음 2. 풀린 뒤의 순서 (두 장, 경보 1시간 뒤, 시드 40004·40005)")
    for s in (40004, 40005):
        d, j = load(f"두 장_경보 1시간 뒤 감산_u4_s{s}")
        t = d.time_h
        out = T[T.이름 == f"두 장_경보 1시간 뒤 감산_u4_s{s}"].응축기밸브_풀림_h.item()
        print(f"시드 {s}: 풀림 {out:.2f}h, 정지 {j['stopped']['hours']}h")
        for h in (-4, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3):
            w = (t > out + h - 0.1) & (t <= out + h)
            if w.any():
                print(f"  {h:+.1f}h " + " ".join(f"{k} {d[c][w].mean():.1f}" for k, c in (
                    ("응축기밸브", "separator_cooling_water_valve"), ("분리기온도목표", "separator_temperature_sp"), ("분리기온도", "separator_temperature"), ("반응기액위", "reactor_level"),
                    ("분리기액위", "separator_level"), ("스트리퍼액위", "stripper_level"), ("압력", "reactor_pressure"), ("분리기나감", "separator_underflow"), ("스트리퍼나감", "stripper_underflow"))))
        after = d.reactor_pressure[d.reactor_pressure.idxmax():]
        print(f"  압력(36초마다 잰 값): 최고 {after.iloc[0]:.1f}, 그 뒤 최저 {after.min():.1f}, 멈출 때 {after.iloc[-1]:.1f} kPa")
    for s in (40004, 40005):
        d, _ = load(f"두 장_경보 1시간 뒤 감산_스트리퍼 액위 제어 5배_u4_s{s}")
        late = (d.time_h > 8).to_numpy()
        print(f"스트리퍼 액위 제어 5배, 시드 {s}: 사고 뒤 분리기 액위 최저 {d.separator_level[late].min():.1f}%, 30분 평균으로는 {np.nanmin(smooth(d.separator_level.to_numpy())[late]):.1f}%")

    heading("물음 2. 때 + 4호기, 4시간 뒤, 앞 실험 저장본의 액위 기록 (시드 20개씩)")
    rows = []
    for ramp in (6, 3, 1):
        for s in S20:
            r = json.loads((BEFORE / f"때 12.5%_경보 4시간 뒤 감산 30% {ramp}시간 만에_u4_s{s}.json").read_text(encoding="utf-8"))
            v = {k: np.array(x) for k, x in r["levels"].items()}
            t = np.arange(len(v["stripper_level"])) * 0.05 + 0.01
            cond, at = smooth(v["separator_cooling_water_valve"], step=0.05), r["cut_at"]
            out = first(t, (cond < RELEASED) & (t > at), 0.25, 0.05)
            i = lambda c, h: v[c][(t > at + h - 0.25) & (t <= at + h)].mean()
            rows.append({"줄이는시간": ramp, "시드": s, "멈춤": bool(r["stopped"]), "까닭": r["stopped"]["message"] if r["stopped"] else "", "풀림_감산뒤_h": out - at, "반응기액위_최고": np.nanmax(smooth(v["reactor_level"], step=0.05)[t > at]),
                         "스트리퍼액위_최고": v["stripper_level"][t > at].max(), "최고압력": r["peak"], "분리기밸브_0": i("separator_underflow_valve", 0), "분리기밸브_4": i("separator_underflow_valve", 4),
                         "스트리퍼밸브_0": i("stripper_underflow_valve", 0), "스트리퍼밸브_4": i("stripper_underflow_valve", 4)})
    V = pd.DataFrame(rows)
    V.to_csv(HERE / "물음2_때_시드20개.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    for (ramp, stop), g in V.groupby(["줄이는시간", "멈춤"], sort=False):
        print(f"{ramp}시간 만에, {'멈춤' if stop else '안 멈춤'} {len(g)}회: 풀림 감산 {span(g.풀림_감산뒤_h, 2)}h 뒤 | 스트리퍼 액위 최고 {span(g.스트리퍼액위_최고)} | 반응기 액위 최고 {span(g.반응기액위_최고)} | 최고 압력 {span(g.최고압력)} | "
              f"감산 때→4시간 뒤 분리기 밸브 {g.분리기밸브_0.mean():.1f}→{g.분리기밸브_4.mean():.1f}, 스트리퍼 밸브 {g.스트리퍼밸브_0.mean():.1f}→{g.스트리퍼밸브_4.mean():.1f}")
    six = V[V.줄이는시간 == 6]
    for c in ("풀림_감산뒤_h", "반응기액위_최고", "최고압력"):
        r = spearmanr(six[c], six.스트리퍼액위_최고)
        print(f"6시간 만에 20회: {c} 와 스트리퍼 액위 최고의 순위 상관 {r.statistic:+.2f}")


def question3(saved):
    heading("물음 3. 원료 카드 20회: 사고 전 상태, 원료 조성과 정지 시각")
    rows = []
    for s in S20:
        d, j = load(f"원료_손대지 않음_u1_s{s}")
        t, stop = d.time_h, j["stopped"]["hours"]
        a, b = d.stream4_A * 100 + 0.243719 * (t > 8 + 1e-6), d.stream4_B * 100 - 0.5 * (t > 8 + 1e-6)  # 사고(B 조성 변화)가 바꾼 몫을 빼고 카드의 흔들림만
        m = lambda v, lo, hi: float(v[(t > lo) & (t <= hi)].mean())
        rows.append({"시드": s, "정지_h": stop, "카드없음과_차이_h": stop - saved[f"카드 없음_손대지 않음_u1_s{s}"][0], "사고전_압력_2~8h": m(d.reactor_pressure, 2, 8), "사고직전_압력_7.5~8h": m(d.reactor_pressure, 7.5, 8),
                     "사고전_압력흔들림": float(d.reactor_pressure[(t > 2) & (t <= 8)].std()), "사고직전_퍼지밸브_7~8h": m(d.purge_valve, 7, 8), "사고직전_응축기밸브_7~8h": m(d.separator_cooling_water_valve, 7, 8),
                     "사고직전_퍼지A": m(d.purge_A_concentration, 7, 8), "사고직전_퍼지B": m(d.purge_B_concentration, 7, 8), "사고직전_퍼지C": m(d.purge_C_concentration, 7, 8),
                     "원료A_사고전_0~8h": m(a, 0, 8), "원료B_사고전_0~8h": m(b, 0, 8), "원료A_8~12h": m(a, 8, 12), "원료B_8~12h": m(b, 8, 12), "원료A_사고뒤_정지까지": m(a, 8, stop), "원료B_사고뒤_정지까지": m(b, 8, stop), "원료A_정지직전3시간": m(a, stop - 3, stop)})
    F = pd.DataFrame(rows).sort_values("정지_h")
    F.to_csv(HERE / "물음3_원료.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    print(F.round(2).to_string(index=False))
    print("\n정지 시각과의 순위 상관 (20회)")
    for c in F.columns[3:]:
        r = spearmanr(F[c], F.정지_h)
        print(f"  {c}: {r.statistic:+.2f} (p {r.pvalue:.3f})")
    k = F["카드없음과_차이_h"]
    print(f"0.5시간 넘게 빨라짐 {(k < -0.5).sum()}회, 늦어짐 {(k > 0.5).sum()}회, 그 안 {(k.abs() <= 0.5).sum()}회")
    low = F["원료A_사고뒤_정지까지"] < 48.5
    print(f"사고 뒤 원료 A 평균이 평소 값 48.5% 보다 낮은 {low.sum()}회: 빨라짐 {(low & (k < 0)).sum()}, 늦어짐 {(low & (k > 0)).sum()} / 높은 {(~low).sum()}회: 빨라짐 {(~low & (k < 0)).sum()}, 늦어짐 {(~low & (k > 0)).sum()}")

    print(f"정지 직전 3시간의 원료 A 평균이 48.5% 보다 낮은 운전 {(F.원료A_정지직전3시간 < 48.5).sum()}/20회, 범위 {span(F.원료A_정지직전3시간, 2)}")

    heading("물음 3. 같은 시드에서 원료 A 만, B 만 되풀이")
    stop_of = lambda n: json.loads((RUNS / f"{n}.json").read_text(encoding="utf-8"))["stopped"]["hours"]
    rows = []
    for f in sorted(RUNS.glob("원료 A만 되풀이_*.json")):
        s = int(f.stem.split("_s")[1])
        ab = RUNS / f"원료 AB 되풀이_u1_s{s}.json"
        none = saved[f"카드 없음_손대지 않음_u1_s{s}"][0]
        rows.append({"시드": s, "카드없음": none, "원래(A·B)": stop_of(f"원료_손대지 않음_u1_s{s}"), "A·B 되풀이": stop_of(ab.stem) if ab.exists() else np.nan, "A만": stop_of(f"원료 A만 되풀이_u1_s{s}"), "B만": stop_of(f"원료 B만 되풀이_u1_s{s}")})
    R = pd.DataFrame(rows).sort_values("원래(A·B)")
    for c in ("원래(A·B)", "A만", "B만"):
        R[f"{c}-카드없음"] = R[c] - R.카드없음
    R.to_csv(HERE / "물음3_되풀이.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    print(R.round(2).to_string(index=False))
    for c in ("A만", "B만"):
        e = R[f"{c}-카드없음"]
        print(f"{c}: 원래 운전과 같은 쪽으로 움직임 {(np.sign(e) == np.sign(R['원래(A·B)-카드없음'])).sum()}/{len(R)}회 | 카드 없음과의 차이 {span(e, 2)}h | 원래 정지 시각과의 차이 {span((R[c] - R['원래(A·B)']).abs(), 2)}h (절댓값)")

    print("\nA 의 흔들림을 사고 전 몫과 사고 뒤 몫으로 나눔 (정지 시각, h)")
    for f in sorted(RUNS.glob("원료 A를 사고 전만 되풀이_*.json")):
        s = int(f.stem.split("_s")[1])
        none, full, before, after = saved[f"카드 없음_손대지 않음_u1_s{s}"][0], stop_of(f"원료_손대지 않음_u1_s{s}"), stop_of(f.stem), stop_of(f"원료 A를 사고 뒤만 되풀이_u1_s{s}")
        print(f"  시드 {s}: 카드 없음 {none:.2f} | 원래 {full:.2f} ({full - none:+.2f}) | 사고 전만 {before:.2f} ({before - none:+.2f}) | 사고 뒤만 {after:.2f} ({after - none:+.2f})")


if __name__ == "__main__":
    main()
