"""서버를 띄우지 않고 계산과 조합 규칙, 엑셀 파일을 확인한다. 사용법: python test_conditions.py"""
import io
import json
import re
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sim
from conditions import COLUMNS, DEFAULTS, PRESETS, REPRESENTATIVE, VARIABLES, check_combination, tried
from server import DT, EVERY, Plant, Session, make_workbook

failed = []


def check(name, ok, detail=""):
    print("통과" if ok else "실패", name, detail, flush=True)
    if not ok:
        failed.append(name)


def run_plant(values, last, upto=None):
    """같은 조건의 Plant 를 돌려 sim.py 와 같은 간격으로 측정값과 밸브를 모은다"""
    plant, rows = Plant({**DEFAULTS, **values}), []
    for k in range(last):
        plant.step(k)
        if k % EVERY == EVERY - 1 or plant.stopped:
            rows.append([*plant.measured, *plant.valves])
        if plant.stopped:
            break
    return plant, np.array(rows, dtype=np.float32)


# 이름, 화면 쪽 조건, sim.py 쪽 설정. after 는 첫 경보 뒤 몇 시간에 무엇을 하는지
SAME = [
    ("1호기 정상", {}, {}),
    ("2호기, A 원료 상실 1.0", {"unit": 2, "accident_6": 1}, {"unit": 2, "idv": {6: 1.0}}),
    ("3호기, 시드 2, 세기 0.6과 0.5, 흔들림", {"unit": 3, "seed": 2, "accident_6": 0.6, "accident_2": 0.5, "cooling_swing": True},
     {"unit": 3, "seed": 2, "idv": {6: 0.6, 2: 0.5}, "swing": True}),
    ("4호기, A 원료 상실, 경보마다 퍼지 80% 4시간", {"unit": 4, "accident_6": 1, "purge_habit": 4}, {"unit": 4, "idv": {6: 1.0}, "hold_h": 4}),
    ("냉각수 +3/+3, 고착 10%", {"reactor_cw_rise": 3, "condenser_cw_rise": 3, "valve_stick": 10}, {"shift": {4: 3.0, 5: 3.0}, "stick": 10}),
    ("열전달 17.5%/12.5%", {"reactor_fouling": 17.5, "condenser_fouling": 12.5}, {"shift": {9: 0.5, 10: 0.5}}),
    ("원료 조성 흔들림 처음부터", {"accident_8": 1, "accident_8_at": 0}, {"idv": {8: 1.0}, "from_start": [8]}),
    ("2호기, 시드 3, 전부 겹침", {"unit": 2, "seed": 3, "reactor_cw_rise": 2, "condenser_fouling": 5, "valve_stick": 20, "cooling_swing": True, "accident_6": 0.3,
                          "purge_habit": 12},
     {"unit": 2, "seed": 3, "shift": {4: 2.0, 10: 0.2}, "stick": 20, "swing": True, "idv": {6: 0.3}, "hold_h": 12}),
    ("대표 사고, 경보 4시간 뒤 70%", {**REPRESENTATIVE, "production": 70, "production_when": "alarm", "production_hours": 4},
     {"idv": {6: 1.0, 2: 1.0}, "after": (4, "production", 0.7)}),
    ("대표 사고, 경보가 울리면 퍼지 20%", {**REPRESENTATIVE, "purge_valve": 20, "purge_when": "alarm"},
     {"idv": {6: 1.0, 2: 1.0}, "after": (0, "purge", 20.0)}),
]


def same_as_sim(case):
    name, values, settings = case
    plant, mine = run_plant(values, round(48 / DT))
    settings = dict(settings)
    if "after" in settings:
        hours, kind, value = settings.pop("after")
        settings["moves"] = [[plant.alarm_at + hours, 48, kind, value]]
    with tempfile.TemporaryDirectory() as out:
        result = sim.simulate(sim.job("same", **settings), out)
        with np.load(Path(out) / "same.npz") as saved:
            theirs = saved["data"][:, 1:54]  # 측정값 41, 조작 변수 12
    theirs[:, 41:] = theirs[:, 41:].clip(0, 100)  # sim.py 는 엔진이 0~100 으로 자르기 전 값을 남긴다
    gap = float(np.abs(mine - theirs).max()) if mine.shape == theirs.shape else None
    trip = result["trip"] and round(result["trip"][0], 4)
    stopped = plant.stopped and plant.stopped["hours"]
    return name, gap == 0 and trip == stopped, f"차이 최대 {gap}, 표본 {len(theirs)}개, 정지 {stopped} / sim.py {trip}, 첫 경보 {plant.alarm_at and round(plant.alarm_at, 4)}"


def session_at(hours, values):
    session = Session()
    session.load({"values": values, "cards": [], "later": "production2"})
    session.restart()
    for _ in range(round(hours / DT)):
        session.step()
    return session


def knob(name):
    """도는 중에 변수 하나를 바꾸면 공장 값이 달라지는지. 견줄 쪽은 그 변수만 기준 그대로다."""
    v = VARIABLES[name]
    context, value, end = {}, None, 3
    if v["group"] == "accident":
        n = name.split("_")[1]
        context, value = ({f"accident_{n}": 1, f"accident_{n}_at": 1.5}, 5.5 if n in ("13", "20") else 2.5) if name.endswith("_at") else ({f"accident_{n}_at": 1}, 1)
        # 흔들림으로 들어가는 외란은 다음 변동점까지 값이 그대로라 더 기다린다. 13과 20은 변동점이 몇 시간에 하나뿐이라 시각도 더 벌린다
        end = 6
    elif v["kind"] == "switch":
        value = True
        if name == "overrides":
            context, end = {**REPRESENTATIVE, "accident_6_at": 1, "accident_2_at": 1, "reactor_pressure": 2900}, 6
    elif name == "purge_habit":
        context, value, end = {"reactor_pressure": 2900}, 4, 4
    elif name.endswith("_when"):
        act = {"purge_when": {"purge_valve": 80}}.get(name, {name.split("_")[0]: 70})
        context, value = act, "alarm"
    elif name.endswith("_hours"):
        act = {"purge_hours": {"purge_valve": 80}}.get(name, {name.split("_")[0]: 70})
        context, value = act, 2
    elif name.endswith("_for"):
        context, value = {name.split("_")[0]: 70}, 0.5
    elif name in ("unit", "seed"):
        value = 2
    else:
        value = v["low"] if v["low"] != v["default"] else v["high"]
        if v["group"] == "valve" and name == "compressor_recycle_valve":
            value = 100
    before, after = session_at(1, context), session_at(1, context)
    same = np.array_equal(before.mine.measured, after.mine.measured)
    step = after.apply(name, value)
    if name in ("unit", "seed"):
        same = same and step is None and after.active[name] == 1
        before.apply("restart", True)
        after.apply("restart", True)
    for _ in range(round((end - 1) / DT)):
        before.step()
        after.step()
    gap = np.abs(before.mine.measured - after.mine.measured)
    return name, bool(same and gap.max() > 1e-6), f"{value}: 측정값 {int((gap > 1e-6).sum())}개가 달라짐, 압력 차이 {gap[6]:.2f}"


def fork_job(_):
    """도중에 갈라진 비교 운전이 처음부터 사람 없이 돌린 운전과 완전히 같은지"""
    values = {"unit": 3, "seed": 4, "cooling_swing": True, "valve_stick": 10, "accident_6": 0.5, "accident_13": 1, "accident_19": 1}
    session = session_at(10.0035, values)  # EVERY 의 배수가 아닌 스텝에서 가른다
    kind = session.reference_kind
    session.apply("purge_valve", 20)
    for _ in range(round(8 / DT)):
        session.step()
    alone, _ = run_plant(values, session.k)
    return (kind == "base" and session.reference_kind == "hands_off" and session.reference.view() == alone.view()
            and session.mine.view() != alone.view())


def range_job(args):
    unit, value = args
    session = session_at(12, {"unit": unit})
    session.apply("yac", value)
    while not session.ended:
        session.step()
    return unit, value, session.mine.stopped


def check_cards():
    def on(session, card, **options):
        session.apply("card", {"card": card, "on": True, "options": options})

    def off(session, card):
        session.apply("card", {"card": card, "on": False, "options": next(x["options"] for x in session.layers if x["card"] == card)})

    s = Session()
    check("처음에는 모두 기준값", s.controls() == DEFAULTS and not s.layers)
    on(s, "summer", rise=3)
    on(s, "fouling", reactor=0, condenser=12.5)
    on(s, "late", hours=4, cut=30)
    c = s.controls()
    check("카드 3장이 합쳐짐", (c["reactor_cw_rise"], c["condenser_cw_rise"], c["cooling_swing"], c["condenser_fouling"], c["production"], c["production_when"],
                          c["production_hours"]) == (3, 3, True, 12.5, 70, "alarm", 4))
    check("사고 없이 작업자 카드를 켜면 대표 사고도 켜짐", all(c[n] == v for n, v in REPRESENTATIVE.items()))
    s.apply("reactor_cw_rise", 5)
    off(s, "summer")
    c = s.controls()
    check("카드를 끄면 직접 고친 값만 남음", (c["reactor_cw_rise"], c["condenser_cw_rise"], c["cooling_swing"]) == (5, 0, False))
    off(s, "representative")
    check("대표 사고만 따로 끔", s.controls()["accident_6"] == 0 and s.controls()["production"] == 70)
    off(s, "late")
    on(s, "late", hours=4, cut=30)
    off(s, "late")
    check("작업자 카드를 모두 끄면 대표 사고도 꺼짐", s.controls() == {**DEFAULTS, "reactor_cw_rise": 5, "condenser_fouling": 12.5})

    s = Session()
    s.apply("accident_1", 0.5)
    on(s, "late", hours=4, cut=30)
    check("켠 사고가 있으면 대표 사고를 넣지 않음", s.controls()["accident_6"] == 0)
    s = Session()
    on(s, "late", hours=4, cut=30)
    s.apply("accident_6", 0)
    s.apply("accident_2", 0)
    on(s, "wrong", action="purge", hours=0)
    cards = [x["card"] for x in s.layers]
    check_combination(json.loads(json.dumps(s.combination())))
    check("대표 사고 카드는 다시 켜져도 한 장", cards.count("representative") == 1 and s.controls()["accident_6"] == 1, cards)
    s = Session()
    on(s, "feed", level=1)
    on(s, "wrong", action="purge", hours=0)
    check("원료 카드만 있으면 대표 사고를 넣음", s.controls()["accident_6"] == 1 and s.controls()["accident_8"] == 1)

    s = Session()
    on(s, "late", hours=4, cut=30)
    on(s, "wrong", action="boost", hours=0)
    c = s.engine_controls()
    check("시각이 다른 감산과 증산은 둘 다 들어감", (c["production"], c["production2"]) == (70, 110) and not any("시작이 같아" in n for n in s.notes(s.controls())))
    on(s, "wrong", action="boost", hours=4)
    c = s.engine_controls()
    check("같은 시각이면 나중에 켠 증산만 쓰고 적음", (c["production"], c["production2"]) == (100, 110) and any("110%" in n.split("만 씁니다")[0] for n in s.notes(s.controls())))
    on(s, "late", hours=4, cut=40)
    c = s.engine_controls()
    check("다시 고친 감산이 이김", (c["production"], c["production2"]) == (60, 100))
    off(s, "late")
    check("감산 카드를 끄면 증산이 살아남", (s.engine_controls()["production"], s.engine_controls()["production2"]) == (100, 110))

    s = Session()
    s.apply("reactor_cw_rise", 1)
    on(s, "summer", rise=3)
    notes = s.notes(s.controls())
    check("직접 넣은 값과 부딪히면 나중에 켠 카드를 쓰고 적음", s.controls()["reactor_cw_rise"] == 3 and any("직접 넣은 값 대신 한여름 카드" in n for n in notes), notes)
    s.apply("cooling_swing", False)
    on(s, "summer", rise=4)
    check("옵션을 바꿔도 그와 상관없는 직접 고친 값은 남음", (s.controls()["reactor_cw_rise"], s.controls()["cooling_swing"]) == (4, False))
    saved = json.loads(json.dumps(s.combination()))
    check_combination(saved)
    other = Session()
    other.apply("load", saved)
    check("저장한 조합을 불러오면 같은 조건", other.controls() == s.controls() and other.combination() == s.combination())
    off(other, "summer")
    check("불러온 뒤 카드를 꺼도 직접 값은 남음", other.controls()["reactor_cw_rise"] == 1)
    s.apply("reset_all", True)
    check("모두 기준으로", s.controls() == DEFAULTS and not s.layers)
    s.apply("load", {"values": {"reactor_cw_rise": 0}, "cards": [{"card": "summer", "options": {"rise": 3}, "filled": ["reactor_cw_rise"]}], "later": "production2"})
    check("기준값이 든 조합을 불러와도 부딪혔다고 적지 않음", s.controls()["reactor_cw_rise"] == 3 and not any("직접 넣은 값" in n for n in s.notes(s.controls())))
    s.apply("load", PRESETS["대표 사고"])
    check("대표 사고 조합", s.controls() == {**DEFAULTS, **REPRESENTATIVE})

    check("돌려 본 조건 판단", tried(DEFAULTS) and tried({**DEFAULTS, **REPRESENTATIVE}) and tried({**DEFAULTS, "unit": 4, "accident_6": 1})
          and not tried({**DEFAULTS, "accident_6": 0.37}) and not tried({**DEFAULTS, "yac": 60}) and not tried({**DEFAULTS, "seed": 77}))


def check_workbook():
    """발산해서 빈 값이 남은 운전과 한 줄도 없는 비교 운전"""
    def pressure_axis(pressures):
        rows = np.ones((len(pressures), len(COLUMNS)))
        rows[:, 0], rows[:, COLUMNS.index("반응기 압력 (kPa)")] = np.arange(1, len(rows) + 1) / 100, pressures
        runs = [{"name": "내 운전", "rows": list(rows), "stopped": True, "result": ""}, {"name": "손대지 않았다면", "rows": [], "stopped": False, "result": ""}]
        book = zipfile.ZipFile(io.BytesIO(make_workbook({"columns": COLUMNS, "conditions": ["", "", ""], "changes": [], "runs": runs})))
        chart = book.read("xl/charts/chart1.xml").decode()
        return chart.count("<c:ser>"), [float(re.findall(f'<c:{end} val="(.+?)"', chart)[1]) for end in ("min", "max")]

    for name, pressures, axis in [("NaN 과 무한대", [2710, np.nan, np.inf], [2700, 2750]), ("한 값", [2700, 2700], [2700, 2750]), ("모두 NaN", [np.nan], [2500, 3100])]:
        got = pressure_axis(pressures)
        check(f"엑셀 압력 축: {name}", got == (1, axis), got)


def main():
    check_cards()
    check_workbook()
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(same_as_sim, SAME):
            check("sim.py 와 같음: " + result[0], *result[1:])
        check("도중에 갈라진 비교 운전이 처음부터 돌린 것과 완전히 같음", all(pool.map(fork_job, [0])))
        results = list(pool.map(knob, VARIABLES))
        for name, ok, detail in results:
            check(f"먹는 손잡이: {name}", ok, detail)
        check("손잡이 수", len(results) == len(VARIABLES), f"{len(results)}개")
        for unit, value, stopped in pool.map(range_job, [(u, 54) for u in (1, 2, 3, 4)]):
            check(f"A+C 비율 목표 {value} 에서 정지 없음: {unit}호기", stopped is None, stopped or "")
    print("모두 통과" if not failed else f"실패 {len(failed)}건: {failed}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
