"""화면에서 바꿀 수 있는 변수와 상황 카드. 이름, 범위, 단위는 여기에만 적고 서버와 화면이 함께 읽는다."""
import csv
from pathlib import Path

from sim import BASE, UNITS
from tep_studio import TEP_SCHEMA

VALVES = [v.name for v in TEP_SCHEMA.manipulated_variables]
HEAT_LOSS = {9: 35, 10: 25}  # 열전달 채널 값 1.0 에 해당하는 저하(%)
CHANNELS = {4: "reactor_cw_rise", 5: "condenser_cw_rise", 9: "reactor_fouling", 10: "condenser_fouling"}


def number(name, label, group, low, high, step, default, unit="", place=None, **more):
    return {"name": name, "label": label, "group": group, "kind": "number", "low": low, "high": high, "step": step,
            "default": default, "unit": unit, "place": place, **more}


def switch(name, label, group, place=None):
    return {"name": name, "label": label, "group": group, "kind": "switch", "default": False, "place": place}


def choice(name, label, group, options, default):
    """options 는 {값: 화면 이름}"""
    return {"name": name, "label": label, "group": group, "kind": "choice", "default": default,
            "options": [[value, text] for value, text in options.items()], "place": None}


WHEN = {"clock": "정한 시각", "alarm": "첫 압력 경보 뒤"}

ENVIRONMENT = [
    choice("unit", "호기", "environment", {n: f"{n}호기" for n in UNITS}, 1),
    number("reactor_cw_rise", "반응기 냉각수 입구", "environment", 0, 5, 0.5, 0, "℃", "reactor"),
    number("condenser_cw_rise", "응축기 냉각수 입구", "environment", 0, 5, 0.5, 0, "℃", "condenser"),
    switch("cooling_swing", "하루 온도 흔들림", "environment", "reactor"),
    number("reactor_fouling", "반응기 열전달 저하", "environment", 0, 35, 0.5, 0, "%", "reactor"),
    number("condenser_fouling", "응축기 열전달 저하", "environment", 0, 25, 0.5, 0, "%", "condenser"),
    number("valve_stick", "냉각수 밸브 고착", "environment", 0, 20, 1, 0, "%", "reactor"),
    number("seed", "시드", "environment", 1, 9999, 1, 1, whole=True),
]


def production(name, label):
    return [
        number(name, label, "people", 50, 110, 1, 100, "%", "feed"),
        choice(f"{name}_when", "언제", "people", WHEN, "clock"),
        number(f"{name}_hours", "몇 시간", "people", 0, 48, 0.5, 0, "h"),
        number(f"{name}_for", "얼마 동안", "people", 0.5, 48, 0.5, None, "h", empty="끝까지"),
    ]


PEOPLE = [
    *production("production", "감산·증산"),
    *production("production2", "감산·증산 둘째"),
    number("purge_habit", "압력 경보마다 퍼지 80%", "people", 0, 12, 0.5, 0, "h", "purge"),
]

CONTROLLER = [switch("overrides", "고압 때 자동 감산", "controller", "feed")]

# 냉각수 온도, 열전달, 반응기 냉각수 밸브 고착을 흔드는 외란 7종은 위의 값과 겹쳐서 뺐다
ACCIDENTS = {
    6: ("A 원료 상실", "feed"), 2: ("B 조성 변화", "stripper"), 1: ("A/C 비 변화", "stripper"), 7: ("C 원료 압력 손실", "stripper"),
    8: ("원료 조성 흔들림", "stripper"), 13: ("반응 속도 변화", "reactor"), 3: ("D 온도(계단)", "feed"), 9: ("D 온도(흔들림)", "feed"),
    10: ("C 온도", "stripper"), 21: ("A 온도", "feed"), 22: ("E 온도", "feed"), 23: ("A 압력·유량", "feed"), 24: ("D 압력·유량", "feed"),
    25: ("E 압력·유량", "feed"), 26: ("A+C 압력·유량", "stripper"), 27: ("반응기 냉각수 압력", "reactor"),
    28: ("응축기 냉각수 압력", "condenser"), 16: ("스트리퍼 열전달", "stripper"), 15: ("응축기 밸브 고착", "condenser"),
    19: ("여러 밸브 고착", "separator"), 20: ("원인 미공개", "reactor"),
}
ACCIDENT_VARIABLES = [v for n, (label, place) in ACCIDENTS.items() for v in (
    number(f"accident_{n}", label, "accident", 0, 1, 0.05, 0, "", place),
    number(f"accident_{n}_at", "켜는 시각", "accident", 0, 48, 0.5, 8, "h"),
)]

VALVE_LABELS = [("D 원료", "feed"), ("E 원료", "feed"), ("A 원료", "feed"), ("A+C 원료", "stripper"), ("압축기 재순환", "compressor"), ("퍼지", "purge"),
                ("분리기 배출", "separator"), ("스트리퍼 배출", "stripper"), ("스트리퍼 스팀", "stripper"), ("반응기 냉각수", "reactor"),
                ("응축기 냉각수", "condenser"), ("교반기 속도", "reactor")]
VALVE_VARIABLES = [number(name, label, "valve", 0, 100, 1, None, "%", place, empty="자동")
                   for name, (label, place) in zip(VALVES, VALVE_LABELS, strict=True)]
MEASUREMENT_LABELS = [
    "A 원료 유량", "D 원료 유량", "E 원료 유량", "A+C 원료 유량", "재순환 유량", "반응기 공급 유량", "반응기 압력", "반응기 액위", "반응기 온도", "퍼지 유량",
    "분리기 온도", "분리기 액위", "분리기 압력", "분리기 아래 유량", "스트리퍼 액위", "스트리퍼 압력", "생산량", "스트리퍼 온도", "스트리퍼 스팀 유량",
    "압축기 동력", "반응기 냉각수 출구 온도", "응축기 냉각수 출구 온도",
    *(f"반응기 공급 {x} 농도" for x in "ABCDEF"), *(f"퍼지 {x} 농도" for x in "ABCDEFGH"), *(f"제품 {x} 농도" for x in "DEFGH")]
UNIT_LABELS = {"kPa gauge": "kPa", "degC": "℃", "mol %": "mol%", "m3/h": "m³/h"}


def valve_name(label):
    return label if label == "교반기 속도" else f"{label} 밸브"


COOLING = ["reactor_cooling_water_inlet_temperature", "condenser_cooling_water_inlet_temperature"]
# 내려받는 파일의 열 이름. 시각, 측정값, 밸브, 냉각수 입구 온도 순서
COLUMNS = ["시각 (h)", *(f"{label} ({UNIT_LABELS.get(v.unit, v.unit)})" for label, v in zip(
    [*MEASUREMENT_LABELS, *(valve_name(label) for label, _ in VALVE_LABELS)], [*TEP_SCHEMA.measurements, *TEP_SCHEMA.manipulated_variables], strict=True)), "반응기 냉각수 입구 온도 (℃)", "응축기 냉각수 입구 온도 (℃)"]
PURGE_WHEN = [choice("purge_when", "퍼지 손대는 때", "valve", WHEN, "clock"),
              number("purge_hours", "몇 시간", "valve", 0, 48, 0.5, 0, "h")]

# 한 값만 바꿔 호기 4대를 48시간 돌렸을 때 멈추거나 발산하지 않는 범위. base 는 엔진의 기준 상태를 반올림한 값이다
TARGETS = [number(name, label, "target", low, high, step, None, unit, place, empty="기준", base=base) for name, label, low, high, step, base, unit, place in (
    ("reactor_pressure", "반응기 압력", 2500, 2900, 5, 2705, "kPa", "reactor"),
    ("reactor_temperature", "반응기 온도", 116, 126, 0.1, 120.4, "℃", "reactor"),
    ("reactor_level", "반응기 액위", 55, 90, 1, 75, "%", "reactor"),
    ("separator_level", "분리기 액위", 20, 80, 1, 50, "%", "separator"),
    ("stripper_level", "스트리퍼 액위", 20, 80, 1, 50, "%", "stripper"),
    ("pct_g", "G 비율", 20, 80, 0.1, 53.7, "mol%", "stripper"),
    ("ya", "A 비율", 45, 65, 0.1, 55.0, "%", "reactor"),
    ("yac", "A+C 비율", 54, 65, 0.1, 58.6, "mol%", "reactor"),
)]

AFTER_PURGE = VALVES.index("purge_valve") + 1  # 퍼지를 언제 손댈지는 화면에서 퍼지 밸브 바로 아래에 놓인다
VARIABLES = {v["name"]: v for v in [*ENVIRONMENT, *PEOPLE, *CONTROLLER, *ACCIDENT_VARIABLES,
                                    *VALVE_VARIABLES[:AFTER_PURGE], *PURGE_WHEN, *VALVE_VARIABLES[AFTER_PURGE:], *TARGETS]}
DEFAULTS = {name: v["default"] for name, v in VARIABLES.items()}
HUMAN = [name for name, v in VARIABLES.items() if v["group"] in ("people", "controller", "valve", "target")]
TIMING = [name for name in HUMAN if name.endswith(("_when", "_hours", "_for"))]  # 혼자서는 아무 일도 하지 않는 값
HUMAN_ACTS = [name for name in HUMAN if name not in TIMING]
ACCIDENT_LEVELS = [f"accident_{n}" for n in ACCIDENTS]

CARDS = {
    "summer": {"label": "한여름", "options": [number("rise", "냉각수 +", "", 0, 5, 0.5, 3, "℃")]},
    "fouling": {"label": "때가 낀 설비", "options": [number("reactor", "반응기", "", 0, 35, 0.5, 0, "%"), number("condenser", "응축기", "", 0, 25, 0.5, 12.5, "%")]},
    "late": {"label": "늦게 움직인 작업자", "options": [
        choice("hours", "압력 경보", "", {1: "1시간 뒤", 4: "4시간 뒤", 8: "8시간 뒤", 12: "12시간 뒤"}, 4), number("cut", "감산", "", 1, 50, 1, 30, "%")]},
    "wrong": {"label": "잘못 만진 작업자", "options": [
        choice("action", "한 일", "", {"purge": "퍼지 20%", "boost": "10% 증산", "both": "둘 다"}, "purge"), number("hours", "압력 경보 뒤", "", 0, 12, 0.5, 0, "h")]},
    "feed": {"label": "원료가 바뀐 공장", "options": [number("level", "조성 흔들림", "", 0, 1, 0.05, 1, "")]},
    "representative": {"label": "대표 사고", "options": []},
}
WORKER_CARDS = ("late", "wrong")
REPRESENTATIVE = {"accident_6": 1, "accident_6_at": 8, "accident_2": 1, "accident_2_at": 8}
PRESETS = {"대표 사고": {"values": REPRESENTATIVE, "cards": [], "later": "production2"}}


def card_values(card, o):
    """카드가 채우는 변수"""
    if card == "summer":
        return {"reactor_cw_rise": o["rise"], "condenser_cw_rise": o["rise"], "cooling_swing": True}
    if card == "fouling":
        return {name: o[key] for name, key in (("reactor_fouling", "reactor"), ("condenser_fouling", "condenser")) if o[key]}
    if card == "late":
        return {"production": 100 - o["cut"], "production_when": "alarm", "production_hours": o["hours"], "production_for": None}
    if card == "wrong":
        values = {}
        if o["action"] != "boost":
            values |= {"purge_valve": 20, "purge_when": "alarm", "purge_hours": o["hours"]}
        if o["action"] != "purge":
            values |= {"production2": 110, "production2_when": "alarm", "production2_hours": o["hours"], "production2_for": None}
        return values
    if card == "feed":
        return {"accident_8": o["level"], "accident_8_at": 0}
    return dict(REPRESENTATIVE)


def check_value(v, value):
    """형식과 범위가 맞지 않으면 ValueError. 범위 비교라 NaN 과 무한대도 걸린다."""
    if v["kind"] == "switch":
        ok, allowed = type(value) is bool, "true 또는 false"
    elif v["kind"] == "choice":
        options = [option for option, _ in v["options"]]
        ok, allowed = type(value) is type(options[0]) and value in options, ", ".join(map(str, options))
    elif value is None:
        ok, allowed = v["default"] is None, "숫자"
    else:
        ok = type(value) in ((int,) if v.get("whole") else (int, float)) and v["low"] <= value <= v["high"]
        allowed = f"{v['low']}~{v['high']}{v['unit']}"
    if not ok:
        raise ValueError(f"{v['label']} 값은 {allowed} 만 됩니다.")


def check_keys(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"{', '.join(keys)} 를 가진 객체여야 합니다.")


def check_options(card, options):
    if type(card) is not str or card not in CARDS:
        raise ValueError("없는 카드입니다.")
    specs = CARDS[card]["options"]
    check_keys(options, [v["name"] for v in specs])
    for v in specs:
        check_value(v, options[v["name"]])


def check_combination(value):
    """저장한 조합: {"values": 직접 넣은 값, "cards": [{"card", "options", "filled"}], "later": 감산·증산 중 나중에 고친 쪽}"""
    check_keys(value, ["values", "cards", "later"])
    if type(value["values"]) is not dict or type(value["cards"]) is not list or value["later"] not in ("production", "production2"):
        raise ValueError("조합의 형식이 맞지 않습니다.")
    for name, x in value["values"].items():
        if name not in VARIABLES:
            raise ValueError(f"모르는 변수입니다: {name[:40]}")
        check_value(VARIABLES[name], x)
    seen = set()
    for card in value["cards"]:
        check_keys(card, ["card", "options", "filled"])
        check_options(card["card"], card["options"])
        if card["card"] in seen:
            raise ValueError("같은 카드가 두 번 들어 있습니다.")
        seen.add(card["card"])
        filled = card["filled"]
        if type(filled) is not list or any(type(name) is not str or name not in card_values(card["card"], card["options"]) for name in filled):
            raise ValueError("카드가 채우는 변수가 아닙니다.")


def has_human_act(c):
    return any(c[name] != DEFAULTS[name] for name in HUMAN_ACTS)


def same_start(c):
    """감산·증산 둘이 같은 시각에 시작하는지"""
    return (c["production"] != 100 != c["production2"] and c["production_when"] == c["production2_when"]
            and c["production_hours"] == c["production2_hours"])


def moment(c, prefix):
    hours = c[f"{prefix}_hours"]
    if c[f"{prefix}_when"] == "alarm":
        return f"첫 압력 경보 {hours:g}시간 뒤" if hours else "첫 압력 경보가 울리면"
    return f"{hours:g}시간에" if hours else "처음부터"


def phrase(name, c):
    """변수 하나를 글로"""
    v, x = VARIABLES[name], c[name]
    if v["kind"] == "switch":
        return f"{v['label']} {'켬' if x else '끔'}"
    if v["kind"] == "choice":
        return dict(v["options"])[x]
    if x is None:
        return f"{v['label']} {v['empty']}"
    if name.startswith("production") and name not in TIMING:
        length = c[f"{name}_for"]
        return f"생산량 {x:g}% ({moment(c, name)}{f', {length:g}시간 동안' if length else ''})"
    if v["group"] == "accident" and not name.endswith("_at"):
        return f"{v['label']} {x:g} ({c[name + '_at']:g}시간에 켬)" if x else f"{v['label']} 끔"
    if name == "purge_valve":
        return f"퍼지 밸브 {x:g}% ({moment(c, 'purge')})"
    if name == "purge_habit":
        return f"압력 경보마다 퍼지 80%로 {x:g}시간"
    if v["group"] == "valve" and name not in TIMING:
        return f"{valve_name(v['label'])} {x:g}%"
    if v["group"] == "target":
        return f"{v['label']} 목표 {x:g}{v['unit']}"
    plus = "+" if name.endswith("_rise") else ""
    return f"{v['label']} {plus}{x:g}{v['unit']}"


def change_text(name, x):
    """도중에 바꾼 변수의 (이름, 값)"""
    v, parent = VARIABLES[name], name.rsplit("_", 1)[0]
    label = v["label"]
    if name in VALVES:
        label = valve_name(label)
    elif v["group"] == "target":
        label += " 목표"
    elif name == "purge_hours":
        label = f"{VARIABLES['purge_when']['label']} {label}"
    elif parent in VARIABLES:
        label = f"{VARIABLES[parent]['label']} {label}"
    if v["kind"] == "choice":
        return label, dict(v["options"])[x]
    if v["kind"] == "switch" or name in ACCIDENT_LEVELS and not x:
        return label, "켬" if x else "끔"
    return label, v["empty"] if x is None else f"{x:g}{v['unit']}"


def describe(c):
    """지금 걸린 조건을 묶음마다 한 줄로"""
    changed = [name for name in VARIABLES if c[name] != DEFAULTS[name]]
    environment = [phrase(name, c) for name in changed if VARIABLES[name]["group"] == "environment" and name not in ("unit", "seed")]
    accidents = [phrase(f"accident_{n}", c) for n in ACCIDENTS if c[f"accident_{n}"]]
    human = [phrase(name, c) for name in changed if name in HUMAN_ACTS]
    return [", ".join([f"{c['unit']}호기", f"시드 {c['seed']}", *(environment or ["기준 환경"])]), ", ".join(accidents) or "사고 없음", *([", ".join(human)] if human else [])]


def engine_key(unit, seed, shift, stick, swing, habit, accidents):
    """같은 계산이 되는 조건은 같은 값이 나온다. 호기는 채널 값으로만 달라지므로 합친 값을 쓴다."""
    total = {ch: BASE[ch] + UNITS[unit].get(ch, 0) + shift.get(ch, 0) for ch in BASE}
    return (seed, *(round(total[ch], 6) for ch in sorted(total)), stick, bool(swing), habit, frozenset(accidents))


def table_keys(path):
    keys = set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            accidents = {(int(row[n]), float(row[level]), 0.0 if row["cause"] == "원료 조성 변동" else 8.0)
                         for n, level in (("other_idv", "other_idv_level"),) if row[n]}
            if float(row["a_loss_level"]):
                accidents.add((6, float(row["a_loss_level"]), 8.0))
            shift = {4: float(row["reactor_cw_in_C"]) - BASE[4], 5: float(row["condenser_cw_in_C"]) - BASE[5],
                     **{ch: float(row[col]) / HEAT_LOSS[ch] for ch, col in ((9, "reactor_heat_loss_pct"), (10, "condenser_heat_loss_pct"))}}
            keys.add(engine_key(1, int(row["seed"]), shift, float(row["valve_stick_pct"]), int(row["cooling_swing"]), float(row["purge_hold_h"]), accidents))
    return keys


TABLE_KEYS = table_keys(Path(__file__).with_name("runs.csv"))
# test_live.py 가 돌려 보는 장면: 대표 사고를 그대로 두거나, 12시간에 감산하거나, 퍼지를 80%에 묶는다
SCENES = [{**DEFAULTS, **REPRESENTATIVE, **acts} for acts in (
    {}, {"production": 70, "production_hours": 12}, {"purge_valve": 80, "purge_hours": 12})]


def shift_of(c):
    return {ch: c[name] / HEAT_LOSS.get(ch, 1) for ch, name in CHANNELS.items()}


def tried(c):
    """실제로 돌려 본 조건과 같은지. 조작은 경보마다 퍼지 80% 만 표에 있다."""
    if c in SCENES:
        return True
    if any(c[name] != DEFAULTS[name] for name in HUMAN_ACTS if name != "purge_habit"):
        return False
    accidents = {(n, float(c[f"accident_{n}"]), float(c[f"accident_{n}_at"])) for n in ACCIDENTS if c[f"accident_{n}"]}
    return engine_key(c["unit"], c["seed"], shift_of(c), c["valve_stick"], c["cooling_swing"], c["purge_habit"], accidents) in TABLE_KEYS


def catalog():
    """화면이 그릴 변수와 카드 목록"""
    bases = {name: {unit: (BASE[ch] + extra.get(ch, 0)) * HEAT_LOSS.get(ch, 1) for unit, extra in UNITS.items()} for ch, name in CHANNELS.items()}
    return {"variables": list(VARIABLES.values()), "bases": bases, "presets": PRESETS,
            "cards": [{"card": name, **card} for name, card in CARDS.items() if name != "representative"]}
