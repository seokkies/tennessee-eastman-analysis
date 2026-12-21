"""테네시 이스트만 공정을 돌리면서 화면의 조작을 받는 서버. 내 운전과 견줄 운전을 같은 시드로 함께 계산한다."""
import argparse
import copy
import csv
import json
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from sim import (ALARM_N, ALARM_P, BASE, DT, EVERY, LEVELS_ON, PRESSURE, PURGE, PURGE_HOLD, REACTOR_CW, UNITS,
                 RickerMultiLoopController, TennesseeEastmanProcess, cooling_swing, lib)
from tep_studio import TEP_SCHEMA

from conditions import (ACCIDENTS, CARDS, COLUMNS, COOLING, DEFAULTS, HUMAN, TARGETS, UNIT_LABELS, VALVE_LABELS, VALVES, VARIABLES, WORKER_CARDS,
                        card_values, catalog, change_text, check_combination, check_keys, check_options, check_value, describe, has_human_act,
                        phrase, same_start, shift_of, tried, valve_name)
from forecast import Forecast, describe_model

LAST = round(48 / DT)
HISTORY = round(0.1 / DT)  # 압력 그래프의 점 간격(스텝)
PUBLISH_SEC = 0.05
TRIP_P = 3000
MEASUREMENTS = [v.name for v in TEP_SCHEMA.measurements]
COOLING_AT = [[v.name for v in TEP_SCHEMA.additional_measurements].index(name) for name in COOLING]
RECORD = ["time_h", *MEASUREMENTS, *VALVES, *COOLING]  # 기록 한 줄의 열. 화면과 파일에는 같은 순서의 COLUMNS 로 보인다
TABLE = [RECORD.index(name) for name in ("time_h", "reactor_pressure", "reactor_temperature", "reactor_level", "feed_A_flow", "purge_flow",
                                         "reactor_cooling_water_valve", "reactor_cooling_water_inlet_temperature")]
TABLE_EVERY = round(0.5 / DT / EVERY)
SLOTS = ("production", "production2")
STOPS = {f"{side} {engine}": f"{korean} {'높음' if side == 'High' else '낮음'}" for side in ("High", "Low") for engine, korean in (
    ("Reactor Pressure", "반응기 압력"), ("Reactor Temperature", "반응기 온도"), ("Reactor Liquid Level", "반응기 액위"),
    ("Separator Liquid Level", "분리기 액위"), ("Stripper Liquid Level", "스트리퍼 액위"))}

# 평소 범위 밖 판정: 범위 폭의 0.5배 넘게 벗어난 채 15분 이어지면 켠다
RULE_K = 0.5
RULE_MINUTES = 15
RULE_N = max(1, round((RULE_MINUTES / 60) / (DT * EVERY)))  # 36초(0.01h) 줄 기준 25줄
EDGE_HI, EDGE_LO = 99.5, 0.5
VALVE_BAND = 5.0  # 표에 없는 밸브 9개는 시작 값 ±5%p 를 평소 범위로 본다

FROM_TABLE = {
    "반응기 압력": "reactor_pressure", "반응기 온도": "reactor_temperature", "반응기 액위": "reactor_level",
    "분리기 온도": "separator_temperature", "분리기 액위": "separator_level", "스트리퍼 액위": "stripper_level",
    "생산량": "stripper_underflow", "퍼지 밸브": "purge_valve", "반응기 냉각수 밸브": "reactor_cooling_water_valve",
    "응축기 냉각수 밸브": "separator_cooling_water_valve",
}
FLOOR_EQUIP = {
    "reactor_pressure": "reactor", "reactor_temperature": "reactor", "reactor_level": "reactor",
    "reactor_cooling_water_valve": "reactor",
    "separator_temperature": "separator", "separator_level": "separator", "purge_valve": "separator",
    "separator_cooling_water_valve": "condenser",
    "stripper_level": "stripper", "stripper_underflow": "stripper",
}
VALVE_EQUIP = {
    "a_feed_valve": "mixer", "d_feed_valve": "mixer", "e_feed_valve": "mixer",
    "ac_feed_valve": "stripper", "compressor_recycle_valve": "compressor",
    "purge_valve": "separator", "separator_underflow_valve": "separator",
    "stripper_underflow_valve": "stripper", "stripper_steam_valve": "reboiler",
    "reactor_cooling_water_valve": "reactor", "separator_cooling_water_valve": "condenser",
    "reactor_agitator_speed": "reactor",
}
VALVE_GUARDED = {
    "reactor_cooling_water_valve": [("reactor_temperature", "반응기 온도"), ("reactor_pressure", "반응기 압력")],
    "separator_cooling_water_valve": [("separator_temperature", "분리기 온도")],
}
MONITORED_EQUIPS = ("reactor", "separator", "condenser", "stripper")
BASELINE_COLS = (
    "feed_A_flow", "feed_D_flow", "feed_E_flow", "feed_AC_flow",
    "reactor_feed_flow", "recycle_flow", "purge_flow",
    "separator_underflow", "stripper_underflow", "compressor_work",
    "reactor_cooling_water_valve", "separator_cooling_water_valve",
    "stripper_steam_valve", "reactor_agitator_speed",
)

_NORMAL_CACHE = {}


def _rule_entry(col, korean, kind, floor_light, unit, mean, low, high):
    return {"column": col, "korean": korean, "kind": kind, "floor_light": floor_light, "unit": UNIT_LABELS.get(unit, unit),
            "mean": float(mean), "low": float(low), "high": float(high), "equip": FLOOR_EQUIP.get(col) or VALVE_EQUIP[col]}


def load_unit_normal(unit):
    """호기 표(unit{n}.csv)의 '정상 한계(냉각 흔들림)' 10개 항목. 표가 없거나 항목이 빠졌으면 None."""
    if unit in _NORMAL_CACHE:
        return _NORMAL_CACHE[unit]
    here = Path(__file__).resolve().parent
    rules = None
    # 컨테이너는 /work/tables, 저장소는 stage1/tables 에 둔다
    for path in (here / "tables" / f"unit{unit}.csv", here.parent / "stage1" / "tables" / f"unit{unit}.csv"):
        if path.is_file():
            try:
                with open(path, encoding="utf-8-sig") as f:
                    by_name = {r["항목"]: r for r in csv.DictReader(f) if r["구분"] == "정상 한계(냉각 흔들림)"}
                missing = [ko for ko in FROM_TABLE if ko not in by_name]
                if missing:
                    print(f"경고: {path} 에 {', '.join(missing)} 평소 범위가 없어 3D 꼬리표·바닥 빛을 끕니다.", flush=True)
                else:
                    rules = [_rule_entry(col, ko, "밸브" if col in VALVES else "공정값", True,
                                         by_name[ko]["단위"], by_name[ko]["값"], by_name[ko]["아래"], by_name[ko]["위"])
                             for ko, col in FROM_TABLE.items()]
            except (OSError, KeyError, ValueError, TypeError) as error:
                print(f"경고: {path} 를 읽지 못해({error!r}) 3D 꼬리표·바닥 빛을 끕니다.", flush=True)
                rules = None
            break
    else:
        print(f"경고: {unit}호기 평소 범위 표(unit{unit}.csv)가 없어 3D 꼬리표·바닥 빛을 끕니다.", flush=True)
    _NORMAL_CACHE[unit] = rules
    return rules


def _over_dist(v, lo, hi):
    w = hi - lo
    return max(v - hi, lo - v, 0.0) / w if w > 0 else 0.0


def condition_start_h(c):
    """사고·설비 조건이 실제로 켜지는 시각(h). 바로 켜지는 조건이면 0, 조건이 없으면 None."""
    timed = [float(c[f"accident_{n}_at"]) for n in ACCIDENTS if c[f"accident_{n}"] > 0]
    for slot in SLOTS:
        if c[slot] != 100 and c[f"{slot}_when"] == "clock":
            timed.append(float(c[f"{slot}_hours"]))
    if c["purge_valve"] is not None and c["purge_when"] == "clock":
        timed.append(float(c["purge_hours"]))
    immediate = bool(
        any(shift_of(c).values())
        or c["valve_stick"] > 0
        or any(c[name] is not None for i, name in enumerate(VALVES) if i != PURGE)
        or any(c[v["name"]] is not None for v in TARGETS)
    )
    if immediate:
        return 0.0
    return min(timed) if timed else None


def shown_pressure_alarm(shown_over, stopped=None):
    """3D 압력 경보. 문턱 위 줄이 ALARM_N 줄 이어졌거나 '반응기 압력 높음'으로 멈췄을 때만 켠다."""
    return shown_over >= ALARM_N or bool(stopped) and stopped["message"] == STOPS["High Reactor Pressure"]


def compute_onset_h(c):
    """판정을 시작하는 시각(h). 0시간에 켠 조건도 시뮬레이터가 자리잡는 2시간은 거른다."""
    start = condition_start_h(c)
    return 2.0 if start is None else max(2.0, start)


class Monitor:
    """36초 줄마다 평소 범위 밖(폭의 0.5배 넘게 15분) 꼬리표·바닥 빛·설비 줄 구간을 판정한다."""

    def __init__(self, unit, rules, controls, initial_values):
        self.unit = unit
        self.source = f"unit{unit}.csv"
        have = {r["column"] for r in rules}
        self.rules = rules + [
            _rule_entry(col, valve_name(label), "밸브", False, "%", initial_values[col],
                        max(0.0, initial_values[col] - VALVE_BAND), min(100.0, initial_values[col] + VALVE_BAND))
            for col, (label, _) in zip(VALVES, VALVE_LABELS, strict=True) if col not in have]
        self.rule_map = {r["column"]: r for r in self.rules}
        self.valve_rules = [r for r in self.rules if r["kind"] == "밸브"]
        self.floor_rules = [r for r in self.rules if r["floor_light"]]
        self.onset_h = compute_onset_h(controls)
        start = condition_start_h(controls)
        self.base_until = self.onset_h if start is None else start  # 이 시각에 끝나는 줄까지 기준선에 넣는다

        self.baselines = {}
        for col in BASELINE_COLS:
            if col in self.rule_map:
                self.baselines[col] = self.rule_map[col]["mean"]
            else:
                self.baselines[col] = float(initial_values.get(col, 1.0))
        self._base_sums = {col: 0.0 for col in BASELINE_COLS if col not in self.rule_map}
        self._base_cnt = 0

        self.runs = {r["column"]: 0 for r in self.rules}
        self.col_state = {
            r["column"]: {"active": False, "over": 0.0, "side": 0, "saturated": False, "value": float(initial_values.get(r["column"], r["mean"]))}
            for r in self.rules
        }
        self.spans = {k: [] for k in (*MONITORED_EQUIPS, "reactor_alarm")}
        self._open_span = {k: None for k in self.spans}
        self.pressure_alarm = False
        self.manual_cols = {}
        self.last_t = 0.0

    def update_onset(self, controls, current_t):
        cand = compute_onset_h(controls)
        self.onset_h = cand if current_t <= 0 else min(self.onset_h, cand)
        start = condition_start_h(controls)
        if current_t <= 0:
            self.base_until = cand if start is None else start
        else:
            self.base_until = min(self.base_until, current_t if start is None else max(current_t, start))

    def _touch_span(self, key, active, t):
        t_r = round(float(t), 4)
        if active:
            if self._open_span[key] is None:
                span = [t_r, t_r]
                self.spans[key].append(span)
                self._open_span[key] = span
            else:
                self._open_span[key][1] = t_r
        else:
            self._open_span[key] = None

    def record_row(self, t, values, pressure_alarm, manual_cols, regular=True, new_row=True):
        """new_row=False 는 이미 센 시각의 줄을 정지 정보로 다시 넣는 경우라 15분 줄 수를 늘리지 않는다."""
        self.last_t = float(t)
        self.pressure_alarm = bool(pressure_alarm)
        self.manual_cols = dict(manual_cols)

        # 조건이 켜지기 전 유량·동력 평균을 기준선으로 다듬어 흐름 점 속도 흔들림을 줄인다
        if regular and t <= self.base_until + 1e-6:
            self._base_cnt += 1
            for col in self._base_sums:
                self._base_sums[col] += float(values.get(col, 0.0))
                self.baselines[col] = self._base_sums[col] / self._base_cnt

        for r in self.rules:
            col = r["column"]
            if col not in values:
                continue
            v = float(values[col])
            d = _over_dist(v, r["low"], r["high"])
            side = 1 if v > r["high"] else (-1 if v < r["low"] else 0)
            # 끝 시각이 onset_h 인 줄은 조건 전 구간이라 그다음 줄부터 센다
            judged = t > self.onset_h + 1e-6 and d > RULE_K
            if regular:
                self.runs[col] = self.runs[col] + 1 if judged else 0
            elif judged and new_row and self.runs[col] >= RULE_N - 1:
                # 정지 마지막 줄은 36초가 안 돼도 한 줄로 쳐서, 직전까지 24줄이었으면 켠다
                self.runs[col] = RULE_N
            active = self.runs[col] >= RULE_N and d > RULE_K
            saturated = active and r["kind"] == "밸브" and (v >= EDGE_HI or v <= EDGE_LO)
            self.col_state[col] = {"active": active, "over": d, "side": side, "saturated": saturated, "value": v}

        # 설비 줄에 그릴 설비별 바닥 빛 구간과 반응기 압력 경보 구간
        equip_on = {eq: False for eq in MONITORED_EQUIPS}
        for r in self.floor_rules:
            if self.col_state[r["column"]]["active"]:
                equip_on[FLOOR_EQUIP[r["column"]]] = True
        for eq in MONITORED_EQUIPS:
            self._touch_span(eq, equip_on[eq], t)
        self._touch_span("reactor_alarm", self.pressure_alarm, t)

    def view(self, controls, layers, stopped, current_t):
        by_wrong = any(x["card"] == "wrong" and "purge_valve" in x["filled"] for x in layers)
        by_feed = any(x["card"] == "feed" and "accident_8" in x["filled"] for x in layers)

        manual_valves = {}
        for col, kind in self.manual_cols.items():
            if col == "purge_valve" and kind == "purge_manual" and by_wrong:
                manual_valves[col] = f"{CARDS['wrong']['label']}가 바꿈"
            else:
                manual_valves[col] = "사람이 바꿈"

        active_cols = {}
        for col, st in self.col_state.items():
            if st["active"]:
                active_cols[col] = {
                    "side": st["side"],
                    "over": round(st["over"], 3),
                    "saturated": st["saturated"],
                }

        is_tripped = bool(stopped)
        active_valves = []
        all_active_valves = []
        saturated_valves = []

        for r in self.valve_rules:
            col = r["column"]
            st = self.col_state[col]
            if not st["active"]:
                continue
            all_active_valves.append(col)
            if st["saturated"] and col not in manual_valves:  # 사람이 고정한 밸브는 제어기가 못 막는 것이 아니다
                saturated_valves.append(col)
            val = st["value"]
            opening = val >= r["mean"]
            remaining = max(0.0, 100.0 - val) if opening else max(0.0, val)

            steady_note = ""
            if not is_tripped and col in VALVE_GUARDED:
                steady_parts = []
                for g_col, g_short in VALVE_GUARDED[col]:
                    g_out = self.col_state.get(g_col, {}).get("active", False)
                    g_alarm = g_col == "reactor_pressure" and self.pressure_alarm
                    if not g_out and not g_alarm:
                        steady_parts.append(g_short)
                if len(steady_parts) == 2:
                    steady_note = f"{steady_parts[0]}·압력 그대로"
                elif len(steady_parts) == 1:
                    steady_note = f"{steady_parts[0]} 그대로"

            active_valves.append({
                "column": col,
                "korean": r["korean"],
                "equip": r["equip"],
                "mean": round(r["mean"], 2),
                "low": round(r["low"], 2),
                "high": round(r["high"], 2),
                "value": round(val, 2),
                "over": round(st["over"], 3),
                "opening": opening,
                "remaining": round(remaining, 1),
                "saturated": st["saturated"],
                "steady_note": steady_note,
                "by": manual_valves.get(col),
            })
        active_valves.sort(key=lambda x: x["over"], reverse=True)
        top_valves = active_valves[:3]

        floors = {}
        any_floor = False
        for eq in MONITORED_EQUIPS:
            items = []
            for r in self.floor_rules:
                if FLOOR_EQUIP[r["column"]] != eq:
                    continue
                st = self.col_state[r["column"]]
                if not st["active"]:
                    continue
                side = st["side"]
                items.append({
                    "column": r["column"],
                    "korean": r["korean"],
                    "kind": r["kind"],
                    "unit": r["unit"],
                    "value": round(st["value"], 3),
                    "over": round(st["over"], 3),
                    "side": side,
                    "side_text": "평소보다 높음" if side > 0 else "평소보다 낮음" if side < 0 else "",
                    "short_side": "높음" if side > 0 else "낮음" if side < 0 else "",
                })
            items.sort(key=lambda x: x["over"], reverse=True)
            if items:
                any_floor = True
            floors[eq] = {
                "active": bool(items),
                "primary": items[0] if items else None,
                "items": items,
            }

        # 활성 사고 위치 (관 옆 작은 "사고" 팻말용. 이미 정지했으면 정지 시각 기준)
        eff_t = stopped["hours"] if stopped else current_t
        fault_places = []
        for n in ACCIDENTS:
            if n == 8 and by_feed:
                continue
            if controls[f"accident_{n}"] > 0 and eff_t + 1e-6 >= controls[f"accident_{n}_at"]:
                v = VARIABLES[f"accident_{n}"]
                fault_places.append({
                    "id": n,
                    "label": v["label"],
                    "place": v.get("place", "feed"),
                    "at": round(float(controls[f"accident_{n}_at"]), 3),
                })

        # 3D 왼쪽 위 한 줄 상태
        if stopped:
            summary_level = "trip"
            summary_text = f"공정 정지 · {stopped['message']}" if stopped["kind"] == "shutdown" else "계산 중단 · 계산 발산"
        elif self.pressure_alarm:
            summary_level = "alarm"
            summary_text = "압력 경보 · 반응기 압력 문턱 넘음"
        elif saturated_valves:
            summary_level = "sat"
            summary_text = "더 못 막음 · 밸브 여유 없음"
        elif active_valves:
            summary_level = "comp"
            has_auto = any(v["by"] is None for v in active_valves)
            summary_text = "제어기가 막는 중" if has_auto else "사람이 밸브를 바꿈"
        elif any_floor:
            summary_level = "comp"
            summary_text = "평소 범위 밖 · 공정 변화 중"
        else:
            summary_level = "ok"
            summary_text = "평소 범위 안"

        return {
            "unit": self.unit,
            "source": self.source,
            "onset_h": round(self.onset_h, 4),
            "rule_k": RULE_K,
            "rule_minutes": RULE_MINUTES,
            "alarm_pressure": ALARM_P,
            "trip_pressure": TRIP_P,
            "pressure_alarm": self.pressure_alarm,
            "summary_level": summary_level,
            "summary_text": summary_text,
            "baselines": {k: round(v, 5) for k, v in self.baselines.items()},
            "normal": {
                r["column"]: {
                    "korean": r["korean"],
                    "kind": r["kind"],
                    "unit": r["unit"],
                    "mean": r["mean"],
                    "low": r["low"],
                    "high": r["high"],
                    "floor_light": r["floor_light"],
                    "equip": r["equip"],
                }
                for r in self.rules
            },
            "active_cols": active_cols,
            "valves": top_valves,
            "all_active_valves": all_active_valves,
            "saturated_valves": saturated_valves,
            "manual_valves": manual_valves,
            "floors": floors,
            "spans": {k: [list(s) for s in v] for k, v in self.spans.items()},
            "fault_places": fault_places,
        }


class Plant:
    """공장 한 대와 제어기. 한 스텝 안의 순서는 stage1/sim.py 의 simulate 와 같다."""

    def __init__(self, controls, track_monitor=False):
        self.base = {ch: BASE[ch] + UNITS[controls["unit"]].get(ch, 0) for ch in BASE}
        self.swing = cooling_swing(controls["seed"], 48)
        self.sim, self.controller = TennesseeEastmanProcess(ms_flag=LEVELS_ON), RickerMultiLoopController()
        self.measured, _ = self.sim.reset(mode="mode1", seed=controls["seed"])
        self.controller.reset(self.measured, time=0.0)
        self.normal = self.controller.setpoints
        self.valves = self.sim.state[38:50].copy()
        self.history = [round(float(self.measured[PRESSURE]), 1)]
        self.rows = []  # 내려받을 기록. 36초마다 시각, 측정값, 밸브, 냉각수 입구 온도
        self.stopped = self.alarm_at = self.cut_at = None
        self.over, self.hold_until = 0, -1.0
        self.shown_over = 0  # 화면 경보용. 퍼지를 붙잡는 동안에도 문턱 위 줄을 이어 센다
        self.controls, self.since = {}, {}
        self.monitor = None
        self.change(0, controls)
        self.cooling = [self.channels[ch] for ch in (4, 5)]
        if track_monitor and (rules := load_unit_normal(controls["unit"])):
            self.monitor = Monitor(controls["unit"], rules, self.controls, self.current_values())

    def current_values(self):
        return dict(zip(MEASUREMENTS + VALVES, [*self.measured.tolist(), *self.valves.tolist()]))

    def fork(self, k, controls):
        """지금 상태에서 갈라져 다른 조건으로 이어 가는 사본"""
        twin = copy.copy(self)
        twin.sim = TennesseeEastmanProcess(ms_flag=LEVELS_ON)
        twin.sim.reset(mode="mode1", seed=controls["seed"])
        twin.sim.restore(self.sim.snapshot())
        twin.controller = copy.copy(self.controller)
        twin.controller._state = dict(self.controller._state)
        twin.history, twin.rows, twin.since = list(self.history), list(self.rows), dict(self.since)
        twin.monitor = None  # 비교 운전은 3D 판정 상태를 공유하지 않는다
        twin.change(k, controls)
        return twin

    def change(self, k, c):
        """k 번째 스텝부터 쓸 조건"""
        for slot in SLOTS:  # 이미 지난 시각을 넣으면 고친 때부터 센다
            names = [slot, f"{slot}_when", f"{slot}_hours", f"{slot}_for"]
            if any(self.controls.get(name) != c[name] for name in names):
                self.since[slot] = k * DT
        self.controls = c
        self.channels = {ch: self.base[ch] + extra for ch, extra in shift_of(c).items()}
        for ch, value in self.channels.items():
            lib.tep_set_walk(self.sim.kernel._handle, ch, value)
        self.set_swing(k)
        lib.tep_set_stick(self.sim.kernel._handle, REACTOR_CW, c["valve_stick"])
        self.accidents = [(n - 1, c[f"accident_{n}"], c[f"accident_{n}_at"]) for n in ACCIDENTS if c[f"accident_{n}"]]
        self.held = [(i, c[name]) for i, name in enumerate(VALVES) if c[name] is not None and i != PURGE]
        self.targets = replace(self.normal, **{v["name"]: c[v["name"]] for v in TARGETS if c[v["name"]] is not None})
        self.controller.enable_overrides = c["overrides"]
        if not c["purge_habit"]:
            self.hold_until = -1.0
        self.production = None  # 목표가 바뀌었으니 같은 생산량이라도 다시 넣는다
        self.set_production(k * DT)
        if self.monitor is not None:
            self.monitor.update_onset(c, k * DT)

    def set_swing(self, k):
        if self.controls["cooling_swing"]:
            for ch in (4, 5):
                lib.tep_set_walk(self.sim.kernel._handle, ch, self.channels[ch] + self.swing[k // EVERY])

    def begins(self, prefix):
        """시작하는 시각. 기다리는 경보가 아직 안 울렸으면 무한대."""
        hours = self.controls[f"{prefix}_hours"]
        if self.controls[f"{prefix}_when"] == "clock":
            return hours
        return float("inf") if self.alarm_at is None else self.alarm_at + hours

    def wanted_production(self, t):
        """지금 쓸 생산량 목표(%). 둘이 겹치면 늦게 시작한 쪽을 쓴다."""
        c, latest, rate = self.controls, -1, 100
        for slot in SLOTS:
            start = max(self.begins(slot), self.since[slot])
            if c[slot] != 100 and latest <= start <= t and (c[f"{slot}_for"] is None or t < start + c[f"{slot}_for"]):
                latest, rate = start, c[slot]
        return rate

    def set_production(self, t):
        rate = self.wanted_production(t)
        if rate != self.production:
            self.production = rate
            if rate < 100 and self.cut_at is None:
                self.cut_at = t
            self.controller.setpoints = replace(self.targets, production_rate=self.normal.production_rate * (rate / 100))

    def record(self, t):
        self.rows.append(np.r_[t, self.measured, self.valves, self.cooling])

    def step(self, k):
        if self.stopped:
            return
        c, t = self.controls, k * DT
        if k % EVERY == 0:
            self.set_swing(k)
        self.set_production(t)
        action = self.controller.compute_action(self.measured, time=t)[0].copy()
        manual_cols = {}
        for i, value in self.held:
            action[i] = value
            manual_cols[VALVES[i]] = "manual"
        if c["purge_valve"] is not None and t >= self.begins("purge"):
            action[PURGE] = c["purge_valve"]
            manual_cols["purge_valve"] = "purge_manual"
        if c["purge_habit"]:
            if t >= self.hold_until and self.over >= ALARM_N:
                self.hold_until, self.over = t + c["purge_habit"], 0
            if t < self.hold_until:
                action[PURGE] = PURGE_HOLD
                manual_cols["purge_valve"] = "habit"
        disturbances = np.zeros(28)
        disturbances[13] = c["valve_stick"] > 0  # 반응기 냉각수 밸브 고착을 켜는 자리. 폭은 change 에서 넣는다
        for i, level, at in self.accidents:
            if t >= at:
                disturbances[i] = level
        try:
            result = self.sim.advance(action, control_interval=DT, disturbances=disturbances)
        except RuntimeError as error:  # 적분 발산. 공장이 안전 한계로 멈춘 것과 구분한다
            print(error, flush=True)
            self.stopped = {"kind": "error", "hours": round(t, 4), "message": "계산 발산"}
            new_row = bool(k % EVERY or k == 0)  # 나누어떨어지면 이 시각의 줄이 이미 있다
            if new_row:
                self.record(t)
            if self.monitor is not None:
                self.monitor.record_row(t, self.current_values(), shown_pressure_alarm(self.shown_over, self.stopped), manual_cols,
                                        regular=False, new_row=new_row)
            return
        self.measured, self.valves = result.measurements, result.implemented_action
        self.cooling = [result.additional_measurements[i] for i in COOLING_AT]
        pressure = float(self.measured[PRESSURE])
        if result.shutdown_status["terminated"]:
            message = str(result.shutdown_status["message"])
            self.stopped = {"kind": "shutdown", "hours": round(result.time, 4), "message": STOPS.get(message.split("!!")[0], message), "pressure": round(pressure, 1)}
            self.record(result.time)
            if self.monitor is not None:
                self.monitor.record_row(result.time, self.current_values(), shown_pressure_alarm(self.shown_over, self.stopped), manual_cols, regular=False)
            return
        if k % EVERY == EVERY - 1:
            row_t = (k + 1) * DT
            self.record(row_t)
            # 2시간까지는 자리잡는 구간이라 경보로 세지 않는다
            self.over = self.over + 1 if t >= 2 and t >= self.hold_until and pressure > ALARM_P else 0
            self.shown_over = self.shown_over + 1 if t >= 2 and pressure > ALARM_P else 0
            if self.over >= ALARM_N and self.alarm_at is None:
                self.alarm_at = row_t
            if self.monitor is not None:
                self.monitor.record_row(row_t, self.current_values(), shown_pressure_alarm(self.shown_over), manual_cols)
        if (k + 1) % HISTORY == 0:
            self.history.append(round(pressure, 1))

    def view(self):
        return {"stopped": self.stopped, "values": self.current_values(), "history": list(self.history), "alarm_at": self.alarm_at and round(self.alarm_at, 4)}

    def monitor_view(self, layers, current_t):
        if self.monitor is None:
            return None
        return self.monitor.view(self.controls, layers, self.stopped, current_t)


class Session:
    """공장 상태는 loop 를 도는 스레드만 바꾼다. 다른 스레드는 send 로 부탁하고 state 를 읽는다."""

    def __init__(self):
        self.commands = SimpleQueue()
        self.speed = 1800
        self.trials = []  # 끝난 운전의 예측과 결과. 서버를 끄면 사라진다
        self.load({"values": {}, "cards": [], "later": "production2"})
        self.restart()
        self.publish()

    # 화면에서 고른 조건: 직접 넣은 값(manual) 위에 카드(layers)를 켠 차례대로 덮는다

    def load(self, combination):
        self.manual = {name: value for name, value in combination["values"].items() if value != DEFAULTS[name]}
        self.layers = [{"card": x["card"], "options": dict(x["options"]), "filled": list(x["filled"])} for x in combination["cards"]]
        self.later = combination["later"]  # 감산·증산 둘 가운데 나중에 고친 쪽

    def combination(self):
        return {"values": self.manual, "cards": self.layers, "later": self.later}

    @staticmethod
    def fills(layer):
        values = card_values(layer["card"], layer["options"])
        return {name: values[name] for name in layer["filled"]}

    def controls(self):
        c = DEFAULTS | self.manual
        for layer in self.layers:
            c |= self.fills(layer)
        return c

    def touch_production(self, names):
        for slot in SLOTS:
            if any(name.split("_")[0] == slot for name in names):
                self.later = slot

    def set_variable(self, name, value):
        for layer in self.layers:
            layer["filled"] = [x for x in layer["filled"] if x != name]
        self.manual.pop(name, None)
        if value != DEFAULTS[name]:
            self.manual[name] = value
        self.touch_production([name])

    def set_card(self, card, on, options):
        old = next((x for x in self.layers if x["card"] == card), None)
        self.layers = [x for x in self.layers if x is not old]
        if on:
            if old is None and card in WORKER_CARDS and not self.has_accident():
                # 값을 모두 고쳐 사고가 꺼진 대표 사고 카드가 남아 있을 수 있다
                self.layers = [{"card": "representative", "options": {}, "filled": list(card_values("representative", {}))},
                               *(x for x in self.layers if x["card"] != "representative")]
            new = card_values(card, options)
            before = card_values(card, old["options"]) if old else {}
            # 직접 고친 값은 그 값을 정하는 옵션을 바꿨을 때만 다시 채운다
            filled = [x for x in new if not old or x in old["filled"] or x not in before or before[x] != new[x]]
            self.layers.append({"card": card, "options": options, "filled": filled})
            self.touch_production(filled)
        elif not any(x["card"] in WORKER_CARDS for x in self.layers):
            self.layers = [x for x in self.layers if x["card"] != "representative"]

    def has_accident(self):
        """원료 카드가 켠 조성 흔들림은 사고로 치지 않는다"""
        c = self.controls()
        by_feed = any(x["card"] == "feed" and "accident_8" in x["filled"] for x in self.layers)
        return any(c[f"accident_{n}"] for n in ACCIDENTS if not (n == 8 and by_feed))

    def notes(self, c):
        notes = []
        for name in VARIABLES:
            sources = [("직접 넣은 값", self.manual[name])] if name in self.manual else []
            sources += [(f"{CARDS[x['card']]['label']} 카드 값", self.fills(x)[name]) for x in self.layers if name in x["filled"]]
            if len(sources) > 1 and sources[-2][1] != sources[-1][1]:
                notes.append(f"{VARIABLES[name]['label']}: {sources[-2][0]} 대신 {sources[-1][0]}을 씁니다.")
        if same_start(c):
            loser = SLOTS[self.later == SLOTS[0]]
            notes.append(f"시작이 같아 나중에 고른 {phrase(self.later, c)}만 씁니다. {phrase(loser, c)}는 빠집니다.")
        if c["purge_habit"] and c["purge_valve"] is not None:
            notes.append("압력 경보 뒤 퍼지 80%로 두는 동안에는 손으로 묶은 퍼지 값을 쓰지 않습니다.")
        if min(c[slot] for slot in SLOTS) < 70:
            notes.append("생산량 목표를 70% 아래로 낮춰도 실제 제품 유량은 기준의 72% 근처에서 더 내려가지 않았습니다.")
        if (c["reactor_pressure"] or 0) > ALARM_P:
            notes.append(f"압력 목표가 압력 경보선 {ALARM_P:g} kPa보다 높아 사고가 없어도 압력 경보가 울립니다.")
        return notes

    # 운전

    def engine_controls(self):
        """같은 시각에 시작하는 감산·증산은 나중에 고른 것만 남긴다"""
        c = self.controls()
        return {**c, SLOTS[self.later == SLOTS[0]]: 100} if same_start(c) else c

    def reference_controls(self):
        if self.reference_kind == "hands_off":
            return {**self.active, **{name: DEFAULTS[name] for name in HUMAN}}
        return {name: value if name == "seed" or VARIABLES[name]["group"] == "accident" else DEFAULTS[name] for name, value in self.active.items()}

    def restart(self):
        self.active = self.engine_controls()
        self.active_layers = copy.deepcopy(self.layers)
        self.reference_kind = "hands_off" if has_human_act(self.active) else "base"
        self.mine = Plant(self.active, track_monitor=True)
        self.reference = Plant(self.reference_controls())
        self.k, self.running, self.until, self.edited = 0, False, None, False
        self.started, self.changes = self.active, []
        self.forecast, self.judged = Forecast(RECORD), False
        self.outside = self.forecast.outside(self.active)

    def use_controls(self):
        """고른 조건을 다음 스텝부터 쓴다. 도는 운전에 닿지 않으면 False."""
        if self.k == 0:
            running, until = self.running, self.until
            self.restart()
            self.running, self.until = running, until
            self.set_pace()
            return True
        if self.ended or self.mine.stopped:
            return False
        new = {**self.engine_controls(), "unit": self.active["unit"], "seed": self.active["seed"]}
        if new == self.active:
            return False
        self.changes += [(self.k * DT, *change_text(name, new[name]), VARIABLES[name]["group"] in ("environment", "accident"))
                         for name in VARIABLES if new[name] != self.active[name]]
        self.active, self.edited = new, True
        self.active_layers = copy.deepcopy(self.layers)
        self.outside = list(dict.fromkeys(self.outside + self.forecast.outside(new)))
        if self.reference_kind == "base" and has_human_act(new):
            # 여기까지는 사람이 한 일이 없으니, 지금 갈라져도 처음부터 손대지 않은 운전과 같다
            self.reference_kind = "hands_off"
            self.reference = self.mine.fork(self.k, self.reference_controls())
        else:
            self.reference.change(self.k, self.reference_controls())
        self.mine.change(self.k, new)
        return True

    @property
    def ended(self):
        return self.k >= LAST or bool(self.mine.stopped and self.reference.stopped)

    def set_pace(self):
        self.pace_step, self.pace_time = self.k, time.perf_counter()

    def apply(self, name, value):
        """명령을 처리하고, 바꾼 값이 처음 쓰이는 스텝 번호를 돌려준다. 다음 운전부터 쓰이면 None. download 는 기록을 돌려준다."""
        if name == "download":
            return self.records()
        if name == "restart":
            self.restart()
        elif name == "speed":
            self.speed = value
            self.set_pace()
        elif name in ("run", "jump"):
            if self.ended and value is not False:
                raise ValueError("끝난 운전입니다. 처음부터 다시 시작하세요.")
            if name == "jump" and round(value / DT) <= self.k:
                raise ValueError("이미 지난 시각입니다.")
            self.until = round(value / DT) if name == "jump" else None
            self.running = bool(value)
            self.set_pace()
        else:
            if name == "card":
                self.set_card(value["card"], value["on"], value["options"])
            elif name == "load":
                self.load(value)
            elif name == "reset_all":
                self.load({"values": {}, "cards": [], "later": "production2"})
            else:
                self.set_variable(name, value)
            if not self.use_controls():
                return None
        return self.k

    def step(self):
        self.mine.step(self.k)
        self.reference.step(self.k)
        self.k += 1
        if not self.mine.stopped:
            self.forecast.update(self.k * DT, self.mine.rows, self.active["unit"])
        if not self.judged and (self.mine.stopped or self.k >= LAST):
            self.judged = True
            self.trials.append(self.trial())
        if self.ended or self.k == self.until:
            self.running, self.until = False, None
            self.publish()

    @property
    def reference_label(self):
        return "손대지 않았다면" if self.reference_kind == "hands_off" else "1호기·기준 환경이라면"

    def trial(self):
        stopped = self.mine.stopped
        return {"number": len(self.trials) + 1, "conditions": describe(self.started), "changes": len(self.changes), "outside": self.outside,
                "pressure_alarm_at": self.mine.alarm_at and round(self.mine.alarm_at, 4), "alarm_at": self.forecast.alarm_at, "stopped": stopped,
                "verdict": self.forecast.verdict(stopped, self.k * DT, self.mine.cut_at)}

    def records(self):
        """지금까지의 기록. 목록만 복사하고 파일은 다른 프로세스에서 만들어 계산을 붙잡지 않는다."""
        if not self.mine.rows:
            raise ValueError("아직 받을 기록이 없습니다.")
        so_far = f"{self.k * DT:.2f}시간까지 정지 없음 (끝나기 전에 받음)"
        return {"columns": COLUMNS, "conditions": describe(self.started), "changes": list(self.changes), "runs": [
            {"name": name, "rows": list(plant.rows), "stopped": bool(plant.stopped), "result": (self.result(plant) or {"text": so_far})["text"]}
            for name, plant in (("내 운전", self.mine), (self.reference_label, self.reference))]}

    def result(self, plant):
        stopped = plant.stopped
        if stopped:
            text = f"{stopped['hours']:.2f}시간에 " + (f"정지: {stopped['message']}" if stopped["kind"] == "shutdown" else "계산이 발산해 끝남 (공장 정지가 아님)")
            return {"kind": stopped["kind"], "text": text}
        return {"kind": "ok", "text": "48시간까지 정지 없음"} if self.k >= LAST else None

    def table(self):
        """30분마다 한 줄씩 고른 기록. 멈춘 운전은 멈춘 순간의 줄까지"""
        rows = self.mine.rows
        return [[float(f"{row[i]:.6g}") for i in TABLE] for n, row in enumerate(rows, 1) if n % TABLE_EVERY == 0 or self.mine.stopped and n == len(rows)]

    def publish(self):
        self.published = time.perf_counter()
        c = self.controls()
        pending = self.engine_controls() != self.active
        cards = [CARDS[x["card"]]["label"] for x in self.layers]
        hours = round(self.k * DT, 4)
        self.state = {
            "step": self.k,
            "hours": hours,
            "status": "ended" if self.ended else "running" if self.running else "paused",
            "speed": self.speed,
            "jump_to": self.until and round(self.until * DT, 4),
            "controls": c,
            "pending": pending,
            "unit": self.active["unit"],
            "seed": self.active["seed"],
            "combination": copy.deepcopy(self.combination()),
            "conditions": ([" + ".join(cards)] if cards else []) + describe(self.engine_controls()),
            "notes": self.notes(c),
            "tried": (pending or not self.edited) and tried(self.engine_controls()),
            "result": self.result(self.mine),
            "recorded": len(self.mine.rows),
            "production": self.mine.production,
            "rows": self.table(),
            "forecast": {**self.forecast.view(), "outside": self.outside},
            "trials": self.trials[-50:],
            "mine": self.mine.view(),
            "reference": {**self.reference.view(), "kind": self.reference_kind, "label": self.reference_label},
            "monitor": self.mine.monitor_view(self.active_layers, self.k * DT),
        }

    def loop(self):
        while True:
            while self.running and self.commands.empty():
                now = time.perf_counter()
                steps_per_sec = self.speed / 3600 / DT
                due = self.pace_step + (now - self.pace_time) * steps_per_sec
                if self.until is not None or self.k < due:
                    self.step()
                    if due - self.k > 0.5 * steps_per_sec:  # 많이 밀리면 따라잡느라 화면이 튀지 않게 기준을 옮긴다
                        self.set_pace()
                else:
                    time.sleep(0.001)
                if now - self.published > PUBLISH_SEC:
                    self.publish()
            name, value, reply = self.commands.get()
            try:
                step = self.apply(name, value)
            except ValueError as error:
                reply.set_exception(error)
            else:
                self.publish()
                reply.set_result(step)

    def send(self, name, value):
        reply = Future()
        self.commands.put((name, value, reply))
        return reply.result(timeout=10)


def check_command(name, value):
    """형식과 범위가 맞지 않으면 ValueError"""
    def number(low, high):
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{name} 은 {low:g}~{high:g} 만 됩니다.")

    if name in VARIABLES:
        check_value(VARIABLES[name], value)
    elif name == "speed":
        number(1, 36000)
    elif name == "jump":
        number(DT, 48)
    elif name == "run":
        if type(value) is not bool:
            raise ValueError("run 은 true 또는 false 만 됩니다.")
    elif name in ("restart", "reset_all"):
        if value is not True:
            raise ValueError(f"{name} 은 true 만 됩니다.")
    elif name == "card":
        check_keys(value, ["card", "on", "options"])
        check_options(value["card"], value["options"])
        if type(value["on"]) is not bool:
            raise ValueError("on 은 true 또는 false 만 됩니다.")
        if value["card"] == "representative" and value["on"]:
            raise ValueError("대표 사고는 작업자 카드를 켤 때 함께 켜집니다. 따로 켜려면 조합을 불러오세요.")
    elif name == "load":
        check_combination(value)
    else:
        raise ValueError("모르는 이름입니다.")


def make_workbook(records):
    """엑셀 파일의 바이트. 몇 초 걸리는 일이라 이 프로세스에서 하면 계산이 그만큼 느려진다."""
    for run in records["runs"]:
        run["rows"] = np.array(run["rows"]).reshape(-1, len(records["columns"]))  # 빈 기록도 열 수는 갖는다
    script = Path(__file__).with_name("workbook.py")
    return subprocess.run([sys.executable, script], input=pickle.dumps(records), stdout=subprocess.PIPE, timeout=120, check=True).stdout


class Handler(BaseHTTPRequestHandler):
    session = model = None
    one_file = threading.Lock()  # 단추를 여러 번 눌러도 파일은 하나씩 만든다
    timeout = 10

    def reply(self, code, body, kind="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        # 다른 사이트가 도메인을 이 PC 주소로 돌려 접근하는 것을 막는다
        if self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost"):
            return True
        self.reply(403, {"error": "127.0.0.1 이나 localhost 로 접속하세요."})
        return False

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            self.reply(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/plant3d.js":
            self.reply(200, (Path(__file__).parent / "plant3d.js").read_bytes(), "text/javascript; charset=utf-8")
        elif self.path == "/state":
            self.reply(200, self.session.state)
        elif self.path == "/variables":
            self.reply(200, {**catalog(), "alarm_pressure": ALARM_P, "trip_pressure": TRIP_P,
                             "table": [COLUMNS[i] for i in TABLE], "record_columns": len(COLUMNS)})
        elif self.path == "/model":
            self.reply(200, self.model)
        elif self.path == "/download":
            self.download()
        else:
            self.reply(404, {"error": "없는 주소입니다."})

    def download(self):
        try:
            with self.one_file:
                data = make_workbook(self.session.send("download", None))
        except ValueError as error:
            return self.reply(409, {"error": str(error)})
        except (TimeoutError, subprocess.SubprocessError) as error:
            print(error, flush=True)
            return self.reply(503, {"error": "엑셀 파일을 만들지 못했습니다."})
        self.reply(200, data, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    def do_POST(self):
        if not self.local():
            return
        if self.path != "/control":
            return self.reply(404, {"error": "없는 주소입니다."})
        # JSON 형식만 받으면 다른 사이트의 요청은 브라우저의 사전 확인에서 막힌다
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "application/json 만 받습니다."})
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= 20000:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            name, value = body["name"], body["value"]
            if type(name) is not str or len(body) != 2:
                raise ValueError
        except OSError:  # 본문을 다 보내지 않고 멈추거나 끊었다. 답을 받을 쪽이 없다
            return
        except (ValueError, KeyError, TypeError, RecursionError):
            return self.reply(400, {"error": '{"name": 조작 이름, "value": 값} 형식이 아닙니다.'})
        try:
            check_command(name, value)
        except ValueError as error:
            return self.reply(400, {"error": str(error)})
        try:
            self.reply(200, {"step": self.session.send(name, value)})
        except ValueError as error:
            self.reply(409, {"error": str(error)})
        except TimeoutError:
            self.reply(503, {"error": "계산이 응답하지 않습니다."})

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    args = parser.parse_args()
    Handler.session, Handler.model = Session(), describe_model()
    web = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    Handler.session.loop()  # 계산이 죽으면 서버도 같이 끝나 화면에 연결 끊김으로 드러난다


if __name__ == "__main__":
    main()
