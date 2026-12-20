"""테네시 이스트만 공정을 돌리면서 화면의 조작을 받는 서버. 내 운전과 견줄 운전을 같은 시드로 함께 계산한다."""
import argparse
import copy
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

from conditions import (ACCIDENTS, CARDS, COLUMNS, COOLING, DEFAULTS, HUMAN, TARGETS, VALVES, VARIABLES, WORKER_CARDS, card_values, catalog,
                        change_text, check_combination, check_keys, check_options, check_value, describe, has_human_act, phrase, same_start, shift_of, tried)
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


class Plant:
    """공장 한 대와 제어기. 한 스텝 안의 순서는 stage1/sim.py 의 simulate 와 같다."""

    def __init__(self, controls):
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
        self.controls, self.since = {}, {}
        self.change(0, controls)
        self.cooling = [self.channels[ch] for ch in (4, 5)]

    def fork(self, k, controls):
        """지금 상태에서 갈라져 다른 조건으로 이어 가는 사본"""
        twin = copy.copy(self)
        twin.sim = TennesseeEastmanProcess(ms_flag=LEVELS_ON)
        twin.sim.reset(mode="mode1", seed=controls["seed"])
        twin.sim.restore(self.sim.snapshot())
        twin.controller = copy.copy(self.controller)
        twin.controller._state = dict(self.controller._state)
        twin.history, twin.rows, twin.since = list(self.history), list(self.rows), dict(self.since)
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
        for i, value in self.held:
            action[i] = value
        if c["purge_valve"] is not None and t >= self.begins("purge"):
            action[PURGE] = c["purge_valve"]
        if c["purge_habit"]:
            if t >= self.hold_until and self.over >= ALARM_N:
                self.hold_until, self.over = t + c["purge_habit"], 0
            if t < self.hold_until:
                action[PURGE] = PURGE_HOLD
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
            if k % EVERY or k == 0:  # 나누어떨어지면 이 시각의 줄이 이미 있다
                self.record(t)
            return
        self.measured, self.valves = result.measurements, result.implemented_action
        self.cooling = [result.additional_measurements[i] for i in COOLING_AT]
        pressure = float(self.measured[PRESSURE])
        if result.shutdown_status["terminated"]:
            message = str(result.shutdown_status["message"])
            self.stopped = {"kind": "shutdown", "hours": round(result.time, 4), "message": STOPS.get(message.split("!!")[0], message), "pressure": round(pressure, 1)}
            self.record(result.time)
            return
        if k % EVERY == EVERY - 1:
            self.record((k + 1) * DT)
            # 2시간까지는 자리잡는 구간이라 경보로 세지 않는다
            self.over = self.over + 1 if t >= 2 and t >= self.hold_until and pressure > ALARM_P else 0
            if self.over >= ALARM_N and self.alarm_at is None:
                self.alarm_at = (k + 1) * DT
        if (k + 1) % HISTORY == 0:
            self.history.append(round(pressure, 1))

    def view(self):
        values = dict(zip(MEASUREMENTS + VALVES, [*self.measured.tolist(), *self.valves.tolist()]))
        return {"stopped": self.stopped, "values": values, "history": list(self.history), "alarm_at": self.alarm_at and round(self.alarm_at, 4)}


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
        self.reference_kind = "hands_off" if has_human_act(self.active) else "base"
        self.mine, self.reference = Plant(self.active), Plant(self.reference_controls())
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
        self.state = {
            "step": self.k,
            "hours": round(self.k * DT, 4),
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
