"""운전 기록을 엑셀 파일로 만든다. server.py 가 따로 띄워 기록을 표준 입력으로 주고 파일을 표준 출력으로 받는다."""
import io
import math
import pickle
import sys

import numpy as np
import xlsxwriter

CHARTS = ["반응기 압력 (kPa)", "퍼지 밸브 (%)", "응축기 냉각수 밸브 (%)"]
COLORS = ["#C0392B", "#7F7F7F"]  # 내 운전, 비교 운전


def build(records):
    out = io.BytesIO()
    book = xlsxwriter.Workbook(out, {"nan_inf_to_errors": True})
    bold, title = book.add_format({"bold": True}), book.add_format({"bold": True, "font_size": 14})
    blue, yellow = (book.add_format({"bold": True, "bg_color": color, "text_wrap": True, "align": "center", "valign": "vcenter"}) for color in ("#DCE6F1", "#FFF2CC"))
    wrap, hidden = book.add_format({"text_wrap": True, "valign": "vcenter"}), book.add_format({"bg_color": "#FFF2CC"})
    hour, value = book.add_format({"num_format": "0.00"}), book.add_format({"num_format": "0.000"})
    red_hour, red_value = (book.add_format({"num_format": form, "bg_color": "#F8D7DA"}) for form in ("0.00", "0.000"))
    columns, changes, (mine, other) = records["columns"], records["changes"], records["runs"]

    guide, graph = book.add_worksheet("읽는 법"), book.add_worksheet("그래프")
    guide.set_column(0, 0, 24)
    guide.set_column(1, 1, 110)
    guide.write(0, 0, "테네시 이스트만 공정 운전 기록", title)
    table = [(f"결과: {run['name']}", run["result"], yellow) for run in (mine, other)]
    table += zip(["설비와 환경", "사고", "사람이 한 일"], records["conditions"], [yellow, yellow, blue])
    table.append(("도중에 바꾼 값", f"{len(changes)}개. [바꾼 기록]에 있다. 위의 조건은 처음 시작할 때 것이다." if changes else "없음", blue))
    for r, (name, text, color) in enumerate(table, 2):
        guide.write(r, 0, name, color)
        guide.write(r, 1, text, wrap)
    for r, line in enumerate([
        "[그래프] 내 운전과 비교 운전을 겹쳐 그렸다. 여기부터 보면 된다.",
        f"[내 운전], [{other['name']}] 그 그래프의 숫자다. 36초(0.01시간)마다 한 줄이고 센서 41개, 밸브 12개, 냉각수 입구 온도 2개가 들어 있다.",
        "   정지한 운전은 정지한 순간이 마지막 줄이고 붉은색이다. 36초 간격에 맞지 않을 수 있다.",
        f"   [{other['name']}] 시드와 사고가 같은 비교 운전이다. " + (
            "사람이 한 일만 뺐다." if other["name"] == "손대지 않았다면" else "설비와 환경은 1호기 기준값이다."),
        "[바꾼 기록] 운전 도중에 바꾼 값과 그 시각이다.",
        "",
        "노란 머리글은 시뮬레이터라서 아는 값이거나 운전이 끝나야 아는 값이다. 실제 공장에서는 미리 알 수 없다.",
        "예측 모델의 입력으로 쓰면 안 되고, 맞았는지 채점할 때만 쓴다.",
        "사고 세기 1 이 시뮬레이터의 기본 세기다. kscmh 는 표준 상태로 잰 1,000 m³/h 이다. 값은 소수점 아래 다섯 자리까지 들어 있다.",
    ], len(table) + 3):
        guide.write(r, 0, line)

    for run, color in ((mine, blue), (other, yellow)):
        sheet, rows = book.add_worksheet(run["name"]), np.round(run["rows"], 5).tolist()
        sheet.set_column(0, 0, 13, hour)
        sheet.set_column(1, len(columns) - 1, 13, value)
        sheet.set_row(0, 48)
        sheet.freeze_panes(1, 1)
        sheet.write_row(0, 0, columns, color)
        sheet.write(0, 0, columns[0], blue)
        for r, row in enumerate(rows, 1):
            sheet.write_row(r, 0, row)
        if run["stopped"] and rows:
            sheet.write(len(rows), 0, rows[-1][0], red_hour)
            sheet.write_row(len(rows), 1, rows[-1][1:], red_value)

    graph.write(0, 0, f"내 운전(빨강): {mine['result']}.  {other['name']}(회색): {other['result']}.", bold)
    last = max([4, *(run["rows"][-1, 0] for run in (mine, other) if len(run["rows"]))])
    for name, cell in zip(CHARTS, ("A3", "K3", "A19")):
        c = columns.index(name)
        chart = book.add_chart({"type": "scatter", "subtype": "straight"})
        for run, color in ((other, COLORS[1]), (mine, COLORS[0])):  # 나중에 그린 내 운전이 위에 온다
            end = len(run["rows"])
            if not end:
                continue
            chart.add_series({"name": run["name"], "categories": [run["name"], 1, 0, end, 0], "values": [run["name"], 1, c, end, c], "line": {"color": color, "width": 1.5}})
        low, high = 0, 100
        if name == CHARTS[0]:
            values = np.concatenate([run["rows"][:, c] for run in (mine, other)])
            values = values[np.isfinite(values)]  # 계산이 발산하면 NaN 이나 무한대가 남는다
            low, high = (math.floor(values.min() / 50) * 50, math.floor(values.max() / 50) * 50 + 50) if len(values) else (2500, 3100)
        chart.set_title({"name": name, "name_font": {"size": 12}})
        chart.set_x_axis({"name": columns[0], "min": 0, "max": math.ceil(last / 4) * 4, "major_unit": 4, "num_format": "0", "crossing": "min"})
        chart.set_y_axis({"min": low, "max": high, "num_format": "0", "crossing": "min"})
        chart.set_legend({"position": "top"})
        chart.set_size({"width": 620, "height": 300})
        graph.insert_chart(cell, chart)

    log = book.add_worksheet("바꾼 기록")
    log.set_column(0, 0, 16, hour)
    log.set_column(1, 2, 30)
    log.write_row(0, 0, ["운전 시각 (h)", "무엇을", "무슨 값으로"], blue)
    for r, (hours, name, text, unseen) in enumerate(changes, 1):
        log.write(r, 0, round(hours, 4))
        log.write_row(r, 1, [name, text], hidden if unseen else None)
    notes = [] if changes else ["도중에 바꾼 값이 없다. 처음에 건 조건은 [읽는 법]에 있다."]
    if any(unseen for *_, unseen in changes):
        notes = ["노란 줄은 설비, 환경, 사고를 바꾼 것이다. 실제 공장에서는 미리 알 수 없다."]
    for text in notes:
        log.write(len(changes) + 2, 0, text)
    graph.activate()
    book.close()
    return out.getvalue()


if __name__ == "__main__":
    sys.stdout.buffer.write(build(pickle.load(sys.stdin.buffer)))
