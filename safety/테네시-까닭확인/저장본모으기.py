"""앞 실험 세 폴더의 저장본(runs/*.json)에서 정지 시각과 까닭만 모아 saved.json 을 만든다. why.py 가 다시 돌린 운전과 견주는 데 쓴다.

py 저장본모으기.py          앞 폴더들은 읽기만 한다. runs/ 가 있는 PC 에서만 돈다(저장소에는 runs/ 가 없다)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARD, ENV, EXT = (HERE.parent / d / "runs" for d in ("테네시-카드실험", "테네시-환경카드실험", "테네시-상황확장실험"))
S4 = (7001, 7002, 7003, 7004)
S20 = (*S4, *range(40001, 40017))
out = {}


def add(name, path):
    r = json.loads(path.read_text(encoding="utf-8"))
    assert not r["error"], path
    out[name] = [r["stopped"]["hours"], r["stopped"]["message"]] if r["stopped"] else None


for s in S20:
    for u in (1, 2, 3, 4):
        add(f"카드 없음_손대지 않음_u{u}_s{s}", CARD / f"대표 사고(손대지 않음)_u{u}_s{s}.json")
        add(f"한여름_손대지 않음_u{u}_s{s}", ENV / f"한여름_대표 사고, 손대지 않음_u{u}_s{s}.json")
        add(f"때_손대지 않음_u{u}_s{s}", ENV / f"때가 낀 설비_대표 사고, 손대지 않음_u{u}_s{s}.json")
        if u != 2:  # 두 장은 2호기를 돌리지 않았다
            add(f"두 장_손대지 않음_u{u}_s{s}", EXT / f"한여름 + 때 12.5%_손대지 않음_u{u}_s{s}.json")
    add(f"원료_손대지 않음_u1_s{s}", ENV / f"원료가 바뀐 공장_대표 사고, 손대지 않음_u1_s{s}.json")
    for h, label in ((1, "1시간 뒤"), (0, "바로")):
        add(f"두 장_경보 {label} 감산_u4_s{s}", EXT / f"한여름 + 때 12.5%_경보 {h}시간 뒤 감산 30%_u4_s{s}.json")
    for r in (6, 1):
        add(f"때_경보 4시간 뒤 감산 {r}시간 만에_u4_s{s}", EXT / f"때 12.5%_경보 4시간 뒤 감산 30% {r}시간 만에_u4_s{s}.json")
for s in S4:
    add(f"때_경보 4시간 뒤 감산_u4_s{s}", EXT / f"때 12.5%_경보 4시간 뒤 감산 30%_u4_s{s}.json")
(HERE / "saved.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
print("저장본", len(out), "개")
