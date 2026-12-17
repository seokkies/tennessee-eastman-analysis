"""엔진의 C 연결부에 함수 두 개를 더한다. 공정식(temexd_mod.c)은 건드리지 않는다."""
import sys
from pathlib import Path

C_CODE = """/* 외란 채널 ch(0부터)를 상수 v 로 고정. 이 채널의 자체 랜덤 변동은 멈춘다. */
void tep_set_walk(TEPHandle *handle, int ch, double v) {
  handle->model.wlk_.adist[ch] = v;
  handle->model.wlk_.bdist[ch] = 0.;
  handle->model.wlk_.cdist[ch] = 0.;
  handle->model.wlk_.ddist[ch] = 0.;
  handle->model.wlk_.tnext[ch] = 1e30;
}

/* 밸브 valve(0부터)의 고착 폭(%). 해당 고착 외란(IDV14/15/19)이 켜져 있을 때만 쓰인다. */
void tep_set_stick(TEPHandle *handle, int valve, double band) {
  handle->model.teproc_.vst[valve] = band;
}

"""
CDEF = """void tep_set_walk(TEPHandle *handle, int ch, double v);
void tep_set_stick(TEPHandle *handle, int valve, double band);
"""

path = Path(sys.argv[1])
src = path.read_text(encoding="utf-8")
for anchor, add in (("size_t tep_model_size(void) {", C_CODE), ("size_t tep_model_size(void);", CDEF)):
    assert src.count(anchor) == 1, f"기준 줄을 못 찾음: {anchor}"
    src = src.replace(anchor, add + anchor)
path.write_text(src, encoding="utf-8")
