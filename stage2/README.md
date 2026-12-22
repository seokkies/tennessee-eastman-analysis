# 2단계 본 데이터

설비 4대에서 72시간 운전 1,820회를 만든다. 기본 묶음 1,580회(정상 160, 멀쩡한 흔들림 240, A 원료 상실 400, 겹친 사고 780)와 D·E 원료 사고 240회다.

- `run.py` 실행 목록과 병렬 실행
- `check.py` 본 실행 전 확인. 열을 더하기 전 `sim.py`(저장소에는 없다)와 값이 같은지, 원료 사고가 4대에서 나는지, 새 온도 계기가 흔들림을 따라가는지
- `summary.py` 빠지거나 깨진 파일 점검과 운전별 요약 CSV
- `more.py` 기본 실행 뒤에 돌리는 추가 묶음 3,003회(개입 915, 원인 찾기 1,728, 튄 값 360)
- `more_summary.py` 추가 묶음 점검과 요약. 개입은 손대기 전까지 기본 실행과 값이 같은지도 본다
- `deadline.py` 손대지 않은 같은 시드의 정지 시각과 견줘 감산 시한과 오조작의 결과를 계산한다
- [테네시-카드실험/](테네시-카드실험/README.md) 더 센 사고(A 원료 상실 1 + B 조성 1)에서 감산 시한을 따로 잰 실험. 이 사고에서는 정지까지 4시간 남짓 남았을 때 감산해도 멈췄다

## 돌리기

저장소 맨 위 폴더에서 돌린다. 이미지는 stage1 의 것을 그대로 쓰고 `stage1/sim.py` 와 이 폴더의 파일을 컨테이너 `/work` 에 복사한다.

```
docker build -t process-data-trust:stage1 stage1
docker create --name tep-main --cpus 4 -v tep-main:/data process-data-trust:stage1 python -u run.py /data/main/runs
docker cp stage1/sim.py tep-main:/work/
docker cp stage2/run.py tep-main:/work/
docker start -a tep-main
```

중간에 끊기면 `docker start -a tep-main` 으로 남은 것만 이어 돈다. 윈도 폴더를 `-v` 로 연결하면 시작 전에 멈춰서 볼륨을 쓴다.

추가 묶음은 기본 실행이 끝난 뒤 같은 볼륨에서 돌린다.

```
docker create --name tep-more --cpus 8 -v tep-main:/data process-data-trust:stage1 python -u more.py /data/main/runs /data/more/runs 8
docker cp stage1/sim.py tep-more:/work/
docker cp stage2/run.py tep-more:/work/
docker cp stage2/more.py tep-more:/work/
docker start -a tep-more
```

뒤 단계는 폴더마다 `runs/` 와 `summary.csv` 가 있어야 한다. 요약을 그 이름으로 만든 뒤 폴더째 꺼낸다. 기본 실행만 했으면 `&&` 뒤와 `more` 가 들어간 줄을 뺀다.

```
docker create --name tep-summary --cpus 4 -v tep-main:/data process-data-trust:stage1 sh -c "python summary.py /data/main/runs /data/main/summary.csv && python more_summary.py /data/more/runs /data/more/summary.csv /data/main/runs"
docker cp stage1/sim.py tep-summary:/work/
docker cp stage2/run.py tep-summary:/work/
docker cp stage2/summary.py tep-summary:/work/
docker cp stage2/more.py tep-summary:/work/
docker cp stage2/more_summary.py tep-summary:/work/
docker start -a tep-summary
docker cp tep-summary:/data/main <본 데이터 폴더>
docker cp tep-summary:/data/more <추가 데이터 폴더>
```

## 추가 묶음에서 정해 넣은 것

- 개입은 기본 실행과 시드·사고 시각이 같다. 칸마다 기본 실행 앞에서 10개를 정지 여부를 보지 않고 골랐다. 경보는 압력이 2,708 kPa 를 5표본(3분) 연속 넘은 때다.
- 감산과 오조작은 운전이 끝날 때까지 유지한다. 오조작(증산 10%, 퍼지 80%·20%)은 경보 1시간 뒤에 시작한다.
- 감산 30% 는 생산 목표를 바로 70% 로 내리는 것이다. 실제 생산량은 천천히 따라가서, 감산하고 5시간 뒤에는 사고 전의 95~97%, 30시간 뒤에는 71~72% 였다. 튄 값 묶음의 6시간짜리 생산 목표 조작도 그래서 생산량에는 작게 나타난다.
- 튄 값의 크기 두 단계와 길이(생산 목표 6시간, 퍼지 1시간, 냉각수 6분), 겹친 사고의 종류(A 상실 1.0 + B 조성 0.25)와 조작 시각(사고 1~8시간 뒤)도 정해 넣은 값이다.
- 사고와 겹친 퍼지 조작은 밸브가 이미 80% 보다 열려 있으면 오히려 닫는 조작이 된다. 요약의 `purge_before` 로 가려낸다.

## 개입 결과

감산 30% 525회와 오조작 390회를 손대지 않은 같은 시드의 운전과 견줬다. 정지는 사고 뒤 40시간까지 센 것이다. 그대로 두었을 때 3·4호기는 모두 멈추고, 1호기는 10분 안 칸의 45회 중 30회, 나머지 칸의 30회 중 22회가 멈춘다.

| 감산을 시작한 때(경보 뒤) | 1호기 | 3호기 | 4호기 |
|---|---|---|---|
| 10분 안 | 0/45 | - | - |
| 1시간 | 0/30 | 0/40 | 0/50 |
| 4시간 | 0/30 | 0/40 | 0/50 |
| 8시간 | 0/30 | 0/40 | 2/50 |
| 12시간 | 0/30 | 0/40 | 24/50 |

- 4호기의 12시간 칸 24회 가운데 7회는 감산하기 전에 이미 멈췄다.
- 시한은 경보 뒤 몇 시간보다 그대로 두었을 때 정지까지 몇 시간 남았는지로 더 잘 갈린다. 남은 시간이 2시간 이하면 18회 중 17회가 멈췄고, 2~4시간이면 20회 중 2회, 4시간을 넘으면 458회 중 하나도 멈추지 않았다. 525회에서 감산 전에 멈춘 7회와 그대로 두어도 72시간 안에 멈추지 않는 22회를 뺀 496회로 셌다. 4시간 아래 38회는 한 번만 빼고 모두 4호기다.
- 증산 10%, 퍼지 80%, 퍼지 20% 는 390회 모두 멈췄다. 손대지 않았으면 40시간 안에 멈추는 운전은 그중 348회다. 그대로 두어도 72시간 안에 멈추던 369회는 멈추는 시각이 예외 없이 당겨졌다. 퍼지 20% 가 가장 빨라 조작 뒤 3.2~5.2시간이다.
- 퍼지 80% 는 조작 직전 밸브가 40~57% 라 130회 모두 더 여는 조작이었다. 그런데도 정지가 당겨진 까닭은 확인하지 않았다.
- 남은 시간은 같은 시드를 다시 돌려 안 값이라 실제 운전 중에는 알 수 없다. 사고는 A 원료 상실이 들어간 것뿐이고 칸마다 10회(10분 안은 5회씩)다.

## 데이터를 쓸 때

- 실행마다 시드가 다르고 사고 시각은 24~32시간 사이에서 뽑는다. 정지와 불량은 사고 뒤 40시간까지만 센다. 사고 시각은 정상 운전에도 적혀 있지만 아무 일도 일어나지 않는다.
- 유량계 오차 운전의 `feed_D_flow`, `feed_E_flow` 는 사고 뒤 틀린 계기값이다. 참값은 json 의 `meter` 배율로 나누면 나온다.
- 밸브 열은 제어기가 보낸 지령이다. `_actual` 이 붙은 세 열만 실제 위치다. D·E 밸브가 굳어도 지령 열은 계속 움직인다.
- `cw_in_*_set`, `*_actual`, 운전비 두 열과 json 의 `side`(설비/사람)는 정답이나 검산용이라 예측 입력에 넣지 않는다.
- 원료 사고의 배율(0.95, 0.9, 0.8)과 5 mol% 불량 기준은 정해 넣은 값이다.
