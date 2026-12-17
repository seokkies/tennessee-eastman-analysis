# 1단계: 설비 4대의 특성 확인

테네시 이스트만 공정 시뮬레이터([tep-studio](https://github.com/khalidlabs/tep-studio), 커밋 852f0c6)로 조건이 조금씩 다른 설비 4대를 돌려, 호기마다 무엇이 정상이고 같은 사고에서 누가 먼저 멈추는지 본다. 여기 나온 수치는 시뮬레이션 안에서만 확인한 것이다.

| 호기 | 1호기와 다른 점 |
|---|---|
| 1 | 기준. 냉각수 입구 온도는 반응기 35℃, 응축기 40℃ |
| 2 | 반응기 열전달 17.5% 저하 |
| 3 | 두 냉각수 입구 온도 +3℃ |
| 4 | 응축기 열전달 12.5% 저하 |

## 실행

Docker 만 있으면 된다. 명령은 이 `stage1` 폴더에서 돌리고, Git Bash 에서는 `docker` 앞에 `MSYS_NO_PATHCONV=1` 을 붙인다. 결과는 이름 붙은 볼륨에 쌓이고, 중간에 끊기면 같은 명령으로 남은 것만 이어서 돈다.

```
docker build -t process-data-trust:stage1 .
docker run --rm process-data-trust:stage1 python check.py
docker run --rm --cpus=3 -v stage1-out:/data process-data-trust:stage1 python run.py /data
docker run --rm -v stage1-out:/data process-data-trust:stage1 sh -c "mkdir -p /data/tables && python control_map.py /data/tables/control_map.csv && python tables.py /data /data/tables"
```

표를 꺼내려면 볼륨을 붙인 컨테이너에서 복사한다.

```
docker create --name stage1-copy -v stage1-out:/data process-data-trust:stage1
docker cp stage1-copy:/data/tables/. ./tables
docker rm stage1-copy
```

3코어에서 전체 실행에 약 22분 걸린다. `run.py` 의 `WORKERS` 가 동시에 도는 수다. 같은 시드로 다시 돌리면 값이 같다.

## 실행 수

- 본 목록(`runs.csv`)은 158회다. 그중 8회가 96시간짜리라 48시간으로 환산하면 166회분이다.
- 보충(`runs_extra.csv`)은 124회다. 조작 직후의 튐, 흔들리는 냉각에서의 사고와 원인, 더 약한 겹친 외란을 채우려고 더했다.

외란은 8시간에 시작한다. 원인은 본 목록과 보충(X, S 블록) 모두 처음부터 걸려 있다.

호기 4대가 같은 시드를 쓰므로 호기끼리 잡음이 같다. 흔들리는 냉각도 시드마다 파형이 하나뿐이다. 그래서 호기가 4대라고 표본이 4배로 늘지는 않는다.

호기 조건으로 고정한 값(냉각수 온도 둘, 열전달 둘)을 흔드는 외란 IDV 4, 5, 11, 12, 17, 18 은 함께 쓸 수 없다. 목록에 섞여 있으면 하나도 돌리기 전에 오류로 멈춘다.

## 표

| 파일 | 내용 |
|---|---|
| `unit1.csv` ~ `unit4.csv` | 설비 특성표. 조건, 정상 한계, 밸브를 움직이는 측정값, 튀는 이유, A 원료 상실 때의 반응. "관측 끝까지"는 실행이 거기서 끝나 더 보지 못했다는 뜻 |
| `runs.csv`, `runs_extra.csv` | 실행 한 건이 한 줄인 기록표 |
| `limit_check.csv` | 1호기 한계와 자기 한계를 정상 운전에 댔을 때 벗어난 시점 비율(%) |
| `control_map.csv` | 측정값 하나를 0.1% 바꿔 1시간 유지했을 때 밸브 12개가 움직인 양(%p) |
| `operator_moves.csv` | 조작 직후 값이 얼마나, 얼마 동안 움직였는지 |
| `purge_holds.csv` | 경보 때 퍼지 밸브를 80%에 묶은 기록. 묶기 직전 값이 80% 이상이면 조이는 조작 |
| `cause_traces.csv` | 원인 6종의 흔적. 냉각이 흔들릴 때 생기는 변동의 몇 배인지로 적었다. 중심과 변동은 그 실행과 시드가 다른 정상 운전에서 잡는다 |
| `cause_match.csv` | 그 흔적으로 원인을 맞힌 결과 |

`runs.csv` 에서 헷갈리기 쉬운 열:

- `a_loss_level`, `other_idv_level`: 외란 세기. 1.0 이 엔진 기본 세기다.
- `pressure_max`, `alarms`, `alarm_min`: 처음 2시간은 빼고 센다. 경보는 반응기 압력이 2,708 kPa 를 3분 잇달아 넘을 때다. 이 문턱은 정상 운전 20회의 최대(2,707.8)에서 잡은 값이라 실제 공장의 경보 기준이 아니다. `alarm_min` 은 경보마다 문턱을 넘은 첫 표본부터 센 시간(분)의 합이다.
- `tripped`: 엔진이 낸 정지 판정 그대로다. B26, wx15, wx18 은 `pressure_max` 가 3,000 을 조금 넘지만 정지가 아니다. 엔진은 측정 잡음을 더하기 전 압력으로 정지를 판정하고, 표의 압력은 잡음이 더해진 측정값이다.
- `condenser_valve_full_h`, `purge_valve_full_h`: 밸브가 95% 에 처음 닿은 시각.
- `*_mean_2_8h`: 2~8시간 평균. 아직 자리잡기 전이라 정상 한계에는 쓰지 않고, 특성표의 한계는 24시간 뒤로 계산했다.

정상 한계의 구간은 냉각 고정이 24~96시간에 시드 2개, 냉각 흔들림이 24~48시간에 시드 3개다. 길이와 시드 수가 달라 두 폭을 바로 견주지 않는다.

`runs.csv` 의 B21 은 [live](../live/README.md) 화면과 같은 사고(1호기, 시드 1)인데 19.871시간에 정지해 live 의 19.86시간과 조금 다르다. 여기서는 냉각수 온도와 열전달을 상수로 고정하고 live 는 고정하지 않는다는 차이가 있지만, 그것이 까닭인지는 확인하지 않았다.

`cause_match.csv` 의 `same_level` 은 그 원인의 같은 세기를 다른 시드로 본 적이 있을 때, `other_level` 은 다른 세기만 본 적이 있을 때다. `distance` 는 흔적의 크기까지, `direction` 은 움직인 방향만 견준다. `direction` 은 `distance` 의 결과를 본 뒤에 더한 방법이라 독립된 근거가 아니다. 가장 가까운 원인이 둘 이상이면 "구별 불가"로 적고 틀린 것으로 센다.

냉각 흔들림은 하루 주기 진폭 1.5℃ 에 불규칙 변동(표준편차 0.5℃, 시정수 3시간)을 더한 가정이다.
