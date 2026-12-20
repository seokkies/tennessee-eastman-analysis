# 테네시 이스트만 공정 데이터 분석

화학 공정 시뮬레이터로 설비 4대의 운전 기록을 만들고, 설비가 멈추는 것을 미리 알 수 있는지, 사람이 손댄 기록을 어디까지 믿을 수 있는지 본다. 실제 공장 기록으로는 조작이 없었다면 어떻게 됐을지 알 수 없지만, 시뮬레이터는 같은 조건을 두 번 돌려 견줄 수 있다.

공정은 테네시 이스트만, 엔진은 [tep-studio](https://github.com/khalidlabs/tep-studio)(BSD 3-Clause)의 커밋 852f0c6이다. 엔진 코드는 이 저장소에 넣지 않았고 Docker 이미지를 만들 때 내려받는다. 데이터는 모두 모의 운전이고 실제 공장 기록은 없다.

## 폴더

맡은 부분의 줄만 보고 그 폴더의 README로 가면 된다.

| 폴더 | 하는 일 | 이런 걸 바꾸려면 여기 | 고친 뒤 확인 |
|---|---|---|---|
| [stage1](stage1/README.md) | 설비 4대의 정상 범위와 사고 반응을 표로 정리 | 설비 조건, 시뮬레이션 방식(`sim.py`), 엔진 수정(`patch_kernel.py`) | 이미지를 다시 빌드하고 `docker run --rm process-data-trust:stage1 python check.py` |
| [stage2](stage2/README.md) | 학습과 실험에 쓸 운전 4,823회 생성 | 사고 종류·세기·운전 수(`run.py`), 감산·오조작·원인별 운전(`more.py`), 불량 기준(`summary.py`) | 다시 돌린 뒤 `summary.py`, `more_summary.py`. 파일이 빠졌거나 조건이 다르면 멈춘다 |
| [stage3](stage3/README.md) | 8시간 안에 멈출지 예측 | 입력 열과 정답(`table.py`), 모델과 문턱(`train.py`), 화면용 모델 파일(`export_model.py`) | `python check.py <본 데이터 폴더> <학습표 폴더>` |
| [stage4](stage4/README.md) | 튄 값, 훼손된 기록, 막아 낸 사고가 예측에 주는 영향 | 튄 값 분류(`spikes.py`), 훼손 방식(`damage.py`, `traces.py`), 감산한 운전의 학습(`averted.py`) | 고친 실험의 `check_spikes.py`, `check_damage.py`, `check_averted.py` |
| [stage5](stage5/README.md) | 되풀이되는 이상의 원인 순위 | 원인을 맞히는 방법과 문턱(`causes.py`) | `python check_causes.py <추가 데이터 폴더> <본 데이터 폴더> <결과 폴더>` |
| [live](live/README.md) | 조건 고르기부터 예측까지 보여 주는 화면 | 화면(`index.html`), 변수와 상황 카드(`conditions.py`), 예측 결과 판정(`forecast.py`), 모델(`model/`) | 이미지를 다시 빌드하고 `live/README.md`의 시험 세 개 |

폴더끼리 물려 있는 곳이 있다.

- `stage1/sim.py`는 stage2와 live도 쓴다. 고치면 이미지 두 개를 모두 다시 빌드한다. 계산이 달라졌으면 데이터도 다시 만들어야 한다.
- `stage3/table.py`와 `train.py`는 stage4가 불러 쓴다. 고치면 stage4의 확인도 돌린다.
- live에 새 파일을 더하면 `live/Dockerfile`의 `COPY` 줄에도 넣는다.
- `live/plant3d.js`는 빌드된 파일이다. 3D 모형의 원본은 이 저장소에 없다.

stage1, stage2, live는 Docker만 있으면 된다. stage3부터 stage5까지는 파이썬 3.13, scikit-learn 1.10.0, LightGBM 4.7.0, pandas 3.1.2에서 돌렸고 numpy, scipy, joblib, pyarrow도 있어야 한다.

## 화면 띄우기

원본 데이터가 없어도 된다. 저장소 맨 위 폴더에서 실행한다.

```
docker build -t tep-live -f live/Dockerfile .
docker run --rm --cpus=1 -p 127.0.0.1:8030:8030 tep-live
```

브라우저에서 http://127.0.0.1:8030 을 연다. 화면은 네 단계다.

1. 조건 고르기: 설비, 환경, 사고, 조작을 정한다
2. 공장과 데이터: 3D 공장이 돌고 센서 기록이 30분마다 한 줄씩 쌓인다
3. 모델과 이유: 무엇을 어떻게 맞히는 모델인지 본다
4. 다음 운전 예측: 도는 운전의 정지 확률을 30분마다 내고, 끝나면 실제 결과와 견준다

쓰는 법과 시험은 [live/README.md](live/README.md)에 있다.

## 원본 데이터 다시 만들기

운전 기록과 학습표는 용량 때문에 저장소에 없다. 만들어 둔 것은 [Release data-v1](https://github.com/seokkies/tennessee-eastman-analysis/releases/tag/data-v1)에서 받는다. `bondata.zip`은 본 데이터, `chuga_1.zip`과 `chuga_2.zip`은 추가 데이터, `hakseup.zip`은 학습표다. 추가 데이터는 두 파일을 같은 곳에 풀면 한 폴더로 합쳐진다. 시드가 정해져 있어 다시 돌려도 같은 조건의 기록이 나온다.

| 데이터 | 크기 | 만드는 곳 |
|---|---|---|
| 본 데이터, 운전 1,820회 | 약 1.9GB | `stage2/run.py` |
| 추가 데이터, 운전 3,003회 | 약 2.9GB | `stage2/more.py` |
| 학습표 | 약 0.3GB | `stage3/table.py` |

아래 명령은 저장소 맨 위 폴더에서 차례로 돌린다. 윈도 폴더를 `-v`로 연결하면 멈추므로 도커 볼륨에 쌓고 `docker cp`로 꺼낸다. Git Bash에서는 `docker` 앞에 `MSYS_NO_PATHCONV=1`을 붙인다.

본 데이터를 만든다. 4코어에서 3시간 가까이 걸린다.

```
docker build -t process-data-trust:stage1 stage1
docker create --name tep-main --cpus 4 -v tep-main:/data process-data-trust:stage1 python -u run.py /data/main/runs
docker cp stage1/sim.py tep-main:/work/
docker cp stage2/run.py tep-main:/work/
docker start -a tep-main
```

끝나면 추가 데이터를 만든다. 8코어에서 3시간 가까이 걸린다. stage4의 막아 낸 사고와 튄 값, stage5에만 쓰므로 정지 예측만 볼 때는 건너뛴다.

```
docker create --name tep-more --cpus 8 -v tep-main:/data process-data-trust:stage1 python -u more.py /data/main/runs /data/more/runs 8
docker cp stage1/sim.py tep-more:/work/
docker cp stage2/run.py tep-more:/work/
docker cp stage2/more.py tep-more:/work/
docker start -a tep-more
```

둘 다 중간에 끊기면 마지막 `docker start`만 다시 하면 남은 것부터 돈다. 다 돌면 점검하고 요약을 만들어 꺼낸다. 본 데이터만 만들었으면 `&&` 뒤와 `more`가 들어간 줄을 뺀다.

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

꺼낸 폴더마다 `runs/`와 `summary.csv`가 들어 있고, 뒤 단계는 이 모양을 읽는다. 폴더는 저장소 밖으로 정한다. `.gitignore`가 데이터를 막아 주지 않아 안에 두면 커밋에 섞일 수 있다.

학습표와 모델은 `stage3` 폴더에서 만든다. 학습은 4코어에서 8분 걸렸다.

```
python table.py <본 데이터 폴더> <학습표 폴더>
python check.py <본 데이터 폴더> <학습표 폴더>
python train.py select <학습표 폴더> <결과 폴더>
python train.py test <학습표 폴더> <결과 폴더>
```

## 예측 대상이나 데이터를 바꿀 때

화면은 모델을 `live/model`의 파일 두 개에서 읽는다. 파일만 바꿔도 되는 것은 같은 정지를 맞히는 로지스틱 모델에서 앞을 보는 시간, 입력, 문턱을 바꿀 때다. 다른 것을 맞히려면 실제 결과와 견주는 판정(`live/forecast.py`의 `judge()`)과 "정지"라고 적힌 화면 문구(`live/index.html`)도 고쳐야 한다. 순서는 아래와 같다.

1. 학습표(`stage3/table.py`): 정답은 `LABELS`와 `labels()`, 입력은 `SENSORS`, `CONC`와 그 아래 입력 목록에서 고친다. 조건마다의 운전 수가 바뀌면 `SPLIT`도 맞춘다. `check.py`에는 지금 정답과 운전 수가 적혀 있으니 같이 고친다.
2. 학습(`stage3/train.py`): 정답 열 `Y`와 경보를 채점하는 구간 `EARLY`, `LATE`를 맞춘다. 화면은 예측 시간과 그 절반 사이를 채점 구간으로 쓴다. `test`는 결과가 이미 있으면 멈추므로 새 결과 폴더를 쓴다. 운전 길이나 예측 시간이 바뀌어 운전 하나의 줄 수가 달라지면 `train.py`와 `check.py`에 적힌 136도 고친다.
3. 내보내기(`stage3/export_model.py`): 머리의 `TARGET`, `HORIZON`, `HISTORY`, `DATA`, `VARIED`를 고친다. `TARGET`의 `key`가 `Y`와 다르면 멈춘다. 새 열은 `LABELS`에 이름을 넣는다. 새 계산 방법은 `PARTS`와 `live/predict.py`에 함께 넣는다.
4. 모델 폴더(`live/model`): 3번이 `model.json`을 덮어쓴다. `about.json`은 화면에 나오는 설명, 성적, 한계, 시작 단추의 조건이라 손으로 고친다.
5. 시험(`live/test_forecast.py`): 저장해 둔 확률과 경보 시각(`SAVED`), 기대하는 판정을 새 모델의 값으로 바꾼다. 이미지를 다시 빌드해 시험을 돌린다. `stage3/check_predict.py`의 399, 400은 앞 4시간 기록이 차기 직전과 직후의 줄 수라 `HISTORY`를 바꾸면 함께 고친다.

코드에 고정된 값도 있다. 화면의 운전 길이 48시간과 정지 압력 3,000 kPa(`live/server.py`), 성적을 읽는 이름 `alarm_on_8_to_4h_before_stop`(`live/index.html`, `stage3/export_model.py`, `about.json`)이다. 채점 구간을 바꿔도 이 이름은 그대로 써야 화면에 성적이 나온다.

내보내고 확인하는 명령은 `stage3` 폴더에서 돌린다.

```
python export_model.py <결과 폴더> <학습표 폴더> ../live/model
python check_predict.py <결과 폴더> <학습표 폴더> <본 데이터 폴더>
```

입력은 화면이 기록하는 센서 41개, 밸브 12개, 냉각수 입구 온도 2개 안에서 골라야 한다. 없는 열을 쓰면 4단계에 이유가 나오고 예측은 하지 않는다. 로지스틱이 아닌 모델은 `live/predict.py`에 계산을 새로 넣어야 한다.

## 성적과 한계

학습에 쓰지 않은 시험 운전 514회 가운데 177회가 멈췄다. 정지 8~4시간 전에 경보가 켜져 있던 것이 94.9%, 헛경보는 주당 0.81회다. 압력 문턱만 써도 91.5%라 차이는 크지 않다. 자세한 표는 [stage3](stage3/README.md)에 있다.

- 배운 것보다 센 사고에서는 크게 떨어진다. 화면의 대표 사고(A 원료 상실에 세기 1의 B 조성 변화)는 정지 16회 중 3회만 미리 알렸다. 학습 자료에는 이 조합의 B 조성 변화가 세기 0.25로만 있었다.
- 배우지 않은 설비에 그대로 쓸 수 없다. 4호기를 빼고 학습해 4호기를 재면 문턱을 그대로 쓸 때 95.7%가 64.3%로 떨어지고 헛경보가 주당 11.8회로 는다. 문턱을 4호기의 멈추지 않은 운전으로 다시 잡으면 헛경보는 0.6회로 줄지만 44.3%만 알린다.
- 작업자가 손댄 운전은 배우지 않았다.
- 모의 공장 안의 성적이다. 사고 종류와 크기를 정해 놓고 만든 데이터라 실제 공장의 성적으로 읽으면 안 된다.

시험 운전은 이미 한 번 채점했다. 모델을 고칠 때는 검증 운전으로 고르고, 시험 성적을 보며 설정을 바꾸지 않는다.

예측 말고 눈여겨볼 결과도 있다.

- 같은 사고라도 설비마다 다르다. A 원료가 완전히 끊기면 48시간 안에 3호기와 4호기는 멈추고 1·2호기는 멈추지 않는다(설비마다 시드 3개, [stage1](stage1/README.md)).
- 조작이 정지를 앞당기기도 한다. 대표 사고에서 12시간에 퍼지 밸브를 80%로 묶으면 정지가 19.87시간에서 16.36시간으로 당겨진다(시드 1개, [live](live/README.md)).
