# 화면 작업자 카드의 근거 실험: 몇 시간 안에 감산해야 정지를 막나

모의 공장(테네시 이스트만 시뮬레이션) 결과이고 정비·운전 지침이 아니다.

화면(`live/`)의 상황 카드 가운데 "늦게 움직인 작업자"와 "잘못 만진 작업자"를 화면 서버와 같은 코드로 돌려 정지, 정지 시각, 모델 경보, 판정을 모았다. 실험은 두 가지다.

- **카드 실험**: 카드 선택마다 16회(호기 1~4 x 시드 7001~7004). 먼저 `live/model/about.json` 에 이미 있는 1·4시간 감산 카드를 다시 돌려 같은 값이 나오는지 확인했다.
- **경계 실험**: 대표 사고(A 원료 상실과 B 조성 변화를 8시간에 함께 켠 사고)에 감산 30%(생산 목표를 70%로)를 압력 경보(반응기 압력이 2,708 kPa를 3분 연속 넘은 첫 때) 뒤 4·5·6·7·8시간에 넣은 것과 손대지 않은 것, 조건마다 80회(호기 1~4 x 시드 20개). 6시간 뒤 감산은 안 멈추고 7시간 뒤 감산은 멈췄다는 화면 설명의 근거다. 화면에 넣은 문장 그대로는 결과.md 의 "화면에 넣은 문장과 근거"에 있다.

결론, 표, 확인 못 한 것은 [결과.md](결과.md)에 있다.

## 파일

- `결과.md` 결론 5줄, about.json 과 대조, 카드 선택별 표(16회씩), 경계 실험 표(80회씩), `stage2` 감산 결과와 견주기, 화면에 넣은 문장과 근거, 숫자 확인, 확인 못 한 것
- `cards.py` 도커 안에서 운전을 돌린다. 화면 서버의 `Session` 을 만들어 호기·시드를 넣고 카드를 켠 뒤(`Session.apply`) 48시간 또는 정지까지 `step` 을 부른다. 화면에서 단추를 누른 것과 같은 길을 탄다.
- `요약.py` 운전 결과로 표를 만들고, 회수·판정 합·호기별 합이 맞는지 `assert`(조건이 틀리면 멈춤)로 본다. about.json 값과의 대조도 찍는다. `runs/` 가 없으면 아래 두 CSV를 읽어 같은 표를 만든다.
- `운전별_결과.csv` 운전 1회가 한 줄(640줄: 카드 실험 128 + 시드 1~4 확인 48 + 경계 실험에서 새로 돌린 464. 경계 실험의 손대지 않음 80회 중 16회는 카드 실험의 것을 같이 쓴다)
- `운전별_예측점.csv` 운전마다 30분 간격 모델 확률과 경보(기록 4시간이 쌓인 뒤부터)
- `요약표.csv` 카드 선택마다 한 줄(시드 7001~7004만), `경계_요약표.csv` 감산 시각마다 한 줄(80회씩), `경계_호기별.csv` 감산 시각과 호기마다 한 줄(20회씩)
- `logs/` 실행 기록. `seeds.log`(대표 사고, 시드 두 벌), `repro.log`(1·4시간), `seeds_late_1to4.log`(1·4시간, 시드 1~4), `late.log`(8·12시간), `wrong.log`(퍼지 20%, 둘 다, 10% 증산), `boundary.log`(경계: 손대지 않음, 4~7시간. 8시간은 21회에서 멈췄다), `boundary_8h.log`(경계 8시간, 이어서 끝까지), `longer_72h.log`(72시간 확인 16회), `peak_6h_80.log`(감산 6시간 80회의 최고 압력), `요약_출력.txt`(`요약.py` 출력)
- `runs/`(운전 1회가 JSON 하나, 640개)는 파일이 많고 표에 쓰는 값이 위 두 CSV에 다 있어 저장소에서 뺐다. 아래 "다시 돌리기"를 하면 다시 생긴다.

## 다시 돌리기

표만 다시 만들 때는 pandas 만 있으면 되고 `py stage2/테네시-카드실험/요약.py` 한 줄이다.

운전부터 다시 돌리려면 Docker 가 필요하다. 저장소 맨 위 폴더에서 Git Bash 로 돌린다. 8개 동시에 카드 실험은 약 10분, 경계 실험은 20분 안팎, 72시간 확인은 1분, 6시간 최고 압력은 5분 걸렸다. `tee` 가 `logs/` 의 기록을 같은 이름으로 다시 만든다.

```
O="$(pwd -W)/stage2/테네시-카드실험"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
docker build -t process-data-trust:stage1 stage1
docker run -d --name tep-cards --cpus 8 --memory 2g process-data-trust:stage1 sleep infinity
docker exec tep-cards mkdir -p /work/model /work/tables /work/out
for f in stage1/sim.py stage1/tables/runs.csv live/conditions.py live/forecast.py live/predict.py live/server.py "$O/cards.py"; do docker cp "$f" tep-cards:/work/; done
docker cp live/model/. tep-cards:/work/model/
for n in 1 2 3 4; do docker cp stage1/tables/unit$n.csv tep-cards:/work/tables/; done
docker exec tep-cards python -u cards.py seeds | tee "$O/logs/seeds.log"
docker exec tep-cards python cards.py use 7001 7002 7003 7004
docker exec tep-cards python -u cards.py repro | tee "$O/logs/repro.log"
docker exec tep-cards python -u cards.py repro14 | tee "$O/logs/seeds_late_1to4.log"
docker exec tep-cards python -u cards.py late | tee "$O/logs/late.log"
docker exec tep-cards python -u cards.py wrong | tee "$O/logs/wrong.log"
docker exec tep-cards python -u cards.py boundary | tee "$O/logs/boundary.log"
docker exec tep-cards python -u cards.py longer | tee "$O/logs/longer_72h.log"
docker exec tep-cards python -u cards.py peak | tee "$O/logs/peak_6h_80.log"
mkdir -p "$O/runs"
docker cp tep-cards:/work/out/. "$O/runs/"
py "$O/요약.py" | tee "$O/logs/요약_출력.txt"
```

`tep-cards` 가 이미 있으면 `docker run` 대신 `docker start tep-cards`. 끝난 운전은 컨테이너의 `/work/out` 에 있는 JSON 을 읽고 건너뛴다. `boundary` 를 처음부터 돌리면 8시간까지 `boundary.log` 하나에 다 나온다.

## 전제

- 저장소 커밋 5325060의 파일로 돌렸다. 그 뒤 `live/forecast.py` 의 판정 이름 하나가 "감산 뒤 경보가 남음"에서 "안 멈춤, 감산 뒤 경보 남음"으로 바뀌었고 규칙은 같다. `요약.py` 는 두 이름을 같은 판정으로 센다. `logs/` 에는 옛 이름이 남아 있다.
- 화면 서버와 같다: 운전 48시간, 적분 0.0005시간, 기록 36초, 모델 예측 30분마다(기록 4시간이 쌓인 뒤부터), 앞보기 8시간, 호기별 문턱(`live/model/model.json`).
- 압력 경보는 반응기 압력이 2,708 kPa 를 5줄(3분) 연속 넘은 첫 때다. "압력 경보 뒤 n시간"은 이 시각에서 센다. 모델 경보(정지 확률이 문턱을 넘음)와 다르다.
- 대표 사고 = A 원료 상실 1 + B 조성 변화 1, 둘 다 8시간에 켬(`live/conditions.py` 의 `REPRESENTATIVE`).
- 경보 켜진 비율(about.json 의 `alarm_time`) = 안 멈춘 운전에서, 판정에 쓰는 예측점(끝에서 8시간 전까지, 73점) 가운데 모델 경보가 켜진 점의 비율을 16회 평균. 이 정의로 about.json 의 0.72·0.67 이 다시 나왔다.
- 정지 8~4h 전 경보 = 정지 8시간 전부터 4시간 전 사이 예측점 중 경보가 켜진 것이 하나라도 있음(`judge()` 의 "미리 맞힘"과 같은 창).

## 주의

- 대표 사고 한 가지, 감산 30% 한 가지에서 잰 값이다. 손쓸 시간은 사고 종류와 세기마다 다르다.
- 호기 4대가 같은 시드를 써서 16회·80회는 서로 떨어진 16번·80번이 아니다. 시드는 카드 실험 4개, 경계 실험 20개다.
- 경계 실험의 운전 기록에는 압력이 없다. 최고 압력은 `cards.py peak`(6시간 조건 80회)과 `cards.py longer`(4~7시간 조건 4회씩)로 따로 쟀다. 4·5시간은 4회 값이다.
- about.json 카드 숫자를 만든 코드와 시드는 저장소에 없다. 1·4시간 카드 값은 시드 두 벌에서 모두 같게 나왔지만, 대표 사고의 "미리 경보 3"은 어느 벌에서도 안 나왔다(2와 4). 결과.md 참고.
