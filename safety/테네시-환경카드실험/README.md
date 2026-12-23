# 화면 환경 카드의 근거 실험: 한여름, 때가 낀 설비, 원료가 바뀐 공장

모의 공장(테네시 이스트만 시뮬레이션) 결과이고 정비·운전 지침이 아니다.

화면(`live/`)의 상황 카드 가운데 환경 카드 셋을 화면 서버와 같은 코드로 돌렸다. 묻는 것은 하나다. **이 조건이 대표 사고와 겹치면 감산 시한(생산 목표를 30% 낮춰 정지를 막을 수 있는 가장 늦은 때)이 짧아지나.**

답: 조건과 호기에 따라 다르다. 카드가 없으면 압력 경보 6시간 뒤에 감산해도 막았는데(앞 실험), 때가 낀 설비 카드를 4호기에 켜면 1시간 뒤는 막고 2시간 뒤는 20회 중 13회 멈췄다. 한여름은 6시간 뒤에도 막았다. 원료가 바뀐 공장은 사고가 없어도 압력 경보가 울려서 "경보 뒤 n시간"으로 잴 수 없었다. 결론, 표, 확인 못 한 것은 [결과.md](결과.md)에 있다.

`safety/테네시-카드실험` (작업자 카드 실험)을 이어서 한 것이고, 대표 사고만 있는 운전은 그 실험의 저장본을 비교 기준으로 읽는다. 두 폴더가 나란히 있어야 `요약.py` 가 돈다.

## 파일

- `결과.md` 용어, 결론, 표 5개, 화면에 넣은 문장과 근거, 한계
- `env_cards.py` 도커 안에서 운전을 돌린다. 화면 서버의 `Session` 에 호기·시드·사고를 넣고 카드를 화면 기본값으로 켠 뒤 48시간 또는 정지까지 돌린다
- `요약.py` 운전 결과로 표를 만들고, 회수와 앞 실험과의 일치를 `assert`(조건이 틀리면 멈춤)로 본다. `runs/` 와 `runs_valve/` 가 없으면 `운전별_결과.csv` 와 `밸브_순서.csv` 를 읽는다
- `운전별_결과.csv` 운전 1회가 한 줄(609줄)
- `요약표.csv` 상황, 카드, 호기 묶음마다 한 줄. `시드` 열이 "4개"인 줄은 시드 7001~7004, "20개"인 줄은 40001~40016을 더한 것
- `밸브_순서.csv` 4호기를 손대지 않은 운전 60회(카드 없음·한여름·때 x 시드 20개). 응축기 냉각수 밸브가 처음 100%에 닿은 시각, 최댓값, 정지 시각, 카드 없는 운전과의 압력 차이
- `logs/` 실행 기록. `check`(카드가 들어갔는지, 16회), `cards`(카드만, 64회), `accident`(손대지 않음, 48회), `cut`(감산 4·6시간, 128회), `clock`(원료 카드 같은 시각 감산, 32회), `early`(때·4호기 0~3시간, 16회), `more`(때·한여름 4호기와 원료 1호기 시드 16개 더, 128회), `more13`(때·한여름 1~3호기 시드 16개 더, 192회), `valve`(밸브와 압력의 순서, 60회), `요약_출력.txt`(`요약.py` 출력), `진행.txt`(묶음별 끝난 시각, 저장소에서는 뺐다)

운전 기록 원본(`runs/` JSON 609개, `runs_valve/` JSON 60개)은 저장소에서 뺐다. 표에 쓰는 값은 CSV에 있고, 원본을 다시 만드는 법은 아래에 있다.

`check` 16회 가운데 15회는 `cards`·`accident`·`cut` 에서 저장본으로 다시 쓰여, `runs/` 의 서로 다른 운전은 609회다. `valve` 60회 가운데 40회는 앞에서 돌린 운전을 밸브 기록까지 남기며 다시 돌린 것이고, 카드 없음 20회는 앞 실험의 운전을 다시 돌린 것이다.

## 다시 돌리기

표만 다시 만들 때는 pandas 만 있으면 된다. 저장소 맨 위 폴더에서 PowerShell 로 돌린다.

```powershell
py safety/테네시-환경카드실험/요약.py
```

운전부터 다시 돌리려면 Docker 가 필요하다. 컨테이너 `tep-cards` 가 없으면 `safety/테네시-카드실험/README.md` 의 `docker build` 와 `docker run` 을 먼저 한다. CPU 6개로 처음부터 약 45분 걸린다.

```powershell
$O = "safety/테네시-환경카드실험"
docker start tep-cards
docker exec tep-cards mkdir -p /work/env/model /work/env/tables /work/env/logs
foreach ($f in "stage1/sim.py", "stage1/tables/runs.csv", "live/conditions.py", "live/forecast.py", "live/predict.py", "live/server.py", "$O/env_cards.py") { docker cp $f tep-cards:/work/env/ }
docker cp live/model/. tep-cards:/work/env/model/
foreach ($n in 1..4) { docker cp "stage1/tables/unit$n.csv" tep-cards:/work/env/tables/ }
docker cp "safety/테네시-카드실험/운전별_결과.csv" tep-cards:/work/env/before.csv
foreach ($w in "check", "cards", "accident", "cut", "clock", "early", "more", "more13", "valve") { docker exec -w /work/env tep-cards sh -c "python -u env_cards.py $w > logs/$w.log 2>&1" }
docker cp tep-cards:/work/env/logs/. "$O/logs/"
docker cp tep-cards:/work/env/runs/. "$O/runs/"
docker cp tep-cards:/work/env/runs_valve/. "$O/runs_valve/"
py "$O/요약.py"
```

끝난 운전은 컨테이너의 `/work/env/runs` 와 `/work/env/runs_valve` 에 있는 JSON 을 읽고 건너뛴다. 앞 실험의 `/work/out` 은 건드리지 않는다.

## 전제

- 저장소 커밋 a8e478b 의 파일로 돌렸다. 따로 받을 데이터는 없다.
- 화면 서버와 같다: 운전 48시간, 기록 36초, 모델 예측 30분마다(기록 4시간이 쌓인 뒤부터), 앞보기 8시간.
- 카드 값은 `live/conditions.py` 의 `CARDS` 기본값을 그대로 읽는다. 한여름 +3℃, 때가 낀 설비 응축기 12.5%(반응기 0%), 원료가 바뀐 공장 1.
- 감산은 생산 목표를 70%로 낮춰 끝까지 두는 것이다. 카드 선택지에 없는 0·2·3·6시간은 카드가 채우는 것과 같은 변수(`production_hours`)로 넣었다.
- 원료가 바뀐 공장의 "같은 시각 감산"은 같은 호기·시드의 카드 없는 운전이 감산한 시각을 앞 실험의 `운전별_결과.csv` 에서 읽어 운전 시각으로 넣었다.

## 주의

- 호기 1~3은 같은 시드면 거의 같은 운전이다. 회수보다 시드 수를 표본 수로 본다.
- 시드 수가 조건마다 다르다. 20개로 늘린 것은 한여름·때의 손대지 않음(1~4호기)과 6시간 뒤 감산(한여름 1~4호기, 때 1~3호기), 때·4호기의 1·2시간 뒤 감산, 원료 1호기의 손대지 않음과 같은 시각 감산이다. 나머지는 4개이고, 16회 중 8회로 갈린 원료의 "경보 4시간 뒤"도 4개 그대로다.
- "막았다"는 48시간까지 안 멈췄다는 뜻이다.
