# D·E 원료 사고 감산 실험

모의 공장(테네시 이스트만 시뮬레이션) 결과이고 정비·운전 지침이 아니다.

`stage2` 의 감산 실험에서는 감산 30%(생산 목표를 70%로 낮춤)를 압력 경보 뒤 4시간 안에 시작하면 정지가 0회였다. 다만 그 실험의 사고는 A 원료 상실뿐이다. **D·E 원료 사고에서도 감산 30%를 경보 뒤 10분~4시간에 시작하면 정지를 막나**를 같은 시뮬레이터로 돌려 봤다.

**답:** 못 막았다. 30%를 1시간 만에 줄이면(빠른 감산) 밸브 고착은 일찍 시작했을 때만 막았고, 유량계 오차는 235회 모두 멈췄다(219회는 그대로 둘 때보다 일찍, 16회는 늦게). 사고 크기는 모두 80%다. 표와 근거, 한계는 [결과.md](결과.md)에 있다.

## 파일

| 파일 | 내용 |
|---|---|
| `결과.md` | 용어, 결론, 표, 숫자 확인, 한계 |
| `그림_감산시각별_결과.png` | 사고 뒤 0~3시간에 감산한 결과. 막대 높이는 운전 수, 색은 결과 |
| `운전별_결과.csv` | 한 줄이 계획한 운전 하나(1,392줄). 안 돌린 것도 이유와 함께 있다 |
| `요약표.csv` | 방식 × 시작 시각 × 원인별 횟수 |
| `experiment.py` | 도커 안에서 시뮬레이션을 돌린다 |
| `collect.py` | 도커 안에서 결과를 CSV로 모은다. 감산 전 기록이 기준 운전과 같은지도 견준다 |
| `분석.py` | CSV로 표와 그림을 만든다 |
| `본데이터_견주기.py` | 감산 없는 80회가 본 데이터(`stage2/run.py`, 1,820회)의 같은 운전과 같은지 본다 |
| `logs/` | 운전마다 찍힌 진행 줄: `base.log`(감산 없음), `cut70.log`(원래 속도로 30%), `same50.log`(50%), `fast70.log`(1시간 만에 30%), `long70.log`(144시간). `분석_출력.txt` 와 `본데이터_견주기.txt` 는 두 코드의 출력 |

운전마다 남는 시계열(npz)은 용량이 커서 넣지 않았다. 표에 쓰는 값은 `운전별_결과.csv` 에 있고, 아래 명령으로 다시 만들 수 있다.

## 표와 그림만 다시 만들기

도커 없이 pandas 와 matplotlib 으로 된다. 저장소 맨 위 폴더에서 PowerShell 로 돌린다.

```powershell
py safety/테네시-DE감산/분석.py
```

본 데이터와 견주는 코드에는 `split.csv` 가 필요하다. [Release data-v1](https://github.com/seokkies/tennessee-eastman-analysis/releases/tag/data-v1)의 `hakseup.zip` 을 받아 풀고 그 안의 `split.csv` 경로를 적는다. `data/` 폴더는 `.gitignore` 에 있어 커밋되지 않는다.

```powershell
py safety/테네시-DE감산/본데이터_견주기.py data/split.csv
```

## 시뮬레이션부터 다시 돌리기

Docker 가 필요하고 따로 받을 데이터는 없다. 처음에는 CPU 12개로 12개씩 동시에 돌려 약 50분 걸렸다(감산 없는 80회만 8개씩). 지금 적힌 8개로는 전체 시간을 재지 않았다. 저장소 맨 위 폴더에서 PowerShell 로 돌린다.

```powershell
$O = "safety/테네시-DE감산"
docker build -t process-data-trust:stage1 stage1
docker run -d --name tep-de --cpus 8 --memory 2g process-data-trust:stage1 sleep infinity
docker exec tep-de mkdir -p /work/logs
foreach ($f in "stage1/sim.py", "stage2/run.py", "stage2/more.py", "$O/experiment.py", "$O/collect.py") { docker cp $f tep-de:/work/ }
docker exec tep-de sh -c "python -u experiment.py base > logs/base.log 2>&1"
docker exec tep-de sh -c "python -u experiment.py cut 0.7 > logs/cut70.log 2>&1"
docker exec tep-de sh -c "python -u experiment.py same 0.5 > logs/same50.log 2>&1"
docker exec tep-de sh -c "python -u experiment.py fast 0.7 > logs/fast70.log 2>&1"
docker exec tep-de sh -c "python -u experiment.py long 0.7 > logs/long70.log 2>&1"
docker exec tep-de python collect.py
New-Item -ItemType Directory -Force "$O/logs" | Out-Null
docker cp tep-de:/work/logs/. "$O/logs/"
docker cp tep-de:/work/out/운전별_결과.csv "$O/"
$env:PYTHONIOENCODING = "utf-8"
cmd /c "py $O/분석.py > $O/logs/분석_출력.txt"
```

- `tep-de` 컨테이너가 이미 있으면 `docker run` 대신 `docker start tep-de` 를 쓴다. 끝난 운전은 건너뛰므로 끊겨도 같은 명령으로 이어진다.
- 순서를 지킨다. `cut`·`same`·`fast` 는 `base` 의 경보·정지 시각을 읽고, `long` 은 `fast` 의 결과를 읽는다.
- CPU 수를 바꾸려면 `--cpus` 와 `experiment.py` 의 `WORKERS` 를 같이 바꾼다. `WORKERS` 는 동시에 도는 운전 수(`Pool`)에만 쓰이고, 운전마다 시드와 조건을 따로 받아 자기 파일에 저장하므로 결과는 같다. 실제로 8개씩 돌린 기준 운전과 12개씩 돌린 감산 운전의 감산 전 기록이 1,073회 모두 같았다.

## 정한 것

- 원인, 시드, 사고 시각은 `stage2/run.py`, 경보(압력 2,708 kPa를 5표본, 3분 연속 넘음)는 `stage2/more.py` 의 것을 그대로 불러 썼다. 감산은 운전 끝까지 유지한다.
- 경보 뒤 10분·1·4·8·12시간은 `stage2/more.py` 의 감산 실험에 있던 시각이고, 경보 뒤 2시간과 사고 뒤 0·1·2·3시간을 더했다.
- 돌리지 않은 시작 시각이 있다. 사고 뒤 0.5·4·6시간과 경보 뒤 0·0.5시간은 없고, 빠른 감산은 사고 뒤 0~3시간과 경보 뒤 1·4시간만 돌렸다. 시드는 원인과 호기마다 5개다.
- 빠른 감산은 제어기의 생산 목표 속도 제한만 24배로 바꿨다. 저장소 파일은 고치지 않고 실행할 때만 바꿔 끼운다.
- `stage1/sim.py`, `stage2/run.py`, `stage2/more.py` 는 저장소 커밋 a8e478b 의 것과 같다.

## 코드에서 낯설 수 있는 것

`assert`(조건이 틀리면 멈춤), `Pool`(여러 운전을 동시에 돌리기), `a | b`(사전 두 개 합치기), `replace`(설정 묶음에서 한 값만 바꾼 복사본 만들기).
