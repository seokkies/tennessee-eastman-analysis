# 안 돌린 사고에서도 설비가 멈추나

본 데이터(`stage2/run.py`)에서 멈춘 운전은 A 원료 상실과 D·E 원료 사고에서만 나왔다. 엔진이 넣을 수 있는 다른 사고(IDV)를 기본 세기 1.0으로 넣어도 멈추는지, 멈춘다면 경보 뒤 손쓸 시간이 얼마인지 보려고 72시간 운전 480회(단독 21가지 420회, 겹침 3가지 60회)를 새로 돌렸다. 시뮬레이션 결과이고 정비·운전 지침이 아니다.

결과와 한계는 [결과.md](결과.md)에 있다.

## 파일

- `결과.md` 결론, 표, 숫자 확인, 한계
- `cases.py` 도커 안에서 운전을 돌리고 한 줄씩 모은다. 시뮬레이터(`stage1/sim.py`), 본 운전 목록(`stage2/run.py`), 경보 정의(`stage2/more.py`)는 저장소 것을 불러 쓴다. 운전 길이 72시간, 사고 시각 24~32시간, 흔들리는 냉각은 stage2와 같다. 시드는 본 데이터와 겹치지 않게 20001번(단독)·30001번(겹침)부터다.
- `요약.py` `운전별_결과.csv`(480줄)로 `요약표.csv`(사고 × 호기)를 만들고 합계가 맞는지 `assert`(조건이 틀리면 멈춤)로 확인한다. `결과.md` 에 옮긴 숫자도 찍는다.
- `운전별_결과.csv` 운전 1회가 한 줄. 정지 여부, 첫 경보 시각, 사고 전·뒤 최고 압력, 경보가 켜진 시간, 탱크 액위 범위
- `요약표.csv` 사고 × 호기(1~4, 전체) 한 줄씩
- `logs/` 실행 기록. `check.log` 재현, `single_07.log` 시간 재기(7번 사고 20회), `single.log` 단독 420회, `pair_normal.log` 겹침 60회와 사고만 뺀 짝 운전 21회, `요약_출력.txt` `요약.py` 출력

## 다시 돌리기

필요한 것: Docker, 표만 다시 만들 때는 pandas. 저장소 맨 위 폴더에서 Git Bash로 돌린다. 8개를 동시에 돌려 단독 420회에 약 30분 걸렸다. `$O` 는 이 폴더 경로이고 `C:/...` 꼴로 둔다(`MSYS_NO_PATHCONV=1` 에서는 `/c/...` 꼴을 `docker cp` 가 못 찾을 수 있다). 폴더 이름이 다르면 첫 줄을 고친다. `tee` 가 `logs/` 의 기록을 같은 이름으로 다시 만든다.

```
O="$(pwd -W)/stage2/테네시-다른사고"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$O/logs"
docker build -t process-data-trust:stage1 stage1
docker run -d --name tep-cases --cpus 8 --memory 2g process-data-trust:stage1 sleep infinity
for f in stage1/sim.py stage2/run.py stage2/more.py "$O/cases.py"; do docker cp "$f" tep-cases:/work/; done
docker exec tep-cases python -u cases.py check | tee "$O/logs/check.log"
docker exec tep-cases python -u cases.py single 7 | tee "$O/logs/single_07.log"
docker exec tep-cases python -u cases.py single | tee "$O/logs/single.log"
docker exec tep-cases python -u cases.py pair | tee "$O/logs/pair_normal.log"
echo "====" >> "$O/logs/pair_normal.log"
docker exec tep-cases python -u cases.py normal | tee -a "$O/logs/pair_normal.log"
docker exec tep-cases python cases.py collect
docker cp tep-cases:/work/out/운전별_결과.csv "$O/"
py "$O/요약.py" | tee "$O/logs/요약_출력.txt"
```

`tep-cases` 가 이미 있으면 `docker run` 대신 `docker start tep-cases` 를 쓴다. 끝난 운전은 건너뛰고 저장된 결과를 다시 찍는다. 표만 다시 만들 때는 첫 줄(`O=`)과 마지막 줄만 돌린다.

## 전제

- 엔진과 이미지는 `stage1` 것을 그대로 쓴다. `stage1/sim.py` 를 고치면 결과가 달라질 수 있다.
- 사고 세기는 엔진 기본값 1.0 하나다. IDV 4, 5, 11, 12, 17, 18은 호기 조건과 부딪혀 저장소 코드가 막으므로 뺐다.
- 경보는 반응기 압력이 2,708 kPa를 5표본(3분) 연속 넘은 때다(stage2와 같은 정의).

## 주의

- 호기 4대가 같은 시드를 써서 사고마다 독립 표본은 시드 5개뿐이다. 20회를 서로 다른 20번으로 세지 않는다.
- 정지가 0회라 "정지까지 남은 시간"은 잴 수 없었다. 경보 횟수는 일부러 사고를 넣은 자료의 값이라 실제 경보 적중률이 아니다.
- 재현 확인에 쓴 저장 정지 시각은 [Release data-v1](https://github.com/seokkies/tennessee-eastman-analysis/releases/tag/data-v1) `hakseup.zip` 의 `split.csv` 에 있다.
