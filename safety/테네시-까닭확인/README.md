# 까닭 확인: 앞 실험이 「확인 필요」로 남긴 세 가지

모의 공장(테네시 이스트만 시뮬레이션) 결과이고 운전·정비 지침이 아니다.

앞의 카드실험·환경카드실험·상황확장실험은 "언제 줄이면 막나"를 쟀지만 "왜"는 재지 않았다. 발표에서 물을 만한 세 가지를 같은 시드로 다시 돌리고, 한 가지만 바꾼 운전을 더해 확인했다. 모두 199회(실패 0회)다. 답과 표는 [결과.md](결과.md)에 있고, 앞의 세 문서에도 답을 옮겨 적었다.

| 물음 | 돌린 것 |
|---|---|
| 1. stage2는 막았는데 우리는 왜 못 막았나 | B 조성 변화만 0.25·0.5·1.0으로 바꾸고 정지 2·3·4시간 전에 감산 30% |
| 2. 카드 두 장이면 왜 더 빨리 무너지고, 왜 액위로 멈췄나 | 앞 실험과 같은 운전, 한여름 카드를 셋으로 쪼갠 운전, 제어기 값 하나만 바꾼 운전 |
| 3. 원료가 바뀐 공장은 왜 들쭉날쭉한가 | 원료의 A·B 흔들림 기록을 하나씩만 되풀이한 운전 |

## 파일

- `결과.md` 답, 근거 표, 아닌 것으로 확인된 것, 남은 것, 한계
- `why.py` 도커 안에서 운전을 돌린다. 저장본이 있는 운전은 정지 시각과 까닭을 견준다
- `저장본모으기.py` 앞 실험 세 폴더의 `runs/` 에서 정지 시각만 모아 `saved.json` 을 만든다. `runs/` 가 있는 PC에서만 돈다
- `saved.json` 앞 실험 저장본 404개의 정지 시각과 까닭
- `정리.py` 운전 기록으로 표와 CSV를 만든다. 회수와 저장본 일치를 `assert`(틀리면 멈춤)로 본다
- `stage2_20회.py` stage2 원본에서 "정지까지 2~4시간 남았을 때 감산한 20회"를 꺼내 본다
- `운전별_결과.csv` 운전 1회가 한 줄(199줄). `물음1_감산.csv`, `물음2_갈라진때.csv`, `물음2_액위.csv`, `물음2_때_시드20개.csv`, `물음3_원료.csv`, `물음3_되풀이.csv`, `stage2_20회.csv` 는 결과.md 의 표다
- `logs/` 묶음별 실행 기록과 `정리_출력.txt`, `stage2_20회.txt`
- `runs/` 운전 기록 원본(npz·json 199쌍, 163MB). 저장소에는 넣지 않는 것이 좋다

## 다시 돌리기

PowerShell 로 이 폴더에서 돌린다. 표만 다시 만들 때는 도커가 필요 없지만, 이 폴더의 `runs/`·`logs/` 와 옆 폴더 `테네시-상황확장실험/runs/` 가 있어야 한다.

```powershell
py 정리.py
```

stage2 원본은 저장소(tennessee-eastman-analysis)의 Release `data-v1` 에 있는 `chuga_1.zip`(1.2GB)이다. 풀지 않고 경로만 준다.

```powershell
py -I stage2_20회.py C:\받은폴더\chuga_1.zip
```

운전부터 다시 돌리려면 컨테이너 `tep-cards` 가 필요하다. 만드는 법은 옆 폴더 `테네시-카드실험/README.md`, 화면 서버 파일을 넣는 법은 `테네시-상황확장실험/README.md` 에 있다(`/work/ext`). 거기서 화면 서버 파일만 `/work/why` 로 옮기고(앞 실험의 `runs/` 는 옮기지 않는다) 이 폴더의 파일을 넣는다. CPU 6개로 199회에 40분쯤 걸렸다.

```powershell
docker start tep-cards
docker exec tep-cards sh -c "mkdir -p /work/why/logs; cd /work/ext; cp -r sim.py runs.csv conditions.py forecast.py predict.py server.py model tables /work/why/"
docker cp why.py tep-cards:/work/why/why.py
docker cp saved.json tep-cards:/work/why/saved.json
foreach ($w in "same", "b", "bcut", "split", "parts", "level", "feed", "half") { docker exec -w /work/why -e LANG=C.UTF-8 tep-cards sh -c "python -u why.py $w > logs/$w.log 2>&1" }
docker cp tep-cards:/work/why/runs/. runs/
docker cp tep-cards:/work/why/logs/. logs/
py 정리.py
```

차례를 지켜야 한다. `bcut` 은 `same`·`b` 의 정지 시각을, `feed`·`half` 는 `same` 의 원료 기록을 읽는다. 끝난 운전은 건너뛴다.

## 전제와 주의

- 저장소 커밋 a8e478b 의 파일로 돌렸다. 저장소 파일은 고치지 않았다.
- 화면 서버의 `Plant` 만 돌린다. 모델 예측과 비교 운전은 돌리지 않는다.
- 대표 사고는 A 원료 상실 1과 B 조성 변화 1을 8시간에 함께 켠 것이다.
- `level` 은 까닭을 확인하려고 제어기 값을 바꾼 운전이다. 그렇게 고치자는 제안이 아니다.
- 시드가 칸마다 2~5개다. 비율로 읽지 않는다.
