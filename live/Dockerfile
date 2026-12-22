# syntax=docker/dockerfile:1
# stage1 의 코드를 함께 쓰므로 저장소 맨 위 폴더에서 빌드한다: docker build -t tep-live -f live/Dockerfile .
FROM python:3.11.18-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
ENV PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ADD https://github.com/khalidlabs/tep-studio.git#852f0c69ab974540750d61bd1dbfafd56bfd80bb /engine
COPY stage1/patch_kernel.py /work/
RUN python /work/patch_kernel.py /engine/src/tep_studio/simulation/_cffi_build.py && pip install --no-cache-dir /engine numpy==2.4.6 pandas==3.1.2 scipy==1.17.1
RUN pip install --no-cache-dir XlsxWriter==3.3.6
WORKDIR /work
COPY stage1/sim.py stage1/tables/runs.csv live/conditions.py live/forecast.py live/predict.py live/server.py live/workbook.py live/index.html live/plant3d.js live/test_live.py live/test_conditions.py live/test_forecast.py ./
COPY live/model ./model
COPY stage1/tables/unit1.csv stage1/tables/unit2.csv stage1/tables/unit3.csv stage1/tables/unit4.csv ./tables/
EXPOSE 8030
# 컨테이너 안에서는 모든 주소로 열고, 밖으로는 docker run 의 -p 127.0.0.1 로 막는다
CMD ["python", "server.py", "--host", "0.0.0.0"]
