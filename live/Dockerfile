# syntax=docker/dockerfile:1
FROM python:3.11.18-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
ENV PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ADD https://github.com/khalidlabs/tep-studio.git#852f0c69ab974540750d61bd1dbfafd56bfd80bb /engine
RUN pip install --no-cache-dir /engine numpy==2.4.6 pandas==3.1.2 scipy==1.17.1
WORKDIR /work
COPY server.py index.html test_live.py /work/
EXPOSE 8030
# 컨테이너 안에서는 모든 주소로 열고, 밖으로는 docker run 의 -p 127.0.0.1 로 막는다
CMD ["python", "server.py", "--host", "0.0.0.0"]
