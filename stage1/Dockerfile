# syntax=docker/dockerfile:1
FROM python:3.11.18-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
ENV PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ADD https://github.com/khalidlabs/tep-studio.git#852f0c69ab974540750d61bd1dbfafd56bfd80bb /engine
COPY patch_kernel.py /work/
RUN python /work/patch_kernel.py /engine/src/tep_studio/simulation/_cffi_build.py && pip install --no-cache-dir /engine numpy==2.4.6 pandas==3.1.2 scipy==1.17.1
WORKDIR /work
COPY sim.py run.py check.py tables.py control_map.py ./
