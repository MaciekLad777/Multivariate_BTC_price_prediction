FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
WORKDIR /app
COPY pyproject.toml ./
COPY src/ src/
COPY deploy/requirements-linux-amd64.txt ./
RUN --mount=type=secret,id=pip_ca \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && pip install --no-cache-dir -r requirements-linux-amd64.txt \
    && pip install --no-cache-dir --no-deps . \
    && pip check \
    && groupadd --system --gid 10001 monitor \
    && useradd --system --uid 10001 --gid monitor --create-home monitor \
    && mkdir /state \
    && chown monitor:monitor /state
USER monitor
VOLUME ["/state"]
ENTRYPOINT ["python", "-m", "btc_monitor", "--state", "/state"]
CMD ["daily"]
