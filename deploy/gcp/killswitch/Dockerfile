FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY main.py /app/main.py

RUN groupadd --gid 10001 killswitch \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin killswitch \
    && chown -R killswitch:killswitch /app

USER killswitch
EXPOSE 8080
CMD ["python3", "/app/main.py"]
