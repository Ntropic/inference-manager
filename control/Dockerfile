FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    requests \
    pyyaml \
    huggingface_hub

COPY control /app/control

CMD ["python3", "-m", "control.app"]
