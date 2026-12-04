FROM python:3.12-slim
WORKDIR /ui
COPY web/ /ui/
USER 65534:65534
ENTRYPOINT ["python", "-B", "/ui/gateway.py"]
