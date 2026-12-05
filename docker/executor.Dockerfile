FROM python:3.12-slim
WORKDIR /kata
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY kata/__init__.py kata/server.py kata/teaching.py kata/tasks.py kata/dispatch.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.server"]
