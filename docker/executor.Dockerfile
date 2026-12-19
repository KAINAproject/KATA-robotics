FROM python:3.12-slim
WORKDIR /kata
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY kata/motion_diagnosis.py kata/__init__.py kata/server.py kata/teaching.py kata/tasks.py kata/dispatch.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py /kata/kata/
COPY kata/task_plan.py kata/grasp_geometry.py kata/teaching_events.py kata/hand_events.py /kata/kata/
COPY kata/kettle_edit.py /kata/kata/
COPY kata/motion_report.py kata/skill_trace.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.server"]
