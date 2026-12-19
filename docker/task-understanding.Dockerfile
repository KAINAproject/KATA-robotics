FROM python:3.12-slim
WORKDIR /kata
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY kata/motion_diagnosis.py kata/recovery_evidence.py kata/__init__.py kata/grasp_geometry.py kata/modules.py kata/skill_dialog.py kata/detection.py kata/http_client.py kata/teaching_events.py kata/hand_events.py kata/task_plan.py kata/qwen_teaching.py kata/saved_plans.py kata/task_understanding.py kata/tasks.py /kata/kata/
COPY kata/motion_report.py kata/skill_trace.py /kata/kata/
COPY scripts/infer-teaching-events /kata/scripts/infer-teaching-events
ENTRYPOINT ["python", "-m", "kata.task_understanding"]
