FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
ENV PYTHONPATH=/kata:/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY kata/__init__.py kata/robot_io.py kata/teaching_feedback.py kata/commands.py kata/detection.py kata/http_client.py kata/modules.py kata/skill_dialog.py kata/journal.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.robot_io"]
CMD []
