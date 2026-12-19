FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
COPY foxglove/src/model.ts /app/foxglove/inference-control-panel/src/model.ts
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY compat/replay/pinocchio_ik.py /app/policies/reference_replay/
COPY kata/__init__.py kata/robot_io.py kata/teaching_feedback.py kata/commands.py kata/forearm_integral.py kata/detection.py kata/http_client.py kata/modules.py kata/skill_dialog.py kata/journal.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.robot_io"]
CMD []
