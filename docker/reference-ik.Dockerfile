FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY compat/replay/ /app/policies/reference_replay/
COPY vendor/kaina_policy/integrations/wrist_cameras.py /app/kaina_policy/integrations/wrist_cameras.py
COPY kata/__init__.py kata/grasp_geometry.py kata/taught.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py kata/motion_client.py kata/commands.py kata/wrist_camera.py kata/observations.py kata/journal.py /kata/kata/
COPY kata/trajectory/__init__.py kata/trajectory/preview.py kata/trajectory/artifacts.py kata/trajectory/taught_replay.py kata/trajectory/reference_ik.py /kata/kata/trajectory/
COPY library /kata/library
ENTRYPOINT ["python", "-m", "kata.trajectory.reference_ik"]
CMD []
