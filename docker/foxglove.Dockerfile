FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
COPY foxglove/src/model.ts /app/foxglove/inference-control-panel/src/model.ts
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir --no-deps foxglove-sdk==0.26.0
COPY compat/replay/pinocchio_ik.py /app/policies/reference_replay/
COPY kata/camera_topics.py kata/observations.py kata/foxglove_images.py kata/d435_view.py kata/display_pose.py kata/object_timeline.py kata/tool_pose.py kata/tool_tracking.py kata/foxglove_tools.py kata/foxglove_kettle.py kata/__init__.py kata/http_client.py kata/detection.py kata/foxglove_observations.py kata/foxglove_clouds.py kata/foxglove_scene.py kata/foxglove_bridge.py /kata/kata/
COPY kata/skill_trace.py /kata/kata/
COPY kata/teaching_telemetry.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.foxglove_bridge"]
CMD []
