FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir --no-deps foxglove-sdk==0.26.0
COPY compat/replay/pinocchio_ik.py /app/policies/reference_replay/
COPY kata/__init__.py kata/http_client.py kata/detection.py kata/foxglove_observations.py kata/foxglove_clouds.py kata/foxglove_scene.py kata/foxglove_bridge.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.foxglove_bridge"]
CMD []
