FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY compat/replay/ /app/policies/reference_replay/
COPY vendor/kaina_policy/integrations/wrist_cameras.py /app/kaina_policy/integrations/wrist_cameras.py
COPY kata /kata/kata
COPY library /kata/library
ENTRYPOINT ["python", "-m", "kata.trajectory"]
CMD []
