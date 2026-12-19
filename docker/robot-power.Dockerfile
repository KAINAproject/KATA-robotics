FROM kata-base-replay:d3d92d92b8df
WORKDIR /kata
ENV PYTHONPATH=/kata PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir --no-deps websockets==15.0.1
COPY kata/__init__.py kata/robot_power.py /kata/kata/
COPY kata/teaching_telemetry.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.robot_power"]
