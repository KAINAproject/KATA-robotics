FROM kata-wrist-dp:v3
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libosmesa6 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --only-binary=:all: mujoco==3.3.7
ENV MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
COPY kata/grasp_recovery.py kata/motion_diagnosis.py kata/cup_grasp_mask.py /kata/kata/
COPY kata/trajectory/grasp_path.py kata/trajectory/taught_replay.py kata/trajectory/catchreal_fingers.py kata/trajectory/recovery.py kata/trajectory/preview.py kata/trajectory/bowl_grip.py /kata/kata/trajectory/
COPY simulation /kata/simulation
ENTRYPOINT ["python", "-m", "simulation.rollout"]
