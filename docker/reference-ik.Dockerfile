FROM kata-base-replay:d3d92d92b8df
WORKDIR /app
COPY foxglove/src/model.ts /app/foxglove/inference-control-panel/src/model.ts
ENV PYTHONPATH=/kata:/app:/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY compat/replay/ /app/policies/reference_replay/
COPY vendor/kaina_policy/integrations/wrist_cameras.py /app/kaina_policy/integrations/wrist_cameras.py
COPY kata/motion_diagnosis.py kata/__init__.py kata/grasp_geometry.py kata/taught.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py kata/motion_client.py kata/commands.py kata/forearm_integral.py kata/wrist_camera.py kata/observations.py kata/journal.py /kata/kata/
COPY kata/trajectory/__init__.py kata/trajectory/preview.py kata/trajectory/artifacts.py kata/trajectory/cup_fingers.py kata/trajectory/bowl_placement.py kata/trajectory/kettle_return.py kata/trajectory/taught_replay.py kata/trajectory/reference_ik.py /kata/kata/trajectory/
COPY kata/kettle_edit.py /kata/kata/
COPY kata/motion_report.py kata/pickup.py /kata/kata/
COPY kata/trajectory/preflight.py /kata/kata/trajectory/
COPY kata/trajectory/kettle_editor.py /kata/kata/trajectory/
COPY kata/trajectory/kensui_pour.py kata/trajectory/kettle_carry.py kata/trajectory/cup_wrist.py kata/trajectory/startup_search.py /kata/kata/trajectory/
COPY kata/trajectory/utensil_feedback.py /kata/kata/trajectory/
COPY kata/trajectory/recovery.py /kata/kata/trajectory/
COPY library /kata/library
COPY kata/chasen_dp3.py kata/kettle_dp3.py /kata/kata/
COPY kata/trajectory/bowl_grip.py kata/trajectory/chasen_live.py kata/trajectory/chasen_closure.py kata/trajectory/catchreal_fingers.py kata/trajectory/vs12.py kata/trajectory/whisk_entry.py /kata/kata/trajectory/
ENTRYPOINT ["python", "-m", "kata.trajectory.reference_ik"]
CMD []
