FROM kata-base-replay:d3d92d92b8df AS replay
FROM kata-base-wrist:985dbd39ac3a
WORKDIR /project
ENV PYTHONPATH=/kata:/project:/app:/app/tools:/opt/kata-pin/lib/python3.12/site-packages:/reference/visual_servo_dp:/reference/visual_servo_dp/runtime_packages PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/ultralytics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY --from=replay /usr/local/lib/python3.12/site-packages/cmeel.prefix/lib /opt/kata-pin/lib
COPY --from=replay /app/tools/reference_ee_kinematics.py /app/tools/export_urdf_ee_trajectory.py /app/tools/urdf_viewer_assets.py /app/tools/ee_trajectory_viewer.html /app/tools/
# Select the robot model helpers ahead of the unrelated NVIDIA tools package.
RUN touch /app/tools/__init__.py
COPY foxglove/src/model.ts /app/foxglove/inference-control-panel/src/model.ts
COPY --from=replay /app/deployments/anchorreplay/KAINA_metal_v4.urdf /app/deployments/anchorreplay/KAINA_metal_v4.urdf
COPY --from=replay /app/kaina_policy/foreground_pointcloud.py /project/kaina_policy/
COPY --from=replay /app/kaina_policy/integrations/ros2_cdr.py /project/kaina_policy/integrations/
COPY kata/grasp_recovery.py kata/__init__.py kata/grasp_geometry.py kata/taught.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py kata/cup_grasp_mask.py kata/motion_client.py /kata/kata/
COPY kata/trajectory/__init__.py kata/trajectory/preview.py kata/trajectory/artifacts.py kata/trajectory/taught_replay.py kata/trajectory/catchreal_fingers.py kata/trajectory/grasp_path.py kata/trajectory/cup_pick.py kata/trajectory/cup_wrist.py kata/trajectory/wrist_dp.py /kata/kata/trajectory/
COPY compat/replay/cupmovev3_umi_contract.py compat/replay/pick_place_phases.py compat/replay/pinocchio_ik.py compat/replay/visual_servo_dp.py compat/replay/segments.py /project/policies/reference_replay/
COPY vendor/policies /project/policies
COPY vendor/kaina_policy /project/kaina_policy
COPY vendor/training /project/training
COPY compat/wrist/cupmovev3_umi_service.py /project/policies/wrist_dp/
COPY kata/pickup.py kata/chasen_dp3.py /kata/kata/
COPY kata/trajectory/pickup.py /kata/kata/trajectory/
COPY kata/trajectory/recovery.py /kata/kata/trajectory/
COPY kata/trajectory/bowl_grip.py kata/trajectory/chasen_model.py /kata/kata/trajectory/
ENTRYPOINT ["python", "-m", "policies.wrist_dp.cupmovev3_umi_service", "--bundle", "/reference/umi_palm_only_20261202"]
CMD ["--port", "8081"]
