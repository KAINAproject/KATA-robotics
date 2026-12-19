FROM kata-base-replay:d3d92d92b8df AS replay
FROM kata-base-wrist:985dbd39ac3a
WORKDIR /project
ENV PYTHONPATH=/kata:/project:/reference/visual_servo_dp:/reference/visual_servo_dp/runtime_packages:/reference/d435-sam3 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/ultralytics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY kata/__init__.py kata/grasp_geometry.py kata/taught.py kata/modules.py kata/skill_dialog.py kata/http_client.py kata/detection.py /kata/kata/
COPY vendor/policies /project/policies
COPY vendor/kaina_policy /project/kaina_policy
COPY vendor/training /project/training
COPY --from=replay /app/kaina_policy/foreground_pointcloud.py /app/kaina_policy/pointcloud_alignment.py /project/kaina_policy/
COPY --from=replay /app/kaina_policy/integrations/ros2_cdr.py /app/kaina_policy/integrations/table_geometry.py /project/kaina_policy/integrations/
COPY --from=replay /app/policies/common/shared_memory.py /project/policies/common/
COPY --from=replay /app/policies/dp3/shared_memory.py /project/policies/dp3/
COPY compat/replay/live.py compat/replay/pick_place_vision.py compat/replay/cupmovev3_umi_contract.py /project/policies/reference_replay/
COPY --from=replay /app/kaina_policy/integrations/msg /project/kaina_policy/integrations/msg
COPY kata/camera_topics.py kata/d435_view.py kata/d435_sam3.py kata/tool_pose.py kata/tool_tracking.py kata/live_tool_observations.py kata/live_caddy.py kata/operator_observation.py kata/teaching_capture.py kata/perception.py kata/cup_grasp_mask.py kata/grasp_observation.py kata/observations.py kata/scene.py /kata/kata/
COPY kata/kensui_observation.py kata/tool_recognition.py kata/utensil_depth.py kata/grasp_display.py kata/qwen_detection.py /kata/kata/
COPY kata/pickup.py kata/pickup_observation.py /kata/kata/
COPY kata/motion_report.py kata/skill_trace.py /kata/kata/
COPY kata/chasen_dp3.py /kata/kata/
COPY kata/teaching_telemetry.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.perception"]
CMD []
