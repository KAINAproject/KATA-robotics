FROM kata-base-wrist:985dbd39ac3a
WORKDIR /project
ENV PYTHONPATH=/kata:/project:/reference/visual_servo_dp:/reference/visual_servo_dp/runtime_packages PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/ultralytics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY kata/__init__.py kata/modules.py kata/http_client.py kata/detection.py /kata/kata/
COPY vendor/policies /project/policies
COPY vendor/kaina_policy /project/kaina_policy
COPY vendor/training /project/training
COPY compat/wrist/cupmovev3_umi_service.py /project/policies/wrist_dp/
ENTRYPOINT ["python", "-m", "policies.wrist_dp.cupmovev3_umi_service", "--bundle", "/reference/umi_palm_only_20261202"]
CMD ["--port", "8081"]
