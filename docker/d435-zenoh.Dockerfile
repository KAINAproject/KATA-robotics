FROM kata-base-replay:d3d92d92b8df
WORKDIR /kata
ENV PYTHONPATH=/kata:/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY kata/__init__.py kata/camera_topics.py kata/d435_view.py kata/d435_preview.py kata/d435_zenoh.py /kata/kata/
ENTRYPOINT ["python", "-m", "kata.d435_zenoh"]
