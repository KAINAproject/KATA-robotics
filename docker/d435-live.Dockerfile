FROM kata-camera-d435:aa85055d1e4a AS camera
FROM kata-base-wrist:985dbd39ac3a AS build
WORKDIR /source
COPY --from=camera /app/realsense_shared_memory_publisher.py .
COPY compat/camera/d435-preview.patch .
RUN patch --fuzz=0 realsense_shared_memory_publisher.py d435-preview.patch

FROM camera
COPY --from=build /source/realsense_shared_memory_publisher.py /app/
COPY kata/d435_preview.py /app/
