from policies.reference_replay.pick_place_vision import localize_cup
from .detection import NoTarget, ObservationUnavailable, find_target


def capture_cup(config, camera, mount, stop, after_ns, *, handover=False, session=None, on_observation=None):
    def acquire(cutoff):
        try:
            frame = camera.d435_scene(after_ns=cutoff, stop=stop)
        except ValueError as exc:
            raise ObservationUnavailable(str(exc)) from exc
        if session is not None and frame["session_id"] != session:
            raise ValueError("計画後にD435が再起動しました")
        return frame["monotonic_ns"], frame
    def detect(frame):
        try:
            result = localize_cup(frame, mount, config["planning"], handover=handover)
        except NoTarget:
            if on_observation:
                on_observation(frame, None)
            raise
        if on_observation:
            on_observation(frame, result)
        return result

    return find_target("D435", config["detection_attempts"], after_ns, stop, acquire,
                       detect)
