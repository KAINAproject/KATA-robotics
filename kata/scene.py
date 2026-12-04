from policies.reference_replay.pick_place_vision import localize_cup
from .detection import ObservationUnavailable, find_target


def capture_cup(config, camera, mount, stop, after_ns, *, handover=False, session=None):
    def acquire(cutoff):
        try:
            frame = camera.d435_scene(after_ns=cutoff, stop=stop)
        except ValueError as exc:
            raise ObservationUnavailable(str(exc)) from exc
        if session is not None and frame["session_id"] != session:
            raise ValueError("計画後にD435が再起動しました")
        return frame["monotonic_ns"], frame
    return find_target("D435", config["detection_attempts"], after_ns, stop, acquire,
                       lambda frame: localize_cup(frame, mount, config["planning"], handover=handover))
