"""Save operator edits to the kettle return for future live runs."""
from hashlib import sha256
import json
from math import hypot
from threading import Lock

from .http_client import request_json
from .modules import SKILL_SERVICES, read, write


PROFILE = "sadocomplete"
SAVE_FILE = "kettle-placement-edit.json"
MAX_OFFSET_MM = 30.
MIN_CLEARANCE_MM, MAX_CLEARANCE_MM = 20., 150.


class StaleKettleEdit(ValueError):
    pass


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def teaching_id(config):
    settings = config["kettle_return"]
    identity = dict(reference=config["reference"], arm=config["grasps"]["kettle"].get("arm_reference"),
                    frames=[settings[key] for key in ("pickup_frame", "first_frame", "last_frame")])
    if settings.get("replay_reference"):
        identity["replay_reference"] = True
    if "trajectory_prefix" in config:
        identity["trajectory_prefix"] = config["trajectory_prefix"]
    return digest(identity)


def settings_mm(config):
    settings = config["kettle_return"]
    return dict(seat_offset_mm=[round(1000 * d, 6) for d in settings.get("seat_offset_m", (0., 0., 0.))],
                clearance_mm=round(1000 * settings["clearance_m"], 6),
                waypoints=[dict(progress=p["progress"], offset_mm=[round(1000 * d, 6) for d in p["offset_m"]])
                           for p in settings.get("transfer_waypoints", ())])


def validate_offset(xyz):
    if (not isinstance(xyz, list) or len(xyz) != 3
            or any(type(x) not in (int, float) or not -MAX_OFFSET_MM <= x <= MAX_OFFSET_MM for x in xyz)
            or hypot(*xyz) > MAX_OFFSET_MM):
        raise ValueError(f"点の移動量はXYZを合わせて{MAX_OFFSET_MM:g} mm以内で指定してください")
    return xyz


def validate(settings):
    required = {"seat_offset_mm", "clearance_mm"}
    if (not isinstance(settings, dict) or not required <= settings.keys()
            or settings.keys() - required - {"waypoints"}):
        raise ValueError("設置指令の補正量と下降前の高さを指定してください")
    xyz = validate_offset(settings["seat_offset_mm"])
    height = settings["clearance_mm"]
    if type(height) not in (int, float) or not MIN_CLEARANCE_MM <= height <= MAX_CLEARANCE_MM:
        raise ValueError(f"下降前の高さは{MIN_CLEARANCE_MM:g}〜{MAX_CLEARANCE_MM:g} mmで指定してください")
    waypoints = settings.get("waypoints", [])
    if not isinstance(waypoints, list) or len(waypoints) > 19:
        raise ValueError("搬送中の経由点は19個まで指定できます")
    points = []
    for point in waypoints:
        if not isinstance(point, dict) or set(point) != {"progress", "offset_mm"}:
            raise ValueError("経由点の位置と移動量を指定してください")
        progress = point["progress"]
        if type(progress) is not int or not 5 <= progress <= 95 or progress % 5:
            raise ValueError("経由点は搬送中の5〜95 %に5 %刻みで指定してください")
        points.append(dict(progress=progress, offset_mm=validate_offset(point["offset_mm"])))
    if len({point["progress"] for point in points}) != len(points):
        raise ValueError("同じ位置に経由点が複数あります")
    return dict(seat_offset_mm=xyz, clearance_mm=height, waypoints=sorted(points, key=lambda point: point["progress"]))


def with_edit(config, settings):
    edit = validate(settings)
    placement = dict(config["kettle_return"],
                seat_offset_m=[d / 1000. for d in edit["seat_offset_mm"]],
                clearance_m=edit["clearance_mm"] / 1000.,
                transfer_waypoints=[dict(progress=p["progress"], offset_m=[x / 1000. for x in p["offset_mm"]])
                                    for p in edit["waypoints"]])
    placement.pop("replay_reference", None)
    return dict(config, kettle_return=placement)


def with_saved_edit(config, runs):
    try:
        saved = read(runs / SAVE_FILE)
    except FileNotFoundError:
        return config
    if saved["teaching"] == teaching_id(config):
        return with_edit(config, saved["settings"])
    return config


class KettleTrajectoryEditor:
    def __init__(self, profile, runs):
        self.profile = profile
        self.runs = runs
        self.lock = Lock()

    def load(self):
        base = read(self.profile)
        current = with_saved_edit(base, self.runs)
        return base, current, digest(current)

    def edit(self, body=None, *, save=False):
        with self.lock:
            base, active, revision = self.load()
            if body is not None and body.get("revision") != revision:
                raise StaleKettleEdit("保存済みの軌道が更新されました。再読み込みしてから編集してください")
            draft = settings_mm(active) if body is None else validate(body["settings"])
            result = request_json("POST", SKILL_SERVICES["trajectory/reference-ik"] + "/action",
                                  dict(operation="preview-kettle-trajectory", config=active, draft=draft), timeout=10)
            if save:
                if self.load()[2] != revision:
                    raise StaleKettleEdit("教示が更新されました。再読み込みしてから編集してください")
                write(self.runs / SAVE_FILE, dict(teaching=teaching_id(base), settings=draft))
                _, active, revision = self.load()
                result["current"] = {k: v for k, v in result["draft"].items() if k != "robot"}
            return dict(result, saved=settings_mm(active), defaults=settings_mm(base), revision=revision,
                        limits=dict(offset_mm=MAX_OFFSET_MM, clearance_mm=[MIN_CLEARANCE_MM, MAX_CLEARANCE_MM]))
