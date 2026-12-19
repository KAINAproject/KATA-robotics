"""Read actuator voltages from the control PC's Foxglove bridge."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
import signal
import struct
from threading import Event, Lock, Thread
import time


TOPIC = "/kaina/master/joint_sensors"
MESSAGE_TYPE = "kaina_msgs/msg/JointSensorArray"
ARM_JOINTS = {"shoulder_pitch", "shoulder_roll", "upperarm", "elbow", "forearm", "wrist_pitch", "wrist_yaw"}
FINGERS = ("pinky_", "ring_", "middle_", "index_", "thumb_")
LABELS = {"arms": "腕", "hands": "手"}
VOLTAGE_FAULT = 0x08
INVALID_DIAGNOSTIC = 0x01 | 0x04  # Communication fault or stale diagnostics.
STALE_SECONDS = 3
ARM_AUDIO_LIMIT_V = 33
CONFIRM_SECONDS = 2
MAX_CONFIRM_GAP_SECONDS = 1
RECOVERY_MARGIN_V = 0.5


class PowerMonitor:
    def __init__(self, arm_limit, hand_limit):
        self.limits = {"arms": arm_limit, "hands": hand_limit}
        if any(not math.isfinite(limit) or limit <= 0 for limit in self.limits.values()):
            raise ValueError("Voltage thresholds must be positive and finite")
        self.lock = Lock()
        self.sample_at = None
        self.low = set()
        self.pending = {}
        self.audio_since = None

    def update(self, joints, now, *, new_source=False):
        readings, faults = {}, []
        configured = valid = 0
        for joint in joints:
            if not joint.configured:
                continue
            configured += 1
            flags = joint.status.value
            if flags & INVALID_DIAGNOSTIC:
                continue
            if flags & VOLTAGE_FAULT:
                faults.append(joint.name)
            _, _, name = joint.name.partition("_")
            group = "arms" if name in ARM_JOINTS else "hands" if name.startswith(FINGERS) else None
            volts = joint.supply_voltage
            if not group or not joint.available or not math.isfinite(volts) or volts < 0:
                continue
            valid += 1
            if group not in readings or volts < readings[group]["voltage_v"]:
                readings[group] = dict(joint=joint.name, voltage_v=volts)

        with self.lock:
            if new_source or self.sample_at is None or now - self.sample_at > MAX_CONFIRM_GAP_SECONDS:
                self.pending.clear()
                self.audio_since = None
            # Ignore zero readings and the brief dip as the power rail switches off.
            arm_v = readings.get("arms", {}).get("voltage_v")
            if arm_v is None or not 0 < arm_v < ARM_AUDIO_LIMIT_V:
                self.audio_since = None
            elif self.audio_since is None:
                self.audio_since = now
            for group, limit in self.limits.items():
                reading = readings.get(group)
                active = group in self.low
                boundary = limit + RECOVERY_MARGIN_V if active else limit
                volts = reading["voltage_v"] if reading else None
                crossed = volts is not None and (volts >= boundary if active else volts <= boundary)
                if not crossed:
                    self.pending.pop(group, None)
                elif now - self.pending.setdefault(group, now) >= CONFIRM_SECONDS:
                    self.low.symmetric_difference_update({group})
                    self.pending.pop(group)
            self.sample_at = now
            self.readings, self.faults = readings, faults
            self.configured, self.valid = configured, valid

    def disconnect(self):
        with self.lock:
            self.sample_at = None
            self.pending.clear()

    def status(self, now):
        with self.lock:
            if self.sample_at is None or now - self.sample_at >= STALE_SECONDS:
                message = "実機の電圧データを受信できません"
                if self.low:
                    message += "。低電圧からの復帰を確認できていません"
                return dict(state="unavailable", message=message)

            state, messages = "ok", []
            if not self.valid or self.valid < self.configured:
                state = "unavailable"
                messages.append(f"電圧を取得できた関節は {self.valid}/{self.configured} 軸です")
            if self.low:
                state = "low"
                for group, label in LABELS.items():
                    if group not in self.low:
                        continue
                    reading = self.readings.get(group)
                    if reading is None or reading["voltage_v"] > self.limits[group]:
                        messages.append(f"{label}の低電圧からの復帰を確認中")
                    else:
                        messages.append(f"{label}の低電圧 {reading['voltage_v']:.1f} V（{reading['joint']}）")
            if self.faults:
                state = "fault"
                joints = "、".join(self.faults[:3])
                if len(self.faults) > 3:
                    joints += f" ほか{len(self.faults) - 3}軸"
                messages.insert(0, f"実機が入力電圧の異常を検出（{joints}）")
            audio_low = (self.audio_since is not None
                         and self.sample_at - self.audio_since >= CONFIRM_SECONDS
                         and now - self.sample_at <= MAX_CONFIRM_GAP_SECONDS)
            return dict(state=state, arm_audio_low=audio_low, message="。".join(messages), minimum=self.readings,
                        limits_v=self.limits, available_joints=self.valid, configured_joints=self.configured)


FAULT_BITS = {1: "通信異常", 2: "関節実測の更新停止", 4: "診断値の更新停止", 8: "入力電圧異常",
              16: "過熱", 32: "電気系異常", 64: "過負荷", 128: "その他の機器異常"}
ARM_LABELS = dict(shoulder_pitch="肩ピッチ", shoulder_roll="肩ロール", upperarm="上腕", elbow="肘",
                  forearm="前腕", wrist_pitch="手首ピッチ", wrist_yaw="手首ヨー")
DIGITS = dict(thumb="親指", index="人差し指", middle="中指", ring="薬指", pinky="小指")


def joint_label(name):
    side, _, axis = name.partition("_")
    prefix = {"right": "右", "left": "左"}.get(side)
    if not prefix:
        return name
    if axis in ARM_LABELS:
        return prefix + ARM_LABELS[axis]
    finger, _, joint = axis.partition("_")
    return prefix + DIGITS[finger] + joint.upper() if finger in DIGITS else name


def actuator_faults(raw):
    faults = []
    if raw.strip().lower() in ("", "none"):
        return faults
    for entry in raw.split(","):
        key, value = entry.strip().rsplit("=", 1)
        name = key.split(":")[-1].strip()
        flags = int(value)
        if not name or not 0 <= flags <= 255:
            raise ValueError("Invalid actuator status")
        if flags:
            faults.append(dict(joint=name, label=joint_label(name), flags=flags,
                               reasons=[text for bit, text in FAULT_BITS.items() if flags & bit]))
    return sorted(faults, key=lambda row: row["joint"])


class DeviceMonitor:
    def __init__(self):
        self.last = (None, [])
        self.pending = {}
        self.offline = False

    def reset(self):
        self.last = None, []
        self.pending.clear()
        self.offline = True

    def update(self, sample, now, power=None):
        # A cached BoardHealth packet may arrive together with the first failed bus cycle.
        bus = next((r for r in sample.status if r.name.endswith("kainaEtherCAT")), None)
        if bus is not None:
            fields = {v.key: v.value for v in bus.values}
            if fields.get("wkc_fault_active") == "true" and int(fields.get("actual_wkc", 1)) <= 0:
                self.reset()
                if power is not None:
                    with power.lock:
                        power.low.clear()
                        power.pending.clear()
                        power.audio_since = None
                return
        if power is not None:
            with power.lock:
                if (power.sample_at is None or now - power.sample_at > MAX_CONFIRM_GAP_SECONDS
                        or (power.readings and all(v["voltage_v"] <= 0 for v in power.readings.values()))):
                    self.reset()
                    return
        if self.offline and bus is None:
            return
        for row in sample.status:
            if row.name.split(":")[-1].strip() != "kainaBoardHealth":
                continue
            fields = {v.key: v.value for v in row.values}
            if row.level == 3 or int(fields.get("board_health_sample_age_ms", 0)) >= STALE_SECONDS * 1000:
                continue
            faults = actuator_faults(fields["actuator_statuses"])
            if not faults and row.level == 2:
                faults = [dict(joint="board", label="制御基板", flags=0, reasons=[row.message])]
            if self.last[0] is None or now - self.last[0] > MAX_CONFIRM_GAP_SECONDS:
                self.pending.clear()
            self.offline = False
            # Require continuous evidence for each bit, even when other faults come and go.
            pending, confirmed = {}, []
            for fault in faults:
                reasons = []
                for reason in fault["reasons"]:
                    key = fault["joint"], reason
                    pending[key] = self.pending.get(key, now)
                    if now - pending[key] >= CONFIRM_SECONDS:
                        reasons.append(reason)
                if reasons:
                    flags = sum(bit for bit, label in FAULT_BITS.items() if label in reasons)
                    confirmed.append(dict(fault, flags=flags, reasons=reasons))
            self.pending = pending
            self.last = now, confirmed

    def status(self, now):
        stamp, faults = self.last
        fresh = stamp is not None and now - stamp < STALE_SECONDS
        return dict(fresh=fresh, faults=faults if fresh else [])


def watch_devices(monitor, url, stop, power):
    while not stop.is_set():
        try:
            for sample in ros_samples(url, stop, "/diagnostics", "diagnostic_msgs/msg/DiagnosticArray"):
                before = monitor.last[1]
                monitor.update(sample, time.monotonic(), power)
                if before != monitor.last[1]:
                    logging.info("Actuator status changed %s", monitor.last[1])
        except Exception as exc:
            logging.warning("実機の機器診断を受信できません (%s)", exc)
            stop.wait(1)


def ros_samples(url, stop, topic, message_type):
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg
    from websockets.sync.client import connect

    with connect(url, subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"], proxy=None,
                 open_timeout=3, close_timeout=1, compression=None, max_size=4 * 1024**2) as socket:
        deadline = time.monotonic() + STALE_SECONDS
        types, channel_id = None, None
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("No fresh actuator sample")
            packet = socket.recv(timeout=remaining)
            if isinstance(packet, str):
                msg = json.loads(packet)
                if msg["op"] == "unadvertise" and channel_id in msg["channelIds"]:
                    raise RuntimeError("Actuator topic disappeared")
                if msg["op"] == "advertise" and types is None:
                    for channel in msg["channels"]:
                        if channel["topic"] != topic:
                            continue
                        if channel["encoding"] != "cdr" or channel["schemaName"] != message_type:
                            raise ValueError("Unexpected actuator message type")
                        types = get_typestore(Stores.ROS2_HUMBLE)
                        types.register(get_types_from_msg(channel["schema"], message_type))
                        channel_id = channel["id"]
                        socket.send(json.dumps(dict(op="subscribe", subscriptions=[dict(id=1, channelId=channel_id)])))
                        break
                continue
            # Foxglove message data: Opcode, subscription ID, timestamp, then ROS CDR.
            if types is None or len(packet) < 13 or struct.unpack_from("<BI", packet) != (1, 1):
                continue
            sample = types.deserialize_cdr(packet[13:], message_type)
            if topic == "/diagnostics":
                from .teaching_telemetry import publish
                publish("diagnostics", packet[13:])
            deadline = time.monotonic() + STALE_SECONDS
            yield sample


def joint_samples(url, stop, previous):
    owner, sequence = previous
    deadline = time.monotonic() + STALE_SECONDS
    for sample in ros_samples(url, stop, TOPIC, MESSAGE_TYPE):
        if time.monotonic() > deadline:
            raise TimeoutError("No fresh actuator sample")
        identity = bytes(sample.owner_instance_id.uuid)
        new_source = identity != owner
        if not new_source and sample.sample_sequence <= sequence:
            continue
        owner, sequence = identity, sample.sample_sequence
        now = time.monotonic()
        deadline = now + STALE_SECONDS
        yield (owner, sequence), sample.joints, now, new_source
def watch(monitor, url, stop):
    last_state = None
    previous = None, -1
    while not stop.is_set():
        try:
            for previous, joints, now, new_source in joint_samples(url, stop, previous):
                monitor.update(joints, now, new_source=new_source)
                status = monitor.status(now)
                if status["state"] != last_state:
                    last_state = status["state"]
                    if last_state == "ok":
                        logging.info("実機の電圧監視中（%d軸）", status["available_joints"])
                    else:
                        logging.warning(status["message"])
        except Exception as exc:
            monitor.disconnect()
            if last_state != "unavailable":
                logging.warning("実機の電圧データを受信できません (%s)", exc)
                last_state = "unavailable"
            stop.wait(1)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    monitor = PowerMonitor(float(os.environ.get("KATA_ARM_LOW_V", "36.0")),
                           float(os.environ.get("KATA_HAND_LOW_V", "11.0")))
    url = os.environ["KATA_CONTROLLER_FOXGLOVE_URL"]
    stop = Event()

    devices = DeviceMonitor()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/status":
                self.send_error(404)
                return
            now = time.monotonic()
            status = monitor.status(now)
            if devices.offline:
                status = dict(state="unavailable", message="", arm_audio_low=False)
            payload = json.dumps(dict(status, devices=devices.status(now)), ensure_ascii=False, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    diagnostics = Thread(target=watch_devices, args=(devices, url, stop, monitor), name="actuator-diagnostics")
    worker = Thread(target=watch, args=(monitor, url, stop), name="actuator-voltage")
    with ThreadingHTTPServer(("0.0.0.0", 8080), Handler) as server:
        def shutdown(*_):
            stop.set()
            Thread(target=server.shutdown, daemon=True).start()

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, shutdown)
        diagnostics.start()
        worker.start()
        try:
            server.serve_forever(.1)
        finally:
            stop.set()
            worker.join()
            diagnostics.join()


if __name__ == "__main__":
    main()
