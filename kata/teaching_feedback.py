"""Read-only raw JointState subscription for teaching, independent of the motion session."""
import base64
from collections import deque
from threading import Event, Lock, Thread

from .modules import alive, profile_path, read, run_dir


class FeedbackSubscriptions:
    def __init__(self):
        self.lock = Lock()
        self.subscriptions = {}

    def handle(self, route, job):
        directory = run_dir(job)
        if job["mode"] != "live":
            raise ValueError("Recorded teaching reads the source bag")
        with self.lock:
            observer = self.subscriptions.get(directory)
            if route == "teaching-close":
                if observer:
                    self.subscriptions.pop(directory).close()
                return {}
            if not alive(directory):
                raise InterruptedError("録画が終了しました")
            if route == "teaching-open":
                if observer is None:
                    observer = JointObserver(read(profile_path(job))["zenoh"])
                    self.subscriptions[directory] = observer
                    Thread(target=self.reap, args=(directory, observer), daemon=True).start()
                return {"ready":True}
            if route == "teaching-read" and observer:
                return observer.batch(int(job["args"]["after"]))
            raise ValueError("関節録画セッションがありません")

    def reap(self, directory, observer):
        while not observer.closed.wait(.25):
            if not alive(directory):
                with self.lock:
                    if self.subscriptions.get(directory) is observer:
                        self.subscriptions.pop(directory).close()
                return

    def close(self):
        with self.lock:
            for observer in self.subscriptions.values():
                observer.close()
            self.subscriptions.clear()


class JointObserver:
    def __init__(self, zenoh):
        from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
        self.lock = Lock()
        self.samples = deque(maxlen=1024)
        self.sequence = 0
        self.closed = Event()
        self.adapter = Ros2CdrZenohAdapter(dict(zenoh, allow_command_publish=False, shadow_mode=True),
                                          lambda _: None, on_raw_message=self.receive)
        try:
            self.adapter.start()
        except Exception:
            self.adapter.close()
            raise

    def receive(self, topic, msgtype, payload, timestamp_ns):
        if topic == "/joint_states" and msgtype == "sensor_msgs/msg/JointState":
            with self.lock:
                self.sequence += 1
                self.samples.append((self.sequence, timestamp_ns, bytes(payload)))
        return True

    def batch(self, after):
        with self.lock:
            if self.samples and after + 1 < self.samples[0][0]:
                raise ValueError("録画が関節受信バッファに追従できませんでした")
            samples = [s for s in self.samples if s[0] > after][:100]
        return {"samples":[(seq, str(ns), base64.b64encode(data).decode()) for seq,ns,data in samples]}

    def close(self):
        self.closed.set()
        self.adapter.close()
