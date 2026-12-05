"""Exercise the installed operator WebSocket services against a recorded KATA stack."""
import argparse
import base64
import json
import struct
import time
from uuid import uuid4

from websockets.sync.client import connect


class Client:
    def __init__(self, sock):
        self.sock = sock
        self.services, self.subs, self.latest, self.replies = {}, {}, {}, {}
        self.counter = 0
        self.wait(lambda: self.services and self.subs and self.latest.get("status", {}).get("online"))
        if self.latest["status"]["mode"] != "recorded":
            raise ValueError("This smoke test requires recorded mode")

    def pump(self, timeout):
        m = self.sock.recv(timeout=timeout)
        if isinstance(m, bytes):
            if m[0] == 1:
                sub, = struct.unpack_from("<I", m, 1)
                self.latest[self.subs[sub]] = json.loads(m[13:])
            elif m[0] == 3:
                _, call, size = struct.unpack_from("<III", m, 1)
                self.replies[call] = json.loads(m[13+size:])
            return
        msg = json.loads(m)
        if msg["op"] == "advertiseServices":
            self.services.update({s["name"]:s["id"] for s in msg["services"]})
        elif msg["op"] == "advertise":
            subs = []
            for c in msg["channels"]:
                if c["topic"].startswith("/kata/operator/"):
                    self.subs[c["id"]] = c["topic"].rsplit("/",1)[1]
                    subs.append({"id":c["id"],"channelId":c["id"]})
            if subs:
                self.sock.send(json.dumps(dict(op="subscribe",subscriptions=subs)))
        elif msg["op"] == "serviceCallFailure":
            raise RuntimeError(msg["message"])

    def wait(self, predicate, timeout=120):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError(str(self.latest.get("status"))[:800])
            self.pump(max(.05,deadline-time.monotonic()))

    def call(self, action, payload):
        self.counter += 1
        sid = self.services["/kata/"+action]
        self.sock.send(struct.pack("<BIII",2,sid,self.counter,4) + b"json" + json.dumps(payload).encode())
        self.wait(lambda:self.counter in self.replies)
        receipt = self.replies.pop(self.counter)
        assert receipt["ok"], receipt
        return receipt["run_id"]

    def start(self, action):
        rid = str(uuid4())
        assert self.call(action,dict(task="sadocupyakan-v2",request_id=rid)) == rid
        return rid

    def state(self, key, rid):
        row = self.latest["status"].get(key, {})
        if row.get("run_id") == rid:
            if row["state"] in {"error","interrupted"}:
                raise AssertionError(row)
            return row["state"]
        return None


def teaching(c):
    before = c.latest["status"]["run"].get("run_id")
    rid = c.start("teaching/start")
    c.wait(lambda:c.state("recording",rid) == "recording" and c.latest["status"]["recording"].get("counts",{}).get("/joint_states",0)>85)
    c.call("teaching/stop",dict(run_id=rid))
    c.wait(lambda:c.state("recording",rid) == "saved")
    data = c.latest["status"]["recording"]
    assert before == c.latest["status"]["run"].get("run_id")
    assert len(data["counts"]) >= 7 and data["bytes"] > 0
    print(json.dumps(data,ensure_ascii=False),flush=True)


def inference(c):
    rid = c.start("inference/home")
    c.wait(lambda:c.state("run",rid) == "complete")
    print("home",rid,flush=True)
    rid = c.start("inference/start")
    c.wait(lambda:c.latest.get("scene",{}).get("run_id")==rid and len(c.latest["scene"]["trail"])>3)
    c.call("inference/stop",dict(run_id=rid))
    c.wait(lambda:c.state("run",rid) == "stopped")
    print("stopped",rid,flush=True)
    rid = c.start("inference/start")
    c.wait(lambda:c.state("run",rid) == "complete",230)
    c.wait(lambda:c.latest.get("skills",{}).get("run_id")==rid and all(row["state"]=="return" for row in c.latest["skills"]["calls"]))
    data = c.latest["scene"]
    assert data["run_id"] == rid and len(data["measured"]) == 38 and len(data["targets"]) == 2 and len(data["table"]) == 4
    calls = c.latest["skills"]["calls"]
    assert len([s for s in calls if s["parent"] is None and s["step"]>0]) == 14
    assert len(data["trail"]) > 20 and len(data["plan"]) > 10
    c.wait(lambda:c.latest.get("perception",{}).get("run_id")==rid and c.latest["perception"].get("phase")=="handover")
    obs=c.latest["perception"]
    cloud=obs["cloud"]
    assert len(base64.b64decode(cloud["rgb"]))==3*cloud["count"]
    points=list(struct.iter_unpack("<hhh",base64.b64decode(cloud["xyz_mm_le"])))
    assert len(points)==cloud["count"] and len(points)>1000
    obj,=obs["objects"]
    lo,hi=obj["bounds_m"]
    assert obj["id"]=="handover_cup" and all(a<=p<=b for a,p,b in zip(lo,obj["position_m"],hi))
    assert sum(all(a<=v/1000<=b for a,v,b in zip(lo,pt,hi)) for pt in points)>10
    print(json.dumps(dict(observation=obs["timestamp_ns"], points=len(points), cup=obj["position_m"])),flush=True)
    print(json.dumps(dict(run=rid, calls=len(calls), trail=len(data["trail"]), plan=len(data["plan"]),
                          io=c.latest["status"]["run"].get("io"))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("exercise",choices=("teaching","inference"))
    opts = p.parse_args()
    with connect(opts.url,subprotocols=["foxglove.sdk.v1","foxglove.websocket.v1"],max_size=1<<24) as sock:
        client = Client(sock)
        (teaching if opts.exercise == "teaching" else inference)(client)
