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

    def start(self, action, task="sadocupyakan-v2"):
        rid = str(uuid4())
        assert self.call(action,dict(task=task,request_id=rid)) == rid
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
    c.wait(lambda:c.latest.get("scene",{}).get("run_id")==rid and len(c.latest["scene"]["plan"])>3, 600)
    c.call("inference/stop",dict(run_id=rid))
    c.wait(lambda:c.state("run",rid) == "stopped")
    print("stopped",rid,flush=True)
    rid = c.start("inference/start")
    c.wait(lambda:c.state("run",rid) == "complete",600)
    c.wait(lambda:c.latest.get("skills",{}).get("run_id")==rid and all(row["state"]=="return" for row in c.latest["skills"]["calls"]))
    data = c.latest["scene"]
    assert data["run_id"] == rid and len(data["measured"]) == 38 and len(data["targets"]) == 2 and len(data["table"]) == 4
    calls = c.latest["skills"]["calls"]
    assert len([s for s in calls if s["parent"] is None and s["step"]>0]) == 14
    c.wait(lambda:not c.latest["scene"]["plan"] and not c.latest["scene"].get("prediction"))
    c.wait(lambda:c.latest.get("perception",{}).get("run_id")==rid and c.latest["perception"].get("phase")=="handover")
    obs=c.latest["perception"]
    obj,=obs["objects"]
    lo,hi=obj["bounds_m"]
    assert obj["id"]=="handover_cup" and all(a<=p<=b for a,p,b in zip(lo,obj["position_m"],hi))
    c.wait(lambda: c.latest.get("cloud",{}).get("run_id")==rid and "cloud" in c.latest["cloud"])
    packet = c.latest["cloud"]
    check_cloud(packet)
    print(json.dumps(dict(run=rid,calls=len(calls),points=packet["cloud"]["count"],
                          io=c.latest["status"]["run"].get("io"))),flush=True)


def check_cloud(packet):
    import numpy as np
    cloud = packet["cloud"]
    assert packet["source"] == "d435_shared_memory" and cloud["count"] > 1000
    assert len(base64.b64decode(cloud["rgb"])) == 3 * cloud["count"]
    assert len(base64.b64decode(cloud["xyz_mm_le"])) == 6 * cloud["count"]
    xyz = np.frombuffer(base64.b64decode(cloud["xyz_mm_le"]), "<i2").reshape(-1,3) / 1000
    table = np.array(packet["table"])
    local = (xyz-table[:3,3]) @ table[:3,:3]
    # Up to half a millimetre of quantization on each robot axis.
    assert np.all(local >= [-.351, -.501, -.051]) and np.all(local <= [.351, .501, .351])


def complete_teaching(c):
    from collections import defaultdict
    rid = c.start("inference/start", "sadocomplete")
    print("sadocomplete", rid, flush=True)
    predictions, captures, endpoints, first_frames = defaultdict(set), defaultdict(set), {}, {}
    sections, grasps = set(), {}
    horizon = {"grasp-right-cup-dp":10, "grasp-left-cup-dp":10, "grasp-kettle-dp":10, "grasp-chakin-dp":10, "grasp-chasen-dp":1}
    c.wait(lambda:c.latest.get("status",{}).get("run",{}).get("run_id") == rid
           and c.latest["status"]["run"].get("understanding",{}).get("state") == "ready", 600)
    last_cloud = last_step = None
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        c.pump(max(.1, deadline-time.monotonic()))
        run = c.latest.get("status",{}).get("run",{})
        scene = c.latest.get("scene",{})
        if run.get("run_id") != rid or scene.get("run_id") != rid:
            continue
        assert run["state"] not in {"error","interrupted","stopped"}, run
        assert not scene.get("fault") and not scene["trail"], scene.get("fault")
        step = scene.get("step")
        if run.get("step") != step:
            continue
        skill = run.get("skill")
        if skill == "replay-taught-section":
            sections.add(step)
        if skill in horizon:
            action, = (a for a in run["current_actions"] if (a.get("refinement") or {}).get("skill") == skill)
            grasps[step] = (action["hand"], horizon[skill], action["refinement"]["rejoin_frame"])
        if step != last_step:
            print("step", step, run.get("skill_name"), flush=True)
            last_step = step
        plan, forecast = scene["plan"], scene.get("prediction")
        if step in sections and plan:
            assert not forecast
            end = endpoints.setdefault(step, plan[-1])
            assert end == plan[-1]
            first_frames.setdefault(step, set()).add(tuple(plan[0][0]))
        if step in grasps:
            assert not plan
            if forecast:
                side, length, end = grasps[step]
                assert forecast["side"] == side and not forecast["fixture"]
                if skill in {"grasp-right-cup-dp", "grasp-left-cup-dp"}:
                    length = min(length, end - forecast["reference_frame"])
                expected = 1 + length
                assert len(forecast["points"]) == expected
                predictions[step].add(tuple(tuple(p) for p in forecast["points"]))
        packet = c.latest.get("cloud", {})
        if packet.get("run_id") == rid and "cloud" in packet and packet["timestamp_ns"] != last_cloud:
            check_cloud(packet)
            last_cloud = packet["timestamp_ns"]
            captures[step].add(hash(packet["cloud"]["xyz_mm_le"]))
        if run["state"] == "complete" and not plan and not forecast:
            break
    else:
        raise TimeoutError(rid)
    assert all(len(first_frames.get(step, ())) > 5 for step in sections)
    assert len(grasps) == len(horizon) and len(sections) >= 5
    assert all(len(predictions[step]) >= 3 for step in grasps)
    assert all(len(captures[step]) > 4 for step in (*sections,*grasps))
    assert run["io"]["robot_commands_sent"] is False
    assert run["io"]["fault"] is None
    print(json.dumps(dict(run=rid,clouds={k:len(v) for k,v in captures.items()},predictions={k:len(v) for k,v in predictions.items()},io=run["io"])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("exercise",choices=("teaching","inference","sadocomplete"))
    opts = p.parse_args()
    with connect(opts.url,subprotocols=["foxglove.sdk.v1","foxglove.websocket.v1"],max_size=1<<24) as sock:
        client = Client(sock)
        {"teaching":teaching,"inference":inference,"sadocomplete":complete_teaching}[opts.exercise](client)
