"""Exercise the concurrent dependencies used during a live wrist correction."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Thread
import unittest
from unittest.mock import patch

from kata import dispatch
from kata.detection import TargetNotDetected
from kata.modules import MODE, error_detail
from kata.skill_dialog import SkillDialogs, drive


LIBRARY = Path("/kata/library") if Path("/kata/library").is_dir() else Path(__file__).resolve().parents[1] / "library"


class SkillDialogTests(unittest.TestCase):
    def run_skill(self, skill, invoke):
        dialogs, aborted = SkillDialogs(), Event()

        class Provider(BaseHTTPRequestHandler):
            def do_POST(self):
                message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/dialog/skill":
                    return dialogs.serve(self, message, skill, lambda: True, error_detail)
                result = dialogs.reply(message)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval":.02})
            worker.start()
            try:
                return drive(f"http://127.0.0.1:{server.server_port}", "/dialog/skill", {},
                             invoke, error_detail, aborted.set)
            finally:
                server.shutdown()
                worker.join()
                self.assertFalse(aborted.is_set())
                self.assertFalse(dialogs.pending)

    def test_observation_can_finish_while_a_segment_is_playing(self):
        playing, observed = Event(), Event()

        def skill(job):
            with ThreadPoolExecutor(max_workers=1) as worker:
                motion = worker.submit(job.ask, "play-motion")
                self.assertTrue(playing.wait(2))
                sample = job.ask("observe-grasp-wrist", target="right-cup", after_ns=47)
                observed.set()
                return {"observation":sample, "receipt":motion.result()}

        def invoke(name, args):
            if name == "play-motion":
                playing.set()
                self.assertTrue(observed.wait(2))
                return {"sent_ns":50}
            self.assertEqual((name, args), ("observe-grasp-wrist", {"target":"right-cup", "after_ns":47}))
            return {"stamp_ns":48}

        self.assertEqual(self.run_skill(skill, invoke), {"observation":{"stamp_ns":48}, "receipt":{"sent_ns":50}})

    def test_missing_target_round_trip_preserves_source_and_attempts(self):
        def missing(name, args):
            raise TargetNotDetected("D435", 3)

        with self.assertRaises(TargetNotDetected) as caught:
            self.run_skill(lambda job: job.ask("observe-anchor"), missing)
        self.assertEqual((caught.exception.source, caught.exception.attempts), ("D435", 3))

    def test_timed_dependency_records_both_sides_without_passing_metadata_to_model(self):
        times = {}
        def invoke(name, args):
            self.assertEqual(args, {"pair": "payload"})
            return {"result": 5}
        result = self.run_skill(lambda job: job.ask("predict-left-cup-dp3", pair="payload", _timing=times), invoke)
        self.assertEqual(result, {"result": 5})
        # The reader may wake before the writer gets scheduled again after flush.
        for keys in (("encode_start", "encoded", "sent", "replied"),
                     ("encoded", "received", "decoded", "worker", "answered", "replied")):
            stamps = [times[k] for k in keys]
            self.assertEqual(stamps, sorted(stamps))

    def test_expired_cup_request_is_dropped_before_gpu_dispatch(self):
        dispatcher = dispatch.SkillDispatcher(LIBRARY)
        job = dict(run_id="00000000-0000-0000-0000-000000000001", mode=MODE,
                   profile="sadocomplete", step=8, args={}, inputs={})
        def dialog(url, path, job, invoke, error_detail, abort):
            for side in ("left", "right"):
                name = f"predict-{side}-cup-dp3"
                self.assertEqual(invoke(name, {"deadline_ns": 399}), {"expired": True})
                self.assertEqual(invoke(name, {"deadline_ns": 400}), {"action": [1]})
            return {}
        with (patch.object(dispatch, "alive", return_value=True), patch.object(dispatcher, "trace"),
              patch.object(dispatch, "monotonic_ns", return_value=400),
              patch.object(dispatch, "drive", side_effect=dialog),
              patch.object(dispatch, "request_json", return_value={"action": [1]}) as rpc):
            dispatcher.invoke("replay-taught-section", job, root=True)
        self.assertEqual(rpc.call_count, 2)

    def test_returned_failed_motion_report_is_an_error_in_call_history(self):
        dispatcher = dispatch.SkillDispatcher(LIBRARY)
        job = dict(run_id="00000000-0000-0000-0000-000000000001", mode=MODE, profile="sadocomplete", step=2, args={})
        report = dict(state="failed", rows=[], message="所作15　建水の位置差 109.8 mm、補正上限 90 mm")
        with (patch.object(dispatch, "alive", return_value=True), patch.object(dispatcher, "trace") as trace,
              patch.object(dispatch, "drive", return_value=report)):
            self.assertEqual(dispatcher.invoke("check-motion-plan", job), report)
        self.assertEqual(trace.call_args.args[-1], "error")
        self.assertEqual(trace.call_args.kwargs["error"], dict(code="motion_preflight_failed", message=report["message"]))

    def test_cup_wrist_skill_can_manage_a_pending_segment(self):
        dispatcher = dispatch.SkillDispatcher(LIBRARY)
        job = dict(run_id="00000000-0000-0000-0000-000000000001", mode=MODE,
                   profile="sadocupyakan-v2", step=7, args={}, inputs={})
        dispatcher.sessions[job["run_id"]] = "test-motion-token"

        def wrist_dialog(url, path, skill_job, invoke, error_detail, abort):
            for action in ("begin-motion", "read-motion", "cut-motion"):
                self.assertEqual(invoke(action, {"segment_id": "test-segment"}), {"done": True})
            with self.assertRaisesRegex(ValueError, "cannot invoke open-motion"):
                invoke("open-motion", {})
            return {"done": True}

        with (patch.object(dispatch, "alive", return_value=True), patch.object(dispatcher, "trace"),
              patch.object(dispatch, "drive", side_effect=wrist_dialog),
              patch.object(dispatch, "request_json", return_value={"done": True}) as robot_io):
            self.assertEqual(dispatcher.invoke("correct-cup-wrist-dp", job, root=True), {"done": True})

        routed = [call.args[2] for call in robot_io.call_args_list]
        self.assertEqual([request["operation"] for request in routed], ["segment", "state", "cut"])
        for request in routed:
            self.assertEqual(request["run_id"], job["run_id"])
            self.assertEqual(request["token"], "test-motion-token")
            self.assertEqual(request["args"], {"segment_id": "test-segment"})

    def test_left_cup_grasp_can_read_joint_history_before_closing(self):
        dispatcher = dispatch.SkillDispatcher(LIBRARY)
        context = dict(run_id="00000000-0000-0000-0000-000000000001", mode=MODE,
                       profile="sadocomplete", step=4)
        feedback = {"stamp": 48, "joints": [0.2], "history": [[47, [0.1]]]}

        def wrist_dialog(url, path, job, invoke, error_detail, abort):
            return self.run_skill(lambda wrist: wrist.ask("read-joints", history=True), invoke)

        with (patch.object(dispatch, "alive", return_value=True), patch.object(dispatcher, "trace"),
              patch.object(dispatch, "drive", side_effect=wrist_dialog),
              patch.object(dispatch, "request_json", return_value=feedback) as robot_io):
            result = dispatcher.invoke("grasp-left-cup-dp", dict(context, args={}, inputs={}), root=True)

        robot_io.assert_called_once_with("POST", dispatch.SKILL_SERVICES["robot-io"] + "/action",
                                         dict(context, operation="feedback", args={"history": True}), timeout=None)
        self.assertEqual(result, feedback)

    def test_initial_search_routes_retreat_and_its_receipt_through_executor(self):
        dispatcher = dispatch.SkillDispatcher(LIBRARY)
        context = dict(run_id="00000000-0000-0000-0000-000000000001", mode=MODE, profile="sadocomplete", step=1)
        def dialog(url, path, job, invoke, error_detail, abort):
            if url == dispatch.SKILL_SERVICES["perception"]:
                self.assertEqual(path, "/dialog/skill")
                return invoke("clear-startup-view", {"view":1})
            self.assertEqual((url, path, job["args"]), (dispatch.SKILL_SERVICES["trajectory/reference-ik"],
                                                       "/dialog/action", {"view":1}))
            self.assertEqual(invoke("open-motion", {}), {"ready":True})
            invoke("read-joints", {"history":False})
            return invoke("play-motion", {"label":"startup-view-1"})

        receipt = {"done":True, "sent_ns":101}
        with (patch.object(dispatch, "alive", return_value=True), patch.object(dispatcher, "trace"),
              patch.object(dispatch, "drive", side_effect=dialog),
              patch.object(dispatch, "request_json", side_effect=[{"token":"search"}, {}, receipt]) as io):
            self.assertEqual(dispatcher.invoke("observe-initial-tools", dict(context, args={}, inputs={}), root=True),
                             receipt)
        self.assertEqual([call.args[2]["operation"] for call in io.call_args_list], ["open","feedback","play"])
        self.assertEqual(io.call_args.args[2]["token"], "search")
