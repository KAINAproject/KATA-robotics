"""Exercise the concurrent dependencies used during a live wrist correction."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Thread
import unittest

from kata.detection import TargetNotDetected
from kata.modules import error_detail
from kata.skill_dialog import SkillDialogs, drive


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
                sample = job.ask("observe-wrist-history", after_ns=47)
                observed.set()
                return {"observation":sample, "receipt":motion.result()}

        def invoke(name, args):
            if name == "play-motion":
                playing.set()
                self.assertTrue(observed.wait(2))
                return {"sent_ns":50}
            self.assertEqual((name, args), ("observe-wrist-history", {"after_ns":47}))
            return {"stamp_ns":48}

        self.assertEqual(self.run_skill(skill, invoke), {"observation":{"stamp_ns":48}, "receipt":{"sent_ns":50}})

    def test_missing_target_round_trip_preserves_source_and_attempts(self):
        def missing(name, args):
            raise TargetNotDetected("D435", 3)

        with self.assertRaises(TargetNotDetected) as caught:
            self.run_skill(lambda job: job.ask("observe-anchor"), missing)
        self.assertEqual((caught.exception.source, caught.exception.attempts), ("D435", 3))
