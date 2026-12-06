import unittest
from unittest.mock import patch
from uuid import UUID

from kata.live_control import API, operate


class LiveControlTest(unittest.TestCase):
    @patch("kata.live_control.request_json")
    def test_recorded_executor_only_allows_status(self, request):
        request.return_value = {"mode": "recorded", "run": {"state": "idle"}}
        self.assertEqual(operate("status", "sadocomplete"), request.return_value)
        for action in ("start", "home", "stop"):
            with self.subTest(action=action):
                request.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "make live"):
                    operate(action, "sadocomplete")
                request.assert_called_once_with("GET", f"{API}/status")

    @patch("kata.live_control.request_json")
    def test_start_and_home_use_the_selected_task_and_return_the_run_id(self, request):
        ids = []
        for action, task in (("start", "sadocomplete"), ("home", "sadocupyakan-v2")):
            def api(method, url, body=None):
                if method == "GET":
                    return {"mode": "live", "run": {"state": "idle"}}
                self.assertEqual((method, url, body["task"]), ("POST", f"{API}/{action}", task))
                self.assertEqual(UUID(body["request_id"]).version, 4)
                ids.append(body["request_id"])
                return {"run_id": ids[-1], "task": task, "action": action, "state": "running"}
            request.side_effect = api
            run = operate(action, task)["run"]
            self.assertEqual((run["run_id"], run["task"]), (ids[-1], task))
        self.assertNotEqual(*ids)

    @patch("kata.live_control.request_json")
    def test_stop_addresses_the_observed_run_and_leaves_inactive_states_alone(self, request):
        run = {"state": "running", "run_id": "a2f930d4-daa4-492c-8786-db26070dcc0a", "task": "other"}
        request.side_effect = [{"mode": "live", "run": run}, dict(run, state="stopping")]
        self.assertEqual(operate("stop", "sadocomplete")["run"]["state"], "stopping")
        request.assert_called_with("POST", f"{API}/stop", {"run_id": run["run_id"]})
        for state in ("idle", "stopping", "complete", "stopped", "error", "interrupted"):
            with self.subTest(state=state):
                request.reset_mock()
                request.side_effect = None
                request.return_value = {"mode": "live", "run": {"state": state}}
                self.assertEqual(operate("stop", "sadocomplete")["run"]["state"], state)
                request.assert_called_once_with("GET", f"{API}/status")
