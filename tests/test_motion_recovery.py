"""Motion recovery binds multimodal evidence and an explicit selection to one failed run."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

from kata.motion_diagnosis import VERSION
from kata.modules import write
from kata.recovery_evidence import collect
from kata.tasks import Conflict, TaskRunner


class ExecutorMotionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.id=str(uuid4())
        self.source=self.root/self.id
        step=self.source/"step-1"
        step.mkdir(parents=True)
        (self.source/"profiles").mkdir()
        library=Path(__file__).resolve().parents[1]/"library"
        self.profile=json.loads((library/"profiles/sadocomplete.json").read_text())
        write(self.source/"profiles/sadocomplete.json",self.profile)
        write(step/"request.json",dict(profile="sadocomplete"))
        self.state=dict(state="error",mode="live",task="sadocomplete",action="start",run_id=self.id,
            step=1,skill="grasp-right-cup-dp",error={"code":"target_not_detected"},message="茶碗を未検出",
            failure_monotonic_ns=2_000_000_000)
        write(self.source/"state.json",self.state)
        write(self.root/"latest.json",{"run_id":self.id})
        q=[.1]*38
        (self.source/"robot-io.jsonl").write_text("\n".join(json.dumps(dict(monotonic_ns=str(s),phase="hold",
            command=q,measured=q)) for s in [1_800_000_000,1_900_000_000,2_000_000_000])+"\n")
        write(step/"motion-frames.json",[dict(stamp_ns="1900000000",side="right",measured=q,grasp=True)])
        (step/"motion-0.jpg").write_bytes(b"image")
        self.calls=[]
        self.runner=TaskRunner(library,self.root,"live",self.skill)
        self.addCleanup(self.runner.close)

    def skill(self,skill,profile,mode,out,stop,progress):
        self.calls.append(skill)
        return dict(label="右の手首",commanded_delta_deg=15,measured_delta_deg=14.9,outputs={})

    def test_auto_recovery_is_on_at_live_startup_and_switchable_during_a_run(self):
        self.assertTrue(self.runner.status()["auto_recovery"])
        self.runner.current["state"] = "running"
        switch = self.source / "auto-recovery.json"
        for enabled in (False, True):
            self.runner.set_auto_recovery(enabled)
            self.assertIs(self.runner.status()["auto_recovery"], enabled)
            self.assertIs(json.loads(switch.read_text()), enabled)
        with self.assertRaises(ValueError):
            self.runner.set_auto_recovery("false")
        self.assertEqual(self.calls, [])

    def test_matching_robot_clocks_and_missing_frames(self):
        evidence,images,choices=collect(self.source,self.state)
        self.assertEqual(len(images),1)
        self.assertTrue(choices)
        self.assertEqual(evidence["images"][0]["journal_offset_ms"],0)
        self.assertEqual(evidence["images"][0]["measured_deg"],evidence["images"][0]["command_deg"])
        (self.source/"step-1/motion-0.jpg").unlink()
        self.assertEqual(collect(self.source,self.state)[2],[])

    def test_generic_camera_uses_feedback_acquisition_time(self):
        q=[.2]*38
        path=self.source/"step-1/motion-frames.json"
        write(path,[dict(stamp_ns="1900000000",side="right",grasp=False)])
        info,_,choices=collect(self.source,self.state)
        self.assertIsNone(info["images"][0]["measured_deg"])
        self.assertFalse(choices)
        write(self.source/"motion-feedback.json", [[1_894_000_000,q]])
        info,_,choices=collect(self.source,self.state)
        self.assertEqual(info["images"][0]["feedback_offset_ms"],-6)
        self.assertTrue(choices)
        write(self.source/"motion-feedback.json", [[1_800_000_000,q]])
        self.assertFalse(collect(self.source,self.state)[2])

    def test_recorded_clocks_and_operator_errors(self):
        evidence,_,_=collect(self.source,dict(self.state,mode="recorded"))
        self.assertIsNone(evidence["images"][0]["command_deg"])
        with self.assertRaises(Conflict):
            self.runner.recover(str(uuid4()),"wrist_pitch_plus15",str(uuid4()))
        with self.assertRaises(ValueError):
            self.runner.recover(self.id,"align_view",str(uuid4()))

    def test_error_diagnosis_sends_no_motion_until_selected(self):
        move="wrist_pitch_plus15"
        result=dict(version=VERSION,state="ready",run_id=self.id,side="right",model="Qwen",cause="原因",
                    uncertainty="未確定",options=[dict(id=move,label="右手首ピッチ",why="比較")])
        def diagnose(directory,state):
            write(directory/"motion-diagnosis.json",result)
            return result
        self.runner.diagnoser=diagnose
        self.runner.diagnose(self.id)
        for _ in range(80):
            if self.runner.status()["run"].get("diagnosis",{}).get("state")=="ready":
                break
            time.sleep(.01)
        self.assertFalse(self.calls)
        token=str(uuid4())
        self.runner.recover(self.id,move,token)
        for _ in range(80):
            if self.runner.status()["run"]["state"]=="complete":
                break
            time.sleep(.01)
        self.assertEqual(self.runner.recover(self.id,move,token)["state"],"complete")
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0]["id"],"correct-robot-motion")
        self.assertEqual(self.runner.status()["run"]["correction_result"]["measured_deg"],14.9)
        with self.assertRaises(Conflict):
            self.runner.recover(self.id,move,str(uuid4()))
