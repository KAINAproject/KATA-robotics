"""Recovery always uses the saved failure and the operator-selected robot motion."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from kata.motion_diagnosis import VERSION, destination, joint_evidence, movement
from simulation.diagnosis import Diagnoses, observations, candidate_motions
from simulation.trials import Trials, gpu_slot, write_json


class DiagnosisTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = self.root / "20261206T000000.123456Z-right-cup-rgb"
        self.source.mkdir()
        self.summary = dict(target="right-cup", mask_source="rgb", offset_xy_m=[.03, -.01],
                            status="target_not_detected", predictions=0, step_limit=39,sim_seconds=2.6)
        write_json(self.source / "summary.json", self.summary)
        rows = [dict(phase="TARGET NOT DETECTED", visible_pixels=0,mask_pixels=0,time_s=2.4+i/10) for i in range(3)]
        (self.source/"steps.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.observed = observations(self.source,self.summary)
        self.diagnoses = Diagnoses(self.root)
        self.move = "wrist_pitch_minus15"
        self.option = dict(id=self.move,label=movement("right",self.move),why="手首の向きを変えて再観測")

    def saved(self,version):
        write_json(self.source/"qwen-diagnosis.json",dict(version=version,state="ready",model="Qwen",digest="digest",
                   probe={"available":True},observed=self.observed,options=[self.option]))

    def test_invalidate_old_environment_suggestions_and_no_automatic_retry(self):
        self.saved(2)
        self.assertEqual(self.diagnoses.request(self.source.name)["state"],"idle")
        for _ in range(2):
            self.diagnoses.request(self.source.name,enqueue=True)
        self.assertEqual(self.diagnoses.queue.qsize(),1)
        self.assertIsNone(Trials(self.root).status())
        with self.assertRaises(ValueError):
            self.diagnoses.selection(self.source.name,"align_view")

    def test_retry_inherits_scene_and_moves_only_selected_axis(self):
        self.saved(VERSION)
        selection = self.diagnoses.selection(self.source.name,self.move)
        with self.assertRaises(ValueError):
            self.diagnoses.selection(self.source.name,"aligned_visible")
        with patch("simulation.trials.subprocess.run") as docker:
            docker.return_value = subprocess.CompletedProcess([],0)
            trial = Trials(self.root).start(dict(request_id=str(uuid4()), dx_cm=100, target="kettle",
                    mask="sim", view_rotation_deg=[1,2,3], corrections=[]), recommendation=selection)
            args = docker.call_args.args[0]
            self.assertNotIn("--view-rotation-deg",args)
            self.assertEqual(trial["target"],"right-cup")
            self.assertEqual((trial["dx_cm"],trial["dy_cm"],trial["mask"],trial["steps"]),(3,-1,"rgb",39))
            self.assertEqual(json.loads(args[args.index("--corrections")+1]),[dict(at_s=2.6,move=self.move)])
        for side,index in (("right",5),("left",24)):
            angles = [0.1]*38
            goal = destination(angles,side,self.move)
            self.assertEqual([i for i in range(38) if goal[i]!=angles[i]],[index])
        self.assertEqual(json.loads((self.source/"summary.json").read_bytes()),self.summary)

    def test_tracking_uses_motion_over_the_window_not_only_endpoints(self):
        q=[0.]*38
        goal=destination(q,"right",self.move)
        rows=[dict(time_s=i/10,measured=q,command=v) for i,v in enumerate((q,goal,q))]
        stats=joint_evidence(rows,"right")
        self.assertEqual(stats["command_span_deg"][5],15.)
        self.assertEqual(stats["measured_span_deg"][5],0.)
        self.assertEqual(stats["peak_tracking_error_deg"][5],15.)

    def test_step_limit_and_operator_stop(self):
        write_json(self.source/"summary.json",dict(self.summary,status="step_limit"))
        self.assertEqual(self.diagnoses.request(self.source.name)["state"],"idle")
        write_json(self.source/"summary.json",dict(self.summary,status="stopped"))
        with self.assertRaises(ValueError):
            self.diagnoses.request(self.source.name,enqueue=True)

    def test_stagnant_predictions_include_motion_and_remaining_distance(self):
        rows=[dict(phase="AI REFINEMENT",time_s=i/10,visible_pixels=5,mask_pixels=5,mask_iou=1,
                   palm_xyz_m=[.01*i,0,0],distance_to_taught_grasp_m=.09-.01*i,
                   prediction_local=[[.00066,0,0,0,0,0]]) for i in range(2)]
        (self.source/"steps.jsonl").write_text("\n".join(map(json.dumps,rows)))
        stats=observations(self.source,dict(self.summary,predictions=2,final_distance_m=.08))["refinement"]
        self.assertEqual((stats["last_step_mm"],stats["measured_palm_displacement_mm"],stats["grasp_distance_final_mm"]),
                         (.66,10,80))

    def test_visible_stalled_target_keeps_only_measured_progress(self):
        def trial(move, pixels, mm):
            return dict(id=move, rgb_mask_px=pixels, grasp_distance_mm=mm, measured_delta_deg=14.)
        probe=dict(available=True,before=dict(rgb_mask_px=100,grasp_distance_mm=82.1),
                   candidates=[trial("elbow_minus15",0,110.1),trial("shoulder_roll_minus15",0,55.1),
                               trial("forearm_plus15",80,80.6)])
        choices=candidate_motions("step_limit","right",probe)
        self.assertEqual([c["id"] for c in choices],["forearm_plus15"])
        self.assertEqual(choices[0]["distance_reduced_mm"],1.5)

    def test_shared_gpu_lock(self):
        slot=self.root/".gpu-slot"
        with gpu_slot(slot):
            fd=os.open(slot,os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
