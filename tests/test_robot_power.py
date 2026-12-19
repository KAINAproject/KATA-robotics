from types import SimpleNamespace
import unittest

from kata.robot_power import PowerMonitor


def joint(name, voltage, *, flags=0, available=True, configured=True):
    return SimpleNamespace(name=name, supply_voltage=voltage, status=SimpleNamespace(value=flags),
                           available=available, configured=configured)


class RobotPowerTest(unittest.TestCase):
    def setUp(self):
        self.monitor = PowerMonitor(36, 11)

    def sample(self, now, arm=38, hand=11.5):
        self.monitor.update([joint("right_elbow", arm), joint("left_thumb_cm", hand)], now)
        return self.monitor.status(now)["state"]

    def test_short_dip_and_delayed_recovery_at_the_thresholds(self):
        self.assertEqual(self.sample(0, arm=36), "ok")
        self.assertEqual(self.sample(1), "ok")
        self.assertEqual(self.sample(2, hand=11), "ok")
        self.assertEqual(self.sample(3, hand=11), "ok")
        self.assertEqual(self.sample(4, hand=11), "low")
        self.assertIn("手の低電圧", self.monitor.status(4)["message"])
        self.assertEqual(self.sample(5, hand=11.25), "low")
        self.assertEqual(self.sample(6), "low")
        self.assertEqual(self.sample(7), "low")
        self.assertEqual(self.sample(8), "ok")

    def test_stale_feed_resets_pending_and_does_not_clear_confirmed_low_voltage(self):
        self.assertEqual(self.sample(0, arm=35), "ok")
        self.assertEqual(self.monitor.status(3)["state"], "unavailable")
        self.assertEqual(self.sample(3, arm=35), "ok")
        self.assertEqual(self.sample(4, arm=35), "ok")
        self.assertEqual(self.sample(5, arm=35), "low")
        self.monitor.disconnect()
        lost = self.monitor.status(6)
        self.assertEqual(lost["state"], "unavailable")
        self.assertIn("低電圧からの復帰", lost["message"])
        self.assertNotIn("minimum", lost)
        self.assertEqual(self.sample(7), "low")
        self.assertEqual(self.sample(8), "low")
        self.assertEqual(self.sample(9), "ok")

    def test_controller_voltage_fault_and_unavailable_diagnostics(self):
        self.monitor.update([joint("left_elbow", 38),
                             joint("right_elbow", 0, flags=0x04),
                             joint("left_thumb_cm", float("nan"), flags=0x08),
                             joint("right_thumb_cm", 0, configured=False)], 0)
        status = self.monitor.status(0)
        self.assertEqual(status["state"], "fault")
        self.assertEqual(status["minimum"], {"arms": {"joint": "left_elbow", "voltage_v": 38}})
        self.assertEqual((status["available_joints"], status["configured_joints"]), (1, 3))
        self.assertIn("left_thumb_cm", status["message"])
        self.monitor.update([joint("left_elbow", 38), joint("right_elbow", 0, flags=0x0c)], 1)
        self.assertEqual(self.monitor.status(1)["state"], "unavailable")

    def test_audio_requires_sustained_positive_arm_voltage(self):
        for t, volts, expected in [(0, 38, False), (1, 30, False), (2, 0, False),
                                   (3, 0, False), (4, 0, False), (5, 32, False),
                                   (6, 32, False), (7, 32.9, True), (8, 33, False),
                                   (9, 32, False), (10, 32, False), (11, 32, True)]:
            self.sample(t, arm=volts, hand=9)
            self.assertEqual(self.monitor.status(t)["arm_audio_low"], expected, t)
        self.assertFalse(self.monitor.status(12.1)["arm_audio_low"])
        self.monitor.disconnect()
        self.assertFalse(self.monitor.status(13).get("arm_audio_low"))
        self.sample(14, arm=32)
        self.assertFalse(self.monitor.status(14)["arm_audio_low"])


class DeviceMonitorTest(unittest.TestCase):
    def setUp(self):
        from kata.robot_power import DeviceMonitor
        self.devices = DeviceMonitor()
        self.power = PowerMonitor(36, 11)

    def feed(self, raw, now, lost=False):
        def row(name, **fields):
            return SimpleNamespace(name="kaina_master_node: "+name, level=0,
                                   values=[SimpleNamespace(key=k, value=v) for k,v in fields.items()])
        rows = [row("kainaBoardHealth", actuator_statuses=raw)]
        self.power.update([joint("right_elbow", 38)], now)
        rows.append(row("kainaEtherCAT", wkc_fault_active="true" if lost else "false",
                        actual_wkc="-1" if lost else "12"))
        self.devices.update(SimpleNamespace(status=rows), now, self.power)
        return self.devices.status(now)

    def test_joint_and_bitmask(self):
        for i in range(3):
            d = self.feed("right_fingers:right_thumb_mpa=64,left_arm:left_elbow=40", i)
        self.assertEqual(d["faults"][1]["label"], "右親指MPA")
        self.assertEqual(d["faults"][1]["reasons"], ["過負荷"])
        self.assertEqual(d["faults"][0]["reasons"], ["入力電圧異常", "電気系異常"])
        self.assertEqual(self.feed("none", 2), dict(fresh=True, faults=[]))

    def test_power_loss_discards_repeated_board_data(self):
        raw = "right_fingers:right_thumb_mpa=64"
        self.power.low.add("hands")
        self.assertFalse(self.feed(raw, 0)["faults"])
        self.assertFalse(self.feed(raw, 1)["faults"])
        self.assertTrue(self.feed(raw, 2)["faults"])
        self.assertEqual(self.feed(raw, 5, True), dict(fresh=False, faults=[]))
        self.assertFalse(self.power.low)
        self.assertFalse(self.feed(raw, 6)["faults"])
        self.assertFalse(self.feed(raw, 7)["faults"])
        self.assertTrue(self.feed(raw, 8)["faults"])
        self.assertEqual(self.devices.status(11), dict(fresh=False, faults=[]))

    def test_shutdown_burst_never_announces(self):
        for t in (0, .4, .8, 1.2, 1.6, 2, 3):
            status = self.feed("right_fingers:right_thumb_mpa=64", t, lost=t>=1.6)
            self.assertFalse(status["faults"])
        self.assertFalse(status["fresh"])
