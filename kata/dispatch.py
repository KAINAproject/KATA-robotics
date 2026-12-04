"""Task orchestration carries skill arguments and artifact references only."""
from .modules import call


class SkillDispatcher:
    def __call__(self, skill, profile, mode, output, stop, progress):
        if stop.is_set():
            raise InterruptedError("停止しました")
        progress(skill["name"])
        job = dict(run_id=output.parent.name, step=int(output.name.split("-")[-1]),
                   profile=profile.stem, mode=mode, operation=skill["operation"],
                   args=skill["args"], inputs=skill["inputs"])
        return call(skill["service"], "skill", job, timeout=None)

    def cancel(self, directory, mode):
        # The persistent marker is also observed across connection failures.
        try:
            call("robot-io", "cancel", {"run_id":directory.name, "mode":mode}, timeout=1)
        except RuntimeError:
            pass

    def finish(self, directory, mode, failed):
        if failed:
            (directory / "cancelled").touch()
        return call("robot-io", "cancel" if failed else "finish",
                    {"run_id":directory.name, "mode":mode}, timeout=5)
