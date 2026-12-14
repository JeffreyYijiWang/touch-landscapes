"""One explicit advance runs the transit route to one recorded target."""
import copy
from dexarm import RobotError, parse_cartesian
from playback import validate_program, replay
from workspace_limits import plan_program, verify_fit_profile


class StepPlayback:
    def __init__(self, arm, document, simulated=False):
        validate_program(document, simulated, check_motion_limits=False)
        arm.prepare_recording(document["include_rail"])
        start = dict(arm.position) if simulated else parse_cartesian(arm.query("M895"))
        self.document = plan_program(document, simulated, start=start, start_rail=arm.rail_position)
        verify_fit_profile(arm, self.document, simulated)
        self.arm, self.simulated = arm, simulated
        self.groups = []
        group = []
        for point in self.document["points"]:
            group.append(point)
            if not point.get("transit_waypoint"):
                self.groups.append(group)
                group = []
        if group or not self.groups:
            raise RobotError("Recording must end at a recorded target, not a transit waypoint.")
        self.completed = 0
        self.last_point = None

    @property
    def total(self):
        return len(self.groups)

    def advance(self):
        if self.completed >= self.total:
            raise RobotError("All recorded positions are complete.")
        group = self.groups[self.completed]
        document = {**self.document, "points": copy.deepcopy(group)}
        replay(self.arm, document, self.simulated)
        self.completed += 1
        self.last_point = copy.deepcopy(group[-1])
        return self.completed, self.total
