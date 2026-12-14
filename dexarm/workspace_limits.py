"""Offline endpoint fitting to Rotrics' published reach table.

The profile is the Rotary offset reported by this robot. This is an estimate of
firmware endpoint acceptance, not collision checking or a firmware replacement.
Z is clamped first; XY is the nearest point in the resulting annulus/rectangle.
"""
import copy
import json
import math
from pathlib import Path
import re

from dexarm import RobotError, validate_cartesian, parse_cartesian

PROFILE = "rotrics-published-rotary-109.5"
FRONT_OFFSET = 109.5
BASE_OFFSET = 12.5
TABLE = json.loads(Path(__file__).with_name("reach_table.json").read_text(encoding="utf-8-sig"))["rows"]


def radial_limits(z):
    if not -127 <= z <= 167:
        raise RobotError("Z must be between -127 and 167 mm.")
    # Reproduce the C++ truncation and integer division, including negative Z.
    index = (int(z + .5) + 127) // 2
    outer, inner, _ = TABLE[index]
    # Firmware uses 1 mm. Add 0.01 mm for G-code decimal rounding.
    return inner + FRONT_OFFSET + BASE_OFFSET + 1.01, outer + FRONT_OFFSET + BASE_OFFSET - 1.01


def fit_position(position):
    if (not isinstance(position, dict) or set(position) != set("xyz") or
            any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
                for v in position.values())):
        raise RobotError("Fitting requires finite numeric X/Y/Z coordinates.")
    x, y = position["x"], position["y"]
    z = round(max(-127., min(167., position["z"])), 3)
    inner, outer = radial_limits(z)
    candidates = [(max(-300., min(300., x)), max(100., min(400., y)))]
    # A closest point lies inside the rectangle, on a circle, or at an
    # intersection of those boundaries. Include both signs at intersections.
    radius = math.hypot(x, y)
    for r in (inner, outer):
        candidates.append((x / radius * r, y / radius * r) if radius else (0., r))
        for edge_x in (-300., 300.):
            if abs(edge_x) <= r:
                candidates.append((edge_x, math.sqrt(max(0., r*r-edge_x*edge_x))))
        for edge_y in (100., 400.):
            if edge_y <= r:
                edge_x = math.sqrt(max(0., r*r-edge_y*edge_y))
                candidates.extend(((edge_x, edge_y), (-edge_x, edge_y)))
    valid = [(a, b) for a, b in candidates if -300 <= a <= 300 and 100 <= b <= 400
             and inner-1e-7 <= math.hypot(a, b) <= outer+1e-7]
    if not valid:
        raise RobotError("No XY position fits the configured workspace at this height.")
    a, b = min(valid, key=lambda p: math.hypot(p[0]-x, p[1]-y))
    return validate_cartesian({"x": a, "y": b, "z": z})


def fit_program(document, simulated=False):
    from playback import validate_program
    validate_program(document, simulated, check_motion_limits=False)
    result = copy.deepcopy(document)
    changes = []
    for index, point in enumerate(result["points"], 1):
        before = dict(point["cartesian"])
        after = fit_position(before)
        point["cartesian"] = after
        old_rail = point.get("rail_mm")
        new_rail = max(0., min(1000., old_rail)) if old_rail is not None else None
        point["rail_mm"] = new_rail
        if old_rail != new_rail:
            point["original_rail_mm"] = point.get("original_rail_mm", old_rail)
        if before != after:
            point["original_cartesian"] = point.get("original_cartesian", before)
            # Encoder ticks describe the measured original, not the fitted pose.
            point.pop("encoders", None)
            point.pop("command", None)
            changes.append({"point": index, "before": before, "after": after})
        if old_rail != new_rail:
            changes.append({"point": index, "rail_before": old_rail, "rail_after": new_rail})
    result["range_fit"] = {"profile": PROFILE, "front_offset_mm": FRONT_OFFSET,
                           "changes": changes, "endpoint_estimate_only": True}
    result["range_fit"]["transitions_needing_waypoints"] = invalid_transitions(result["points"])
    validate_program(result, simulated)
    return result


def segment_within_limits(start, end):
    """Check the whole line against each constant-height table band analytically."""
    try:
        validate_cartesian(start)
        validate_cartesian(end)
    except RobotError:
        return False
    dx, dy, dz = (end[a]-start[a] for a in "xyz")
    cuts = [0., 1.]
    if dz:
        cuts.extend(t for n in range(-128, 170)
                    if 0 < (t := (n-.5-start["z"])/dz) < 1)
    cuts.sort()
    for t in cuts:
        lo, hi = radial_limits(start["z"] + t*dz)
        r = math.hypot(start["x"] + t*dx, start["y"] + t*dy)
        if not lo-.010001 <= r <= hi+.010001:
            return False
    squared_length = dx*dx + dy*dy
    for a, b in zip(cuts, cuts[1:]):
        lo, hi = radial_limits(start["z"] + (a+b)/2*dz)
        nearest = max(a, min(b, -(start["x"]*dx + start["y"]*dy)/squared_length)) if squared_length else a
        radii = [math.hypot(start["x"] + t*dx, start["y"] + t*dy) for t in (a, b, nearest)]
        if min(radii) < lo-.010001 or max(radii) > hi+.010001:
            return False
    return True


def invalid_transitions(points, start=None):
    problems = []
    for index, point in enumerate(points, 1):
        end = point["cartesian"]
        if start is not None and not segment_within_limits(start, end):
            problems.append(index)
        start = end
    return problems


def route_between(start, end):
    """Use a checked constant-radius corridor only when a direct line fails.

    300 mm is inside the published radial range at every supported height.
    Every candidate segment is still checked, including rectangle bounds. This
    deliberately fails rather than inventing a route for unsupported geometry.
    """
    if segment_within_limits(start, end):
        return []
    # The common 300 mm corridor intersects the app's Y >= 100 rectangle.
    # Clamp its anchor angle so valid edge points can enter that corridor.
    max_angle = math.acos(100.01/300)
    a, b = (max(-max_angle, min(max_angle, math.atan2(p["x"], p["y"]))) for p in (start, end))
    steps = max(1, math.ceil(abs(b-a)/math.radians(5)))
    candidates = []
    for i in range(steps+1):
        angle = a + (b-a)*i/steps
        candidates.append({"x": round(300*math.sin(angle), 3),
                           "y": round(300*math.cos(angle), 3), "z": start["z"]})
    candidates.append({**candidates[-1], "z": end["z"]})
    previous = start
    route = []
    for point in [*candidates, end]:
        if not segment_within_limits(previous, point):
            raise RobotError("Could not plan a checked route between these positions. Re-record this transition using move buttons.")
        if point != previous and point != end:
            route.append(point)
        previous = point
    return route


def plan_program(document, simulated=False, *, start=None, start_rail=None):
    """Fit original endpoints and insert explicit, reviewable transit points."""
    from playback import validate_program
    validate_program(document, simulated, check_motion_limits=False)
    source = copy.deepcopy(document)
    # Replanning a review copy must not accumulate previous transit points.
    source["points"] = [p for p in source["points"] if not p.get("transit_waypoint")]
    result = fit_program(source, simulated)
    planned = []
    start = validate_cartesian(start or {"x": 0., "y": 300., "z": 0.})
    origin = dict(start)
    rail = (0. if start_rail is None else start_rail) if result["include_rail"] else None
    added = 0
    for index, point in enumerate(result["points"], 1):
        for waypoint in route_between(start, point["cartesian"]):
            planned.append({"cartesian": waypoint, "rail_mm": rail,
                            "transit_waypoint": True, "before_recorded_point": index})
            added += 1
        planned.append({**point, "recorded_point": index})
        start, rail = point["cartesian"], point["rail_mm"]
    result["points"] = planned
    result["range_fit"].update(transitions_needing_waypoints=[], transit_waypoints=added,
                               planned_from_home=origin == {"x": 0., "y": 300., "z": 0.},
                               start_cartesian=origin, endpoint_estimate_only=False)
    validate_program(result, simulated)
    if invalid_transitions(planned, origin):
        raise RobotError("Route verification failed. No movement sent.")
    return result


def verify_fit_profile(arm, document, simulated=False):
    metadata = document["range_fit"]
    if not isinstance(metadata, dict) or metadata.get("profile") != PROFILE:
        raise RobotError("Unknown fitted workspace profile. Fit this recording again.")
    if not simulated:
        lines = arm.query("M503")
        offsets = [float(match.group(1)) for line in lines
                   if (match := re.search(r"FRONT_MODULE_OFFSET\s*([-+]?\d+(?:\.\d+)?)", line))]
        if not offsets or any(abs(value - FRONT_OFFSET) > .01 for value in offsets):
            raise RobotError("Fitted recording requires the reported Rotary offset of 109.5 mm. Tool settings do not match; no move sent.")
    start = dict(arm.position) if simulated else parse_cartesian(arm.query("M895"))
    problems = invalid_transitions(document["points"], start)
    if problems:
        raise RobotError(f"Fitted endpoints need intermediate waypoints: the straight move to position {problems[0]} in this run crosses the estimated workspace boundary. No move sent.")
