"""Validate a whole recording before dispatching any movement.

Saved command strings are display-only. Playback builds bounded commands from
validated numbers and moves the arm, then rail, waiting after each operation.
"""
import math

from dexarm import RobotError, validate_cartesian


def validate_program(document, simulated=False, *, check_motion_limits=True):
    if not isinstance(document, dict) or document.get("device") != "Rotrics DexArm":
        raise RobotError("This is not a DexArm recording.")
    if document.get("schema_version") != 2:
        raise RobotError("Older encoder-only recordings cannot replay here. Record new Cartesian positions.")
    if type(document.get("simulated")) is not bool or document["simulated"] != simulated:
        raise RobotError("Demo recordings and real robot recordings cannot be mixed.")
    include_rail = document.get("include_rail")
    if type(include_rail) is not bool or document.get("cartesian_units") != "mm":
        raise RobotError("Recording units or rail mode are missing.")
    if include_rail and document.get("rail_reference") != "homed_zero_mm":
        raise RobotError("Rail positions must be measured from a confirmed home.")
    if document.get("playback_order") != "arm_then_rail":
        raise RobotError("Unsupported playback order.")
    points = document.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= 1000:
        raise RobotError("A program must contain 1–1000 positions.")
    validated = []
    for index, point in enumerate(points, 1):
        if not isinstance(point, dict):
            raise RobotError(f"Position {index} is invalid.")
        position = point.get("cartesian")
        if (not isinstance(position, dict) or set(position) != set("xyz") or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in position.values())):
            raise RobotError(f"Position {index} must contain finite numeric X/Y/Z coordinates.")
        if check_motion_limits:
            position = validate_cartesian(position)
        rail = point.get("rail_mm")
        if include_rail:
            if (isinstance(rail, bool) or not isinstance(rail, (int, float)) or not math.isfinite(rail)
                    or (check_motion_limits and not 0 <= rail <= 1000)):
                raise RobotError(f"Position {index} has an invalid rail coordinate.")
        elif rail is not None:
            raise RobotError("An arm-only recording contains a rail movement.")
        validated.append({"cartesian": position, "rail_mm": rail})
    return validated


def replay(arm, document, simulated=False, progress=None):
    points = validate_program(document, simulated)
    if document.get("range_fit"):
        from workspace_limits import verify_fit_profile
        verify_fit_profile(arm, document, simulated)
    arm.prepare_recording(document["include_rail"])
    for index, point in enumerate(points, 1):
        try:
            arm.require_motion_ready()
            arm.move_arm(point["cartesian"], feedrate=600)
            if point["rail_mm"] is not None:
                arm.move_rail_to(point["rail_mm"], feedrate=600)
        except RobotError as error:
            raise RobotError(f"Playback stopped at position {index} in this run, target {point['cartesian']}: {error}") from error
        if progress:
            progress(index, len(points))
    return len(points)
