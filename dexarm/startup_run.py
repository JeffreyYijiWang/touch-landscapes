"""Explicit one-shot launch workflow; normal app STOP and home checks remain active."""
import copy
from playback import validate_program


def home_and_play(app, document, port):
    document = copy.deepcopy(document)
    validate_program(document, app.demo)
    app.play_view.add_program(document, "Scheduled home and playback")
    app.tabs.select(app.play_view)
    app.port.set(port)
    app.path_clear.set(True)  # Caller must supply the explicit --path-clear flag.
    generation = app.generation
    phase = "connect"
    app.startup_pending = True
    app.sync()

    def tick():
        nonlocal phase
        if app.closing or app.generation != generation:
            app.startup_pending = False
            return
        if app.busy:
            app.sync()  # Keep STOP available as soon as USB connects.
            app.root.after(100, tick)
            return
        if phase == "connect":
            phase = "home"
            app.status.set("Connecting for the requested home-and-play run…")
            app.run(lambda: app.arm.connect(port), lambda _: None)
        elif not app.arm.connected:
            app.startup_pending = False
            app.sync()
            return
        elif phase == "home":
            phase = "confirm"
            app.status.set("Homing the arm and rail for the requested playback…")
            def home():
                app.arm.home_arm()
                if document["include_rail"]:
                    app.arm.home_rail()
            app.run(home, lambda _: None)
        elif phase == "confirm":
            if app.arm.rail_home_pending:
                app.status.set("Observe the rail at its right-hand home. Confirm physical rail home to prepare the route; Space / 0 will advance each position.")
            elif app.arm.motion_fault or not app.arm.arm_homed:
                app.startup_pending = False
                app.sync()
                return
            else:
                # Only this immutable recording runs, once; reconnect never retries.
                app.startup_pending = False
                app.play(document=document)
                return
        app.root.after(100, tick)

    app.root.after(100, tick)
