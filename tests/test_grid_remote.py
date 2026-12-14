import pytest

from tactile_atlas.grid_remote import CELLS, GridMotion
from tactile_atlas.motion import SimMachine, Stopped


def test_manual_grid_has_real_sensors_and_no_motion_or_auto_capture():
    from types import SimpleNamespace
    from tactile_atlas.grid_remote import ManualGridMachine, Remote
    from tactile_atlas.grid_views import simulated_sensor_source
    machine = ManualGridMachine()
    assert not simulated_sensor_source(machine)
    assert simulated_sensor_source(SimMachine())
    assert not simulated_sensor_source(None)
    messages = []
    app = SimpleNamespace(motion=GridMotion(machine),saving_capture=False,plan=[],manual_route=None,
                          cancel_capture=lambda _:None,report=messages.append,update_position=lambda:None)
    Remote.manual_action(app,'run')
    assert machine.position == (5,7,60)
    Remote.manual_action(app,'+')
    assert machine.position == (15,7,60)
    Remote.manual_action(app,'3')
    assert machine.position == (15,7,55)
    Remote.manual_action(app,'6')
    assert machine.position == (15,7,55)  # edge stays valid
    Remote.manual_action(app,'0')
    assert app.manual_route is None
    Remote.manual_action(app,'4')
    assert machine.position == (15,21,55)
    assert machine.commands == []  # selection never invokes the motion backend
    app.saving_capture = True
    Remote.manual_action(app,'8')
    assert machine.position == (15,21,55)


def test_sensor_refresh_reports_pending_release_without_opening_a_second_reader():
    from types import SimpleNamespace
    from tactile_atlas.grid_views import SensorWindow
    messages = []
    def blocked_release():
        raise RuntimeError('Camera is still releasing the device')
    sensor = SimpleNamespace(stop_devices=blocked_release,report=messages.append)
    SensorWindow.refresh_devices(sensor)
    assert messages == ['Camera is still releasing the device • wait a moment, then Refresh sensors again']


def test_full_route_after_low_z_and_manual_directions():
    machine = SimMachine()
    machine.ready = True
    machine.position = (5., 7., 55.)
    motion = GridMotion(machine)
    visited = []
    motion.run('run', lambda cell, *_: visited.append(cell))
    assert len(set(visited)) == len(visited) == 176
    assert visited[:12] == [(i,0) for i in range(11)] + [(10,1)]
    assert machine.commands[0] == (5.,7.,60.)
    assert machine.commands[1:] == [(*CELLS[cell], 60.) for cell in visited]
    machine.position = (5.,7.,60.)
    for key, expected in [('8',(15,7,60)), ('4',(15,21,60)), ('3',(15,21,55)),
                          ('2',(5,21,60)), ('6',(5,7,60)), ('3',(5,7,55)),
                          ('9',(5,7,60)), ('9',(5,7,60)), ('6',(5,7,60))]:
        motion.run(key,lambda *_: None)
        assert machine.position == expected


def test_stop_between_cells_prevents_next_move():
    machine = SimMachine()
    machine.ready = True
    motion = GridMotion(machine)
    with pytest.raises(Stopped):
        motion.run('run',lambda *_: motion.halt())
    assert len(machine.commands) == 2  # lift and first cell


def test_snap_from_partial_z_and_edge_rejections_leave_remote_usable():
    machine = SimMachine()
    machine.ready = True
    machine.position = (8, 9, 52)
    motion = GridMotion(machine)
    motion.halt()
    motion.confirm_stop()
    motion.stopped.clear()
    motion.run('5', lambda *_: None)
    assert machine.commands == [(8,9,60), (5,7,60)]
    for key in ('6','2','9'):
        motion.run(key, lambda *_: None)
    assert len(machine.commands) == 2
    motion.run('8',lambda *_: None)
    assert machine.position == (15,7,60)


def test_hardware_jog_cancel_then_snap_uses_new_controller_coordinates():
    class Controller:
        simulated = False
        position = (5,7,60)
        pending = False
        def query_status(self, guard=lambda: None):
            guard()
            return ('Jog' if self.pending else 'Idle'), self.position
        def command(self, command, guard, target, timeout):
            commands.append(command)
            if len(commands) == 1:
                self.pending = True
                self.position = (5,7,58.7)
                motion.halt()
                guard()
            self.position = target
        def write(self, data):
            assert data == b'\x85'
            self.pending = False
    commands = []
    machine = Controller()
    motion = GridMotion(machine)
    with pytest.raises(Stopped):
        motion.run('3', lambda *_: None)
    motion.confirm_stop()
    motion.stopped.clear()
    motion.run('5', lambda *_: None)
    assert commands == ['$J=G21 G90 G53 X5.0000 Y7.0000 Z55.0000 F60.000',
                        '$J=G21 G90 G53 X5.0000 Y7.0000 Z60.0000 F60.000']
