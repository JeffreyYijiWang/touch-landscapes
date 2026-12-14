# Sensel Morph on Windows

The application includes a Windows COM-port pressure reader derived from your
[Sensel-Morph-Liberation fork](https://github.com/JeffreyYijiWang/Sensel-Morph-Liberation),
pinned to `486b2804ec51c7cab3da2f648e4f40588ac5f1e3`.
That fork has no published release executable. Its Python serial transport uses
POSIX `termios`, `tty`, and file descriptors; those parts have been replaced with
PySerial. Only the pressure decoder/interpolator was extracted. No OSC,
WebSocket, Syphon, MIDI, contact tracker, LEDs, macOS build, or Sensel SDK installer
is included. The upstream MIT license is in `vendor/sensel/LICENSE`.

## Preview pressure without the ArtFrame

1. Launch `dist/TactileAtlas/TactileAtlas.exe`; keep its whole folder together.
2. Leave the workstation in Simulator. Open **Morph pressure**, select the Morph's
   Windows COM port and click **Connect Morph pressure**. Close other applications
   holding that COM port first. The sensor must expose a USB serial number.
3. The map is the complete 185 × 105 force array. Display contrast is normalized
   for visibility; the numerical data is never normalized that way.
4. Put the stationary object on the supported active area, leave the probe clear,
   and click **Tare stationary object**. This is an explicit snapshot tare; wait
   for the reading to settle first. The nominal change in Newtons is shown.
5. **Save pressure measurement** exports the full floating-point gram-equivalent
   array, sum, tare, device identity, and timestamps as NPZ. In Simulator, real
   Morph pressure is preview-only and cannot control simulated motion.

## Measured force qualification

The reader obtains the firmware's force-unit shift register (`0xA1`), divides by
`2**shift`, applies the fork's recovered interpolation, then sums all sensels.
Nominal force is `(total_g - tare_g) * 0.00980665`.
The open decoder approximates the SDK interpolation; nominal units alone do not
establish force accuracy. The firmware's dynamic baseline (`0x57`) and frame
buffering (`0x22`) are disabled and read back before acquisition. Configuration
is restored on normal disconnect, with scanning left stopped. A power failure or
USB unplug can prevent restoration; reconnect before using another application.

Qualify using known loads at multiple positions, repeated loading/unloading,
30-second holds, and the actual support/protective layer. All supporting force
must pass through the active pad, with no contact on its rim/table. Determine a
gain, a conservative held-out error, and validated total and local sensing limits.
Use separate measurements to validate those numbers. Do not infer them from the
color map or from the advertised per-touch maximum.

**Load measured force qualification** accepts this structure (replace every
placeholder using measurements; this template deliberately cannot arm motion):

```json
{
  "schema": "atlas-morph-force-v1",
  "serial_number": "REPLACE_WITH_USB_SERIAL",
  "gain": 0,
  "max_force_n": 0,
  "max_sensel_g": 0,
  "validation_max_error_n": 0,
  "held_load_test_passed": false
}
```

`max_sensel_g` is the largest permitted individual expanded sensel reading,
including the object-only preload; it must stay below the experimentally
established saturation/nonlinear region. `max_force_n` covers additional pressing
force. The error must include held-load drift and spatial variation. This file
records operator-supplied qualification; software cannot verify that the physical
tests were performed. The app does not generate fabricated qualification values.

## Register XY and constrain Z

Use **ArtFrame + GelSight**, connect the machine, then connect Morph on a different
COM port. Machine reconnect closes Morph and clears its tare/registration.

**Home machine** remains the ArtFrame's physical homing command. Never use the
Morph rim as a mechanical stop. Establish homing with an unobstructed machine.
Set clearance to a measured machine Z above the complete object, and set a lower
Z floor that cannot crush the pad or fixture. Zero the untouched GelSight.

Mount the Morph with its active rectangle parallel to machine X/Y (90-degree
rotation is supported). Enter the left/right/bottom/top **active-area edges** in
machine millimeters, not the housing edges. Use the GelSight footprint center as
the tool's XY reference; account for any offset from the machine carriage. Verify
measurements and select the alignment checkbox, then **Register edges + set first
cell**. Dimensions must agree with device-reported active dimensions within 2 mm.
This is operator registration, not automatic pressure-edge detection. Arbitrary
rotation/skew is not supported; remount the pad parallel to the axes.

Every descent and XY destination checks the complete configured GelSight footprint
plus edge margin. A full scan checks every cell before beginning. Retraction can
still lift vertically from outside the pad. Grid spacing remains footprint width/
height minus the requested overlap. If the mount extends beyond that footprint,
increase the configured footprint or margin accordingly. Registration is session
only: register again after moving the pad, remounting the probe, or reconnecting.

At verified clearance, tare the stationary object and load the qualification.
Set target, tolerance and stop limit inside the qualified force range. Arm motion.
The normal image-force model is unnecessary when Morph is the selected feedback
source. Morph force and camera geometry each have a freshness check; the Morph
timeout is at most 0.5 seconds. A malformed packet, disconnected sensor, excess
force/local load, or load below tare prevents further monitored motion. Stop latches
feed hold. Three distinct settled camera/pressure observations are required for
capture, followed by vertical retraction. Capture includes the Morph pressure NPY,
tare, qualification, edges, and separate camera/pressure timestamps. Sensors are
not hardware-synchronized.

This is incremental position control using measured force feedback, not a force
servo inside the ArtFrame. Command delay, mechanics, and stopping distance still
need bench verification. Edges cannot establish Z home or surface height. The
software cannot guarantee a constant force or detect all mechanical collisions.

## Build and verification

Run `./build-windows.ps1` to build the Windows application. Tests use fragmented
serial packets and simulated pressure/motion; they require no hardware.
Physical USB acquisition, force accuracy, dynamic-baseline behavior on your
firmware, and loaded ArtFrame stopping have not been tested here.

Register references: [Sensel register map](https://github.com/sensel/sensel-api/blob/master/sensel-lib/src/sensel_register_map.h)
and [Sensel unit scaling and baseline implementation](https://github.com/sensel/sensel-api/blob/master/sensel-lib/src/sensel.c).
