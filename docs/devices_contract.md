# Device compatibility — contract (v1)

Goal: radarforge should work with *anyone's* radar. Each radar product or data
format gets an **adapter** in `radarforge/devices/` that turns its files/streams
into `radarforge.devices.Frame` objects (see the module docstring of
`radarforge/devices/__init__.py`, owned by main). Adapters self-register with
`@register_device`; `list_devices()`, `guess_device(path)` and
`open_recording(path, device=...)` find them. Studio will list them in its
"Open file" dialog.

## Every adapter must
1. Be written from **public documentation or open-source code** of the format.
   Put the URLs in `vendor_docs`. Read downloaded code; **do not execute** it.
   Never copy code from non-permissive sources; for MIT/BSD/Apache sources,
   re-implement and credit.
2. Set `kind` correctly (raw / rd / points / tracks / speed) and, when the
   device's configuration is known (from a config file, header or
   parameters), provide an radarforge `Waveform` so the pipeline can process raw
   data unchanged.
3. Convert to radarforge conventions: velocity **+ = receding**; coordinates are
   right-handed with **x to the RIGHT when looking along boresight, y along
   boresight, z up**; azimuth positive toward +x, elevation positive toward
   +z; metres, m/s, degrees. (Note ROS REP-103 and most vehicle datasets use
   x forward, y LEFT: x_radarforge = -y_theirs, y_radarforge = x_theirs.) Document
   the device's own convention and the conversion. Every adapter whose Doppler
   sign cannot be proven from documentation must accept **`doppler_sign=+1|-1`**
   (same name and meaning everywhere: multiplies the velocity after the
   documented conversion), so Studio can offer one control for all devices.
   Common `Frame.meta` keys: `meta["frame_number"]` and
   `meta["device_convention"]` (a short string stating the device's native
   sign/axes).
   **(v3) Map axes:** an rd map's `rd_axes["dims"]` names its axes from
   `"range"`, `"doppler"` and `"angle"`; values go under `rd_axes["range"]`
   (m), `rd_axes["velocity"]` (m/s, + receding) and `rd_axes["angle_deg"]`
   (degrees, + toward +x = right).
   **(v3) Non-SNR values:** when points/detections fill `snr_db` with
   something that is not a true signal-to-noise ratio in dB, every such frame
   sets `meta["snr_db_is"]` to a short string (`"rcs_dBsm"`,
   `"amplitude_dB"`, `"intensity"`, `"none (zeros)"`, ...). The key is absent
   when `snr_db` is a real SNR.
4. Ship tests in its own file (`tests/test_devices_<family>.py`) that build
   data **byte-for-byte from the documented format** (a writer/encoder in the
   test or adapter), decode it, and check values exactly; for raw/rd kinds
   also simulate a target with radarforge's simulator, encode it in the device's
   format, decode, run `RadarPipeline`, and check **range and velocity
   (Doppler vs truth)**.
5. Leave `hardware_verified = False` (nothing here is tested on real devices)
   and say so in the docstring, with what to check first on real hardware.
6. Optional dependencies (h5py, pyserial, ...) must be imported lazily inside
   functions so `import radarforge` never fails; tests that need them use
   `pytest.importorskip`.
7. First-principles docstrings for beginners; no references to any employer,
   or to its products.

## Ownership
| Owner | Files |
|---|---|
| main | `radarforge/devices/__init__.py`, this contract, `radarforge/aeris10.py` (AERIS-10 adapter wrapper may be added by main) |
| ti-engineer | `radarforge/devices/ti_mmwave.py`, `tests/test_devices_ti.py` |
| sensors-engineer | `radarforge/devices/acconeer.py`, `radarforge/devices/infineon.py`, `radarforge/devices/omnipresense.py`, `tests/test_devices_sensors.py` |
| sdr-engineer | `radarforge/devices/sigmf.py`, `radarforge/devices/adi_phaser.py`, `radarforge/devices/cw_audio.py`, `tests/test_devices_sdr.py` |
| datasets-engineer | `radarforge/devices/native.py`, `radarforge/devices/ros.py`, `radarforge/devices/datasets_auto.py`, `tests/test_devices_datasets.py` |
| compat-reviewer | `tests/test_review_devices.py`, `.team/compat_review_log.md` |
Existing team: core-engineer (registry/pipeline/bench), studio-engineer (Studio app), reviewer (core/studio/AERIS-10).

Do not edit files you do not own; message the owner. `python -m pytest -q tests`
must stay green.

## Changelog
- v1: initial contract.
- v3: rd_axes angle key `angle_deg`; mandatory `meta["snr_db_is"]` for non-SNR values (main, from compat-reviewer X-3).
- v2 (from compat-reviewer): explicit right-handed frame (x right, y boresight,
  z up; azimuth + toward +x), mandatory `doppler_sign` option name, common meta
  keys.
