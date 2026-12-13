"""Compatibility with AERIS-10 (PLFM_RADAR).

AERIS-10's code is not executed here. These tests re-implement, from reading its
source, how its FPGA builds a frame (radar_scene.generate_doppler_frame and
fpga_model.DopplerProcessor) and how usb_data_interface.v packs it, then check
that radarforge reads it back with the right range and velocity.
"""

import math
import struct

import numpy as np
import pytest

from radarforge import aeris10 as ae

LAM = ae.C / ae.FC


def aeris_frame(targets, noise=2.0, seed=0):  # noise: std per I/Q component per chirp (signal 1000)
    """Frame as the AERIS-10 FPGA would emit it. targets: (range_m, v_aeris) with + = approaching."""
    rng = np.random.default_rng(seed)
    chirps = np.zeros((32, 64), complex)
    for r, v in targets:
        fd = 2 * v * ae.FC / ae.C  # approaching -> positive Doppler (radar_scene.Target.doppler_hz)
        rb = round(2 * r / ae.C * ae.FS_DDC * 64 / 1024)
        for c in range(32):  # staggered PRF: 16 chirps at 167 us, then 16 at 175 us
            t = c * ae.PRI_LONG if c < 16 else 16 * ae.PRI_LONG + (c - 16) * ae.PRI_SHORT
            chirps[c, rb] += 1000 * np.exp(2j * np.pi * fd * t)
    chirps += noise * (rng.standard_normal(chirps.shape) + 1j * rng.standard_normal(chirps.shape))
    w = np.hamming(16)
    d = np.zeros((64, 32), complex)
    for sf in range(2):  # per sub-frame 16-pt Hamming + unshifted FFT, packed {sub_frame, bin}
        d[:, sf * 16:(sf + 1) * 16] = np.fft.fft(chirps[sf * 16:(sf + 1) * 16] * w[:, None], axis=0).T
    d = np.round(d / 8)
    det = np.zeros((64, 32), bool)
    for r, v in targets:  # a CFAR flags each target's peak bin in both sub-frames
        rb = round(2 * r / ae.C * ae.FS_DDC * 64 / 1024)
        fd = 2 * v * ae.FC / ae.C
        for sf, pri in ((0, ae.PRI_LONG), (1, ae.PRI_SHORT)):
            det[rb, sf * 16 + int(round(fd * 16 * pri)) % 16] = True
    return ae.Aeris10Frame(d, np.zeros_like(d), det)


def test_packet_bytes_match_aeris_layout():
    # usb_data_interface.v: AA | range_q BE | range_i BE | dop_re BE | dop_im BE | {frame_start,..,det} | 55
    pkt = ae.build_packet(range_i=-2, range_q=258, dop_re=-32768, dop_im=1, detection=True, frame_start=True)
    assert pkt == bytes([0xAA, 0x01, 0x02, 0xFF, 0xFE, 0x80, 0x00, 0x00, 0x01, 0x81, 0x55])


def test_constants_from_source():
    assert ae.RANGE_BIN_M == pytest.approx(23.98, abs=0.01)  # c/(2*100 MHz) * 16
    wf = ae.aeris10_waveform()
    assert wf.range_resolution == pytest.approx(7.49, abs=0.01)  # c / (2 * 20 MHz)
    assert wf.min_range == pytest.approx(4497, abs=1)  # 30 us long chirp blinds a monostatic receiver to 4.5 km
    assert ae.aeris10_waveform(blank_during_tx=False).min_range == 0
    assert wf.max_velocity == pytest.approx(LAM / (4 * ae.PRI_LONG))  # ~42.7 m/s per sub-frame


@pytest.mark.parametrize("r,v", [(500, 12.0), (900, -20.0), (1200, 0.0), (300, 61.0), (700, -75.0)])
def test_range_and_velocity_recovered_incl_staggered_unwrap(r, v):
    frame = next(ae.parse_stream(ae.build_stream(aeris_frame([(r, v)]))))
    (d,) = ae.detections(frame)
    rb = round(2 * r / ae.C * ae.FS_DDC * 64 / 1024)  # this test model rounds like the cosim generator
    assert d.range == pytest.approx(ae.range_axis(centre=False)[rb] + 7.5 * 1.5, abs=0.1)
    assert d.range == pytest.approx(r, abs=ae.RANGE_BIN_M)
    assert d.velocity == pytest.approx(-v, abs=1.0)  # radarforge sign: + = receding; Doppler vs truth


def test_parser_resyncs_midframe_status_and_garbage():
    f = aeris_frame([(500, 12.0)])
    s = ae.build_stream(f)
    status = bytes([0xBB]) + bytes(24) + bytes([0x55])
    junk = bytes([0x00, 0xAA, 0x13, 0x55, 0x7F])  # a false header must be skipped
    data = s[11 * 700:] + status + junk + s + s
    frames = list(ae.parse_stream([data[i:i + 4096] for i in range(0, len(data), 4096)]))  # chunked like USB reads
    assert [fr.complete for fr in frames] == [True, True]  # partial leading frame is dropped
    assert all(np.array_equal(fr.doppler, f.doppler) for fr in frames)
    assert len(frames[0].status) == 1


def test_radarforge_layout_and_gui_offset():
    f = aeris_frame([(1200, 0.0)])
    power, rax, vax = f.to_radarforge_power(0)
    assert power.shape == (16, 64) and np.all(np.diff(vax) > 0)
    k = int(np.argmax(np.abs(f.doppler[50])))
    assert k in (0, 16)  # a stationary target sits in bin 0 of a sub-frame (unshifted FFT)
    assert abs(ae.gui_velocity(0)) > 80  # the v7 GUI's (bin - 16) mapping reads it as ~ -85 m/s


def test_two_targets_same_range_different_speed():
    frame = aeris_frame([(700, 10.0), (700, -30.0)])
    got = sorted(d.velocity for d in ae.detections(frame))
    assert np.allclose(got, [-10.0, 30.0], atol=1.0)


def test_doppler_sign_option_and_quality():
    frame = aeris_frame([(500, 12.0)])
    (d, rms), = ae.detections(frame, with_quality=True)
    assert rms < 0.5
    (flipped,) = ae.detections(frame, doppler_sign=-1)
    assert flipped.velocity == pytest.approx(-d.velocity, abs=0.05)


def test_build_stream_saturates_like_fpga():
    f = aeris_frame([(500, 12.0)])
    f.doppler[3, 3] = 40000 - 50000j
    back = next(ae.parse_stream(ae.build_stream(f)))
    assert back.doppler[3, 3] == 32767 - 32768j


def test_practical_unambiguous_speed():
    assert 700 < ae.max_unambiguous_speed(0.1) < 1000  # exact LCM would claim ~5300 m/s
    assert ae.max_unambiguous_speed(0.3) < ae.max_unambiguous_speed(0.1)


def test_velocity_near_detection_limit():
    """Moderate SNR (noise std 500 vs signal 1000 per chirp, ~15 dB after the FFT): the
    strongest-pair rule must stay reliable and noise peaks must not add ghosts."""
    correct = n_det = n = 0
    for seed in range(3):
        for v in np.arange(-150, 150.1, 3.3):
            dets = ae.detections(aeris_frame([(800, float(v))], noise=500, seed=seed))
            n += 1
            n_det += len(dets)
            correct += any(abs(d.velocity + v) < 1.5 for d in dets)
    assert correct / n >= 0.90
    assert n_det / n <= 1.2


# --------------------------------------------------------------------------
# X-3: auto-detection sniffs content, so shared extensions pick the right adapter
# --------------------------------------------------------------------------
# .bin and .h5 are used by many radars. The extension alone cannot say which
# radar wrote a file, so aeris10 claims one only if its bytes look like AERIS-10:
# 11-byte 0xAA...0x55 packets back to back (.bin) or the GUI's dataset names (.h5).

from radarforge.devices import get_device, guess_device  # noqa: E402


def _capture_bytes(n_frames=1):
    return b"".join(ae.build_stream(aeris_frame([(800, 20.0)], seed=k)) for k in range(n_frames))


def test_sniff_aeris10_bin_alone(tmp_path):
    p = tmp_path / "capture.bin"
    p.write_bytes(_capture_bytes())
    assert guess_device(p) == ["aeris10"]
    # a capture that starts mid-packet, with a status packet, is still recognised
    status = bytes([ae.STATUS_HEADER]) + bytes(24) + bytes([ae.FOOTER])
    q = tmp_path / "late_start.bin"
    q.write_bytes(_capture_bytes()[5:200] + status + _capture_bytes())
    assert guess_device(q) == ["aeris10"]


def test_sniff_ti_adc_data_bin_is_not_aeris10(tmp_path):
    """TI DCA1000 adc_data.bin is int16 I/Q. Even ADC words full of 0xAA/0x55 bytes do not
    form 16 framed packets in a row, so only ti-dca1000 is suggested."""
    rng = np.random.default_rng(0)
    words = rng.integers(-2000, 2000, 4096).astype("<i2")
    words[::5] = 0x55AA  # little-endian bytes AA 55 sprinkled through the stream
    p = tmp_path / "adc_data.bin"
    p.write_bytes(words.tobytes())
    assert guess_device(p) == ["ti-dca1000"]
    assert not ae.looks_like_capture(p)


def test_sniff_aeris10_named_adc_data_still_detected(tmp_path):
    """Content wins over a misleading name: an AERIS-10 stream saved as adc_data.bin."""
    p = tmp_path / "adc_data.bin"
    p.write_bytes(_capture_bytes())
    assert "aeris10" in guess_device(p)


def test_sniff_vod_bin_is_not_aeris10(tmp_path):
    d = tmp_path / "radar" / "training" / "velodyne"
    d.mkdir(parents=True)
    rows = np.random.default_rng(1).normal(size=(200, 7)).astype("<f4")
    (d / "00000.bin").write_bytes(rows.tobytes())
    assert guess_device(d / "00000.bin") == ["vod_radar"]


def test_sniff_infineon_fifo_bin_is_not_aeris10(tmp_path):
    p = tmp_path / "rec.raw.bin"
    p.write_bytes(np.random.default_rng(2).integers(0, 4096, 6000).astype("<u2").tobytes())
    assert guess_device(p) == ["infineon-bgt60-fifo"]


def test_sniff_empty_and_random_bin(tmp_path):
    (tmp_path / "empty.bin").write_bytes(b"")
    (tmp_path / "noise.bin").write_bytes(np.random.default_rng(3).bytes(1 << 16))
    assert "aeris10" not in guess_device(tmp_path / "empty.bin")
    assert "aeris10" not in guess_device(tmp_path / "noise.bin")


def _aeris_h5(path, h5py):
    f0 = aeris_frame([(800, 20.0)])
    with h5py.File(path, "w") as f:
        g = f.create_group("frames").create_group("frame_000000")
        g.create_dataset("range_doppler_i", data=f0.doppler.real)
        g.create_dataset("range_doppler_q", data=f0.doppler.imag)
        g.create_dataset("detections", data=f0.detections.astype(np.uint8))
        g.attrs["frame_number"] = 0
    return f0


def test_sniff_h5_overlaps(tmp_path):
    h5py = pytest.importorskip("h5py")
    a = tmp_path / "session.h5"
    f0 = _aeris_h5(a, h5py)
    assert guess_device(a) == ["aeris10"]
    (fr,) = list(get_device("aeris10").open(a))
    assert fr.rd.shape == (16, 64) and fr.meta["frame_number"] == 0
    # RadarScenes radar_data.h5: one compound table "radar_data", no "frames" group
    rs = tmp_path / "radar_data.h5"
    with h5py.File(rs, "w") as f:
        f.create_dataset("radar_data", data=np.zeros(3, [("timestamp", "<u8"), ("range_sc", "<f4")]))
    assert guess_device(rs) == ["radarscenes"]
    # Acconeer A121 recording: "generation" = "a121"
    ac = tmp_path / "a121.h5"
    with h5py.File(ac, "w") as f:
        f.create_dataset("generation", data="a121")
    assert guess_device(ac) == ["acconeer-a121"]
    # an HDF5 file with a "frames" group but other datasets is not claimed
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f.create_group("frames").create_group("x").create_dataset("iq", data=np.zeros(4))
    assert "aeris10" not in guess_device(other)
    # a non-HDF5 file named .h5 is not claimed either
    (tmp_path / "fake.h5").write_bytes(b"not hdf5" * 10)
    assert "aeris10" not in guess_device(tmp_path / "fake.h5")


def test_studio_auto_pick_without_asking(tmp_path):
    """Studio's device source with no device named picks aeris10 for a real capture
    and still opens the map (range-Doppler) frames."""
    pytest.importorskip("numpy")
    from radarforge.studio import core

    p = tmp_path / "capture.bin"
    p.write_bytes(_capture_bytes(2))
    src = core.make_device_source(p, device=None, max_frames=2)
    assert "[aeris10]" in src.name
