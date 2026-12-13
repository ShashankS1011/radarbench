"""CW Doppler radar (unmodulated continuous wave), e.g. speed guns, motion sensors.

First principles
----------------
Transmit a single steady tone at ``fc`` and listen at the same time. The echo
from a target moving at radial velocity v comes back shifted in frequency by
the Doppler effect,

    f_D = -2 v / lambda          (canonical sign: receding -> negative f_D)

so after mixing down to baseband the receiver sees a tone at f_D. An FFT of a
block of samples is directly a velocity spectrum.

What CW cannot do: an unmodulated tone has no "start" to time, so **range is not
measured** (every target sits in a single range bin, reported as NaN). Echo
amplitude still falls as R^-4, so the radar equation still sets how far away a
target can be detected.

How it fits the shared interface: each ADC sample is one "repetition"
(``pri = 1 / sample_rate``) with a single fast-time sample, so the data cube is
``(n_rx, n_samples, 1)`` and the shared Doppler, CFAR and angle code runs
unchanged. Velocity resolution is ``lambda / (2 T_dwell)`` and the largest
unambiguous speed is ``lambda * fs / 4``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Waveform, _check_positive


@dataclass(frozen=True)
class CWDoppler(Waveform):
    """Unmodulated CW radar.

    Parameters
    ----------
    fc : carrier frequency, Hz
    sample_rate : complex baseband sample rate, samples/s
    n_samples : samples per dwell (one Doppler FFT)
    n_rx : receive channels, rx_spacing : element spacing (default lambda/2)
    complex_adc : I/Q sampling (True) tells approaching from receding; a single
        real channel (False) gives only speed: +v and -v produce the same tone.
    """

    fc: float
    sample_rate: float
    n_samples: int
    n_rx: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    complex_adc: bool = True  # False: a single real channel (e.g. audio input) -> speed but not direction
    default_range_window = None
    family = "CW Doppler"

    def __post_init__(self):
        _check_positive(self, "fc", "sample_rate", "n_samples", "n_rx")

    @property
    def n_pulses(self) -> int:
        return self.n_samples

    @property
    def pri(self) -> float:
        return 1.0 / self.sample_rate

    def fast_time(self) -> np.ndarray:
        return np.zeros(1)

    def echo(self, tau, t_fast, pulse_index):
        return np.exp(-2j * np.pi * self.fc * tau)

    def range_compress(self, raw, window=None, n_fft=None):
        """Nothing to compress (one "range bin").

        For a single real channel, the spectrum is mirror-symmetric: a target at
        Doppler f also appears at -f. That mirror sits a few bins away and lands
        in the CFAR's training cells, inflating the noise estimate until the
        target masks itself. So a real channel is turned into a one-sided
        (analytic) signal along slow time, keeping only the half of the spectrum
        that maps to positive velocity: detections then report **speed** (always
        >= 0); the direction cannot be known from one real channel.
        """
        if self.complex_adc:
            return raw
        x = np.asarray(raw, dtype=float)
        n = x.shape[-2]
        spec = np.fft.fft(x, axis=-2)
        h = np.zeros(n)
        h[0] = 1.0
        neg = np.arange(n // 2 + 1, n) if n % 2 == 0 else np.arange((n + 1) // 2, n)
        h[neg] = 2.0  # negative Doppler frequencies = receding = positive velocity here
        if n % 2 == 0:
            h[n // 2] = 1.0
        shape = [1] * x.ndim
        shape[-2] = n
        return np.fft.ifft(spec * h.reshape(shape), axis=-2)

    def invalid_doppler_bins(self, n_fft: int | None = None, doppler_window="hann") -> np.ndarray | None:
        """For a real ADC: the Doppler bins that :meth:`range_compress` emptied.

        Why they matter: the one-sided (analytic) spectrum keeps only positive
        velocities, so the negative-velocity half of the map is (numerically) zero.
        A CFAR that uses those cells as *training* cells near the two edges of the
        kept half (v ~ 0 and v ~ +max_velocity, which wrap around to the empty
        half) sees an artificially quiet neighbourhood, sets a threshold that is too
        low and reports false alarms there; and peaks of round-off noise inside the
        empty half would be reported as "targets" at negative speeds.

        How the bins are found (first principles, no fudge): white noise has the
        same power in every frequency. After multiplying its spectrum by the
        analytic mask ``h`` (2 for kept, 0 for removed frequencies) and taking the
        windowed Doppler FFT, the expected noise power in output bin k is the
        mask's power ``h^2`` smeared by the window's spectral response ``|W|^2``
        (a circular convolution). Bins whose expected noise power is below half
        (-3 dB) of the kept band's level are flagged: the removed half, plus the
        one or two transition bins at each edge where the window's main lobe
        straddles the boundary. Returns None for I/Q sampling (no bins removed).
        """
        if self.complex_adc:
            return None
        from ..processing import get_window

        n = self.n_samples
        n_fft = int(n_fft or n)
        # mask power on the n_fft frequency grid (FFT order), as in range_compress
        f = np.fft.fftfreq(n_fft)  # cycles / sample, in [-0.5, 0.5)
        h2 = np.where(f < 0, 4.0, 0.0)
        h2[np.isclose(f, 0.0)] = 1.0
        h2[np.isclose(np.abs(f), 0.5)] = 1.0
        w = get_window(doppler_window, n)
        w2 = np.abs(np.fft.fft(w, n_fft)) ** 2
        p_raw = np.real(np.fft.ifft(np.fft.fft(h2) * np.fft.fft(w2)))  # circular convolution
        p_out = np.flip(np.fft.fftshift(p_raw))  # same bin order as doppler_process
        return p_out < 0.5 * np.median(p_out[p_out > 0.5 * p_out.max()])

    def range_axis(self, n_fft=None):
        return np.array([np.nan])

    @property
    def measures_range(self) -> bool:
        return False

    @property
    def range_resolution(self) -> float:
        return float("nan")

    @property
    def max_range(self) -> float:
        return float("inf")

    @property
    def noise_bandwidth(self) -> float:
        return self.sample_rate if self.complex_adc else self.sample_rate / 2

    def compression_gain(self, window=None) -> float:
        return 1.0
