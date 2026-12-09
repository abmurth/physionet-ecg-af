"""Band-pass filtering.

A raw ECG contains three things we do not want:
  * baseline wander  (< 0.5 Hz)  from breathing and electrode movement
  * powerline hum    (50/60 Hz)
  * muscle noise     (broadband, mostly above 40 Hz)
The useful part of an ECG sits between roughly 0.5 and 40 Hz, so one
band-pass filter removes all three.
"""

from scipy.signal import butter, sosfiltfilt

from . import FS


def bandpass(x, low=0.5, high=40.0, fs=FS, order=3):
    """Zero-phase Butterworth band-pass.

    `sosfiltfilt` runs the filter forwards and then backwards. The two passes
    cancel each other's time delay, so peaks stay exactly where they were.
    That matters here because everything downstream measures beat timing.
    """
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)
