"""Frame-level DSP candidate detection for isolated vocals."""
import math

import numpy as np
from scipy import ndimage, signal


def detect(audio, sample_rate):
    mono = audio[:, np.argmax(np.mean(audio ** 2, axis=0))]
    divisor = math.gcd(sample_rate, 22050)
    mono = signal.resample_poly(mono, 22050 // divisor, sample_rate // divisor)
    if len(mono) < 512 or np.max(np.abs(mono)) < 1e-6:
        return []

    hop, window_size = 220, 512
    frames = np.lib.stride_tricks.sliding_window_view(mono, window_size)[::hop]
    features = []
    window = np.hanning(window_size)
    for start in range(0, len(frames), 2048):
        block = frames[start:start + 2048]
        power = np.abs(np.fft.rfft(block * window)) ** 2 + 1e-15
        rms = np.sqrt(np.mean(block ** 2, axis=1))
        flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
        high_band = power[:, 28:].sum(axis=1) / power.sum(axis=1)
        crossings = np.mean(np.signbit(block[:, 1:]) != np.signbit(block[:, :-1]), axis=1)
        features.append(np.column_stack((rms, flatness, high_band, crossings)))
    rms, flatness, high_band, crossings = np.concatenate(features).T
    reference = max(np.quantile(rms, .92), rms.max() * .12)
    noisy = (flatness > .045) & (high_band > .19) & (crossings > .095)
    active = noisy & (rms > reference * .025) & (rms < reference * 1.25)
    active = ndimage.binary_closing(active, structure=np.ones(5))
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    detections = []
    for left, right in edges.reshape(-1, 2):
        duration = (right - left) * hop / 22050
        if not .085 <= duration <= 1.7:
            continue
        region = slice(left, right)
        noise_score = min(float(np.median(flatness[region])) / .45, 1)
        energy_score = min(float(np.max(rms[region])) / (reference * .48), 1)
        nearby = np.r_[left - 4:left, right:right + 4]
        nearby = nearby[(nearby >= 0) & (nearby < len(rms))]
        voiced_neighbor = np.any((rms[nearby] > reference * .48) & ~noisy[nearby])
        score = float(np.clip(.35 + .4 * noise_score + .22 * energy_score - .23 * voiced_neighbor, 0, .99))
        detections.append({
            "id": str(len(detections) + 1),
            "start": round((left * hop + window_size / 2) / 22050, 3),
            "end": round((right * hop + window_size / 2) / 22050, 3),
            "type": "rapid_inhale" if duration < .43 else "long_inhale",
            "score": round(score, 3),
        })
    return detections
