"""Apply a smooth gain envelope on the original sample grid."""

import numpy as np


def apply_removal(audio, rate, detections, settings):
    target = 0 if settings.removal_method == "silence" else 10 ** (settings.attenuation_db / 20)
    threshold = .94 - .58 * settings.sensitivity / 100
    for region in detections:
        long_inhale = region["type"] == "long_inhale"
        automatic = (settings.remove_normal_breaths or not long_inhale) and region["score"] >= threshold + (.07 if long_inhale else 0)
        if not settings.overrides.get(region["id"], automatic):
            continue
        left, right = int(region["start"] * rate), min(len(audio), int(region["end"] * rate))
        fade = min((right - left) // 2, int(settings.fade_duration_ms * rate / 1000))
        gain = np.full(right - left, target)
        if fade:
            ramp = target + (1 - target) * (.5 + .5 * np.cos(np.linspace(0, np.pi, fade)))
            gain[:fade], gain[-fade:] = ramp, ramp[::-1]
        audio[left:right] *= gain[:, None]
