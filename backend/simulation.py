from math import sin
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

DEFAULTS = {"temperature": [2, 8], "humidity": [75, 95], "gas": [0, 350], "weight": [0.6, 3.5]}
BOUNDS = {"temperature": (-40, 125), "humidity": (0, 100), "gas": (0, 1023), "weight": (0, 5)}
MANUAL = {"temperature": 5.2, "humidity": 86.4, "gas": 218, "weight": 1.82}


class Settings(BaseModel):
    ranges: dict[str, tuple[float, float]] = Field(default_factory=lambda: DEFAULTS.copy())
    scenario: Literal["progression", "stable", "stress", "manual"] = "progression"
    manual: dict[str, float] = Field(default_factory=lambda: MANUAL.copy())
    hx_zero: int = Field(default=120000, ge=-8388608, le=8388607)
    hx_factor: int = Field(default=418000, gt=0, le=1000000)
    hx_range: tuple[int, int] = (-8388608, 8388607)

    @model_validator(mode="after")
    def validate_ranges(self):
        if set(self.ranges) != set(BOUNDS):
            raise ValueError("Set minimum and maximum for all four measurements.")
        for key, (low, high) in self.ranges.items():
            lower, upper = BOUNDS[key]
            if not lower <= low < high <= upper:
                raise ValueError(f"{key}: min must be below max and between {lower} and {upper}.")
        if self.hx_zero + self.hx_factor * 5 > 8388607:
            raise ValueError("HX711 calibration exceeds the signed 24-bit range.")
        if not -8388608 <= self.hx_range[0] < self.hx_range[1] <= 8388607:
            raise ValueError("Set an increasing HX711 range within signed 24-bit counts.")
        if self.scenario == "manual" and (
            set(self.manual) != set(BOUNDS)
            or any(not low <= self.manual[key] <= high for key, (low, high) in BOUNDS.items())
        ):
            raise ValueError("Manual readings must be within each sensor's measurement limits.")
        return self


def simulate(second, duration, settings):
    if settings.scenario == "stable":
        progress = 0.0
    elif settings.scenario == "stress":
        progress = 1.0
    else:
        progress = float(np.clip((second / (duration or 24) - 0.14) / 0.79, 0, 1))
    wave = sin(second * 1.5)
    weight = 1.82 - 0.51 * progress + wave * 0.012
    readings = {
        "temperature": round(5.2 + 13.1 * progress + wave * 0.23, 1),
        "humidity": round(86.4 - 30 * progress + wave * 0.8, 1),
        "gas": round(218 + 610 * progress + wave * 8),
        "weight": weight,
    }
    if settings.scenario == "manual":
        readings = settings.manual.copy()
    raw = round(settings.hx_zero + readings["weight"] * settings.hx_factor)
    readings["weight"] = round((raw - settings.hx_zero) / settings.hx_factor, 2)
    hx_within = settings.hx_range[0] <= raw <= settings.hx_range[1]
    channels = {}
    penalties = {"temperature": (4, 24), "humidity": (1.3, 21), "gas": (0.095, 43), "weight": (24, 12)}
    total = 0.0
    for key, value in readings.items():
        low, high = settings.ranges[key]
        deviation = max(low - value, value - high, 0)
        factor, limit = penalties[key]
        penalty = min(deviation * factor, limit)
        if key == "weight" and not hx_within:
            penalty = max(penalty, limit)
        total += penalty
        channels[key] = {"value": value, "within": deviation == 0 and (key != "weight" or hx_within)}
    return {"channels": channels, "hx711": raw, "hx_within": hx_within, "score": round(max(0, 100 - total), 1)}


def result(detections, second, duration, settings):
    sensors = simulate(second, duration, settings)
    items = []
    for detection in detections:
        score = round(detection["visual"] * 0.55 + sensors["score"] * 0.45)
        status = "Fresh" if score >= 80 else "Monitor" if score >= 60 else "Low freshness"
        items.append(detection | {"score": score, "status": status})
    return {"time": round(second, 3), "sensors": sensors, "detections": items}
