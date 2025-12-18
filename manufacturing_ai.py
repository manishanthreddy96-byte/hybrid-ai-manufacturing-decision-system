#!/usr/bin/env python3
"""
manufacturing_ai.py

Improved, more robust version of the hybrid k-NN + fuzzy decision support script.
"""

import logging
from collections import defaultdict
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FEATURES = ["temperature_c", "pressure_bar", "vibration_mm_s", "speed_rpm"]
Y_DEFECT = "defect_type"
Y_ACTION = "recommended_action"


def color(text: Any, c: str) -> str:
    """Terminal coloring helper."""
    codes = {"green": "\033[92m", "orange": "\033[93m", "red": "\033[91m", "end": "\033[0m"}
    return codes.get(c, "") + str(text) + codes["end"]


def tri(x: float, a: float, b: float, c: float) -> float:
    """Fuzzy Logic: Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    return (x - a) / (b - a) if x < b else (c - x) / (c - b)


def fuzzy_speed_adjustment(vib: float, speed: float) -> int:
    """
    Calculates RPM reduction based on vibration and speed intensity.
    Heuristic: If vibration is high (>6) and speed is high (>1200)
    """
    vib_high = tri(vib, 6, 8, 10)
    spd_high = tri(speed - 1200, 0, 200, 600)
    strength = min(vib_high, spd_high)
    return int(-150 * strength)


class HybridInspector:
    def __init__(self, csv_path: str):
        # Load dataset
        try:
            self.df = pd.read_csv(csv_path)
        except FileNotFoundError:
            raise

        # Basic validation
        missing = set(FEATURES + [Y_DEFECT, Y_ACTION]) - set(self.df.columns)
        if missing:
            raise ValueError(f"The dataset is missing required columns: {missing}")

        # Global normalization (min-max) with zero-range handling
        self.mins = self.df[FEATURES].min()
        self.maxs = self.df[FEATURES].max()
        den = (self.maxs - self.mins).replace(0, 1.0)
        self.den = den
        # Normalized feature matrix (DataFrame)
        self.Xn = (self.df[FEATURES] - self.mins) / self.den

    def run_model(
        self,
        temp: float,
        pressure: float,
        vibration: float,
        speed: float,
        k: int = 7,
        print_output: bool = True,
    ) -> Dict[str, Any]:
        """
        Run hybrid decision model and return a result dict. Also prints a dashboard summary
        when print_output is True.

        Returns a dict:
          {
            "defect": str,
            "action": str,
            "confidence": float,
            "mode": str,
            "delta_speed": int,
            "neighbors": list of (index, distance)
          }
        """
        # Basic safety gate
        if speed <= 100:
            msg = "🔴 MACHINE STOPPED / INVALID SPEED"
            if print_output:
                print(color(msg, "red"))
            return {"error": msg}

        # Build input reading (Series aligned by FEATURES)
        current_reading = pd.Series(
            {
                "temperature_c": float(temp),
                "pressure_bar": float(pressure),
                "vibration_mm_s": float(vibration),
                "speed_rpm": float(speed),
            }
        )

        # Normalize input using dataset mins/den (preserves alignment)
        x_scaled = (current_reading - self.mins) / self.den

        # Ensure k is not larger than available samples
        n_samples = len(self.df)
        if k <= 0:
            k = min(1, n_samples)
        if k > n_samples:
            logger.warning("k (%d) is larger than dataset size (%d); reducing k to %d", k, n_samples, n_samples)
            k = n_samples

        # Distances: returns a Series (index aligned with self.df.index)
        # Use subtract to ensure alignment and avoid warnings
        diff = self.Xn.subtract(x_scaled)
        distances = np.sqrt((diff ** 2).sum(axis=1))
        distances = pd.Series(distances, index=self.df.index)

        # If exact match exists, prefer it
        exact_matches = distances[distances == 0.0]
        if not exact_matches.empty:
            # Use the first exact match
            idx0 = exact_matches.index[0]
            defect = self.df.loc[idx0, Y_DEFECT]
            action = self.df.loc[idx0, Y_ACTION]
            confidence = 1.0
            delta_speed = fuzzy_speed_adjustment(vibration, speed)
            mode, col = "AUTO", "green"
            result = {
                "defect": defect,
                "action": action,
                "confidence": confidence,
                "mode": mode,
                "delta_speed": delta_speed,
                "neighbors": [(int(idx0), 0.0)],
            }
            if print_output:
                self._print_dashboard(temp, pressure, vibration, speed, result, col)
            return result

        # Get k nearest neighbors by label-index
        nn_idx = distances.nsmallest(k).index.tolist()

        defect_w, action_w = defaultdict(float), defaultdict(float)
        total_weight = 0.0
        neighbors = []

        for i in nn_idx:
            dist = float(distances.loc[i])
            # weight = 1 / (dist + eps)
            eps = 1e-8
            weight = 1.0 / (dist + eps)
            total_weight += weight
            defect_w[self.df.loc[i, Y_DEFECT]] += weight
            action_w[self.df.loc[i, Y_ACTION]] += weight
            neighbors.append((int(i) if np.can_cast(i, int) else i, dist))

        # Defensive: if total_weight == 0 (should not happen because we handled exact matches)
        if total_weight == 0:
            logger.error("Total weight computed as zero; fallback to equal voting.")
            # fallback to frequency voting
            defect = max(defect_w, key=defect_w.get) if defect_w else self.df.loc[nn_idx[0], Y_DEFECT]
            action = max(action_w, key=action_w.get) if action_w else self.df.loc[nn_idx[0], Y_ACTION]
            confidence = 0.0
        else:
            defect = max(defect_w, key=defect_w.get)
            action = max(action_w, key=action_w.get)
            confidence = defect_w[defect] / total_weight

        # Fuzzy speed adjustment
        delta_speed = fuzzy_speed_adjustment(vibration, speed)

        # Decision policy
        if confidence >= 0.75:
            mode, col = "AUTO", "green"
        elif confidence >= 0.55:
            mode, col = "HUMAN_IN_LOOP", "orange"
        else:
            mode, col = "MANUAL_ONLY", "red"
            delta_speed = 0  # inhibit AI control if confidence low

        result = {
            "defect": defect,
            "action": action,
            "confidence": float(round(confidence, 6)),
            "mode": mode,
            "delta_speed": int(delta_speed),
            "neighbors": neighbors,
        }

        if print_output:
            self._print_dashboard(temp, pressure, vibration, speed, result, col)

        return result

    @staticmethod
    def _print_dashboard(temp, pressure, vibration, speed, result: Dict[str, Any], color_name: str):
        print(f"\n{color('--- AI DECISION SUPPORT SYSTEM ---', color_name)}")
        print(f"Inputs: T={temp}, P={pressure}, V={vibration}, S={speed}")
        if "error" in result:
            print(result["error"])
            print("-" * 35)
            return
        print(f"Prediction: {result['defect']} (Conf: {result['confidence']})")
        print(f"Recommended: {result['action']}")
        print(f"Control Mode: {result['mode']}")
        if result["delta_speed"] != 0:
            print(color(f"SCADA Setpoint: Adjust Speed {result['delta_speed']} RPM", "orange"))
        print("-" * 35)


if __name__ == "__main__":
    import sys
    csv_path = "manufacturing.csv"
    try:
        inspector = HybridInspector(csv_path)
    except FileNotFoundError:
        # Quick synthetic dataset fallback for local testing (only used when CSV missing)
        logger.warning("manufacturing.csv not found — creating small synthetic dataset for demo")
        demo = pd.DataFrame(
            {
                "temperature_c": np.linspace(100, 300, 10),
                "pressure_bar": np.linspace(80, 140, 10),
                "vibration_mm_s": np.linspace(1, 10, 10),
                "speed_rpm": np.linspace(800, 1600, 10).astype(int),
                Y_DEFECT: ["none", "bearing", "imbalance", "misalignment", "none", "bearing", "imbalance", "misalignment", "none", "bearing"],
                Y_ACTION: ["monitor", "replace_bearing", "rebalance", "alignment", "monitor", "replace_bearing", "rebalance", "alignment", "monitor", "replace_bearing"],
            }
        )
        demo.to_csv(csv_path, index=False)
        inspector = HybridInspector(csv_path)

    # Test cases (same as original but using the robust inspector)
    inspector.run_model(temp=220, pressure=94, vibration=7.2, speed=1450)
    inspector.run_model(temp=250, pressure=120, vibration=9.0, speed=1600)