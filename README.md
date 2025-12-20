Hybrid AI Decision Support System: Predictive Maintenance & Fuzzy Control

This repository features a Hybrid AI Model combining Weighted k-Nearest Neighbors (k-NN)for defect classification and Fuzzy Logic for real-time machine adjustment. It is designed for manufacturing environments where sensor data (Temperature, Pressure, Vibration, Speed) informs SCADA/MES decision-making.

 Model Architecture

The system utilizes a two-tier hybrid approach to ensure both predictive accuracy and operational safety:

 1. Weighted k-NN (Predictive Layer)

Unlike standard k-NN, this model applies a weight of  to each neighbor, where  is the Euclidean distance.

Feature Engineering:** Implements global Min-Max normalization to ensure all sensor scales contribute equally to distance calculations.
Confidence Scoring:** Calculates a weighted probability for each defect type and recommended action.

 2. Fuzzy Logic (Control Layer)

When specific conditions are met (e.g., high vibration and high speed), the system triggers a **Triangular Membership Function** to calculate precise setpoint adjustments.

   Adaptive Speed Control:** Automatically calculates RPM reductions to mitigate mechanical stress.
   Safety Interlocks:** The AI inhibits automated control if the prediction confidence falls below a specific threshold (Decision Policy).

 System Decision Policy

The system categorizes operational modes based on the model's confidence:

| Confidence Range | Control Mode | AI Action |
| --- | --- | --- |
| 75% - 100% | `AUTO` | Direct SCADA setpoint adjustment enabled. |
| 55% - 74% | `HUMAN_IN_LOOP` | Recommended actions provided for operator approval. |
| < 55% | `MANUAL_ONLY` | AI adjustments inhibited; requires immediate manual inspection. |

Getting Started

Prerequisites

 Python 3.x
pandas, numpy

 Installation & Usage

1. Ensure `manufacturing.csv` is present in the root directory.
2. Run the model:
bash
python main.py




Example Input

python
#Triggers High Vibration/Speed Fuzzy Adjustment
run_model(temp=220, pressure=94, vibration=7.2, speed=1450)



 📈 Output Dashboard

The system provides a terminal-based dashboard with color-coded alerts:

Green:High-confidence automated control.
Orange: Suggested setpoint adjustments.
Red: Low-confidence outliers or machine-stop conditions.

