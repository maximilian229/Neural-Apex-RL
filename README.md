# Neural Apex RL — Autonomous Racing AI from Scratch

An end-to-end Deep Reinforcement Learning system built from scratch in **PyTorch** that extracts drivable race circuits from satellite / Google Maps imagery and learns the fastest apex-cutting racing line via **Proximal Policy Optimization (PPO)**.

## Key Features
- **Satellite & Map Track Extractor (`core/track_extractor.py`):** Converts real-world satellite screenshots (e.g., Estoril, Monaco, Silverstone) into clean binary asphalt masks and ordered closed-loop spline centerlines using OpenCV flood-fill, morphological filtering, and skeletonization.
- **2D Drift Physics & LiDAR Engine (`core/env.py`):** Simulates vehicle acceleration, braking, cornering grip, lateral drift slip, and vectorized 11-ray egocentric LiDAR distance sensors so learned policies generalize to unseen tracks.
- **PPO Actor-Critic from Scratch (`core/ppo.py`):** Custom continuous-action neural network with Generalized Advantage Estimation (GAE) and clipped surrogate objective—zero high-level RL wrappers.
- **Two-Stage Progressive Learning:**
  1. **Stage 1 (Generalization):** Train across procedural spline circuits in Google Colab (T4 GPU) to master braking zones, apex clipping, and drift recovery.
  2. **Stage 2 (Track Mastery):** Import a brand-new satellite track image and wa  2. **Stage 2progressively shave seconds off its lap time in real time.

## Project Structure
```text
Neural-Apex-RL/
├── core/
│   ├── track_extractor.py   # Satellite image -> binary mask & spline centerline
│   ├── env.py               # Bicycle drift physics + 11-ray LiDAR simulator
│   └── ppo.py               # PyTorch Actor-Critic & PPO algorithm from scratch
├── web/
│   ├── server.py            # FastAPI backend for live telemetry & map uploads
│   └── index.html           # HTML5 Canvas visualizer (LiDAR, racing line, lap chart)
├── notebooks/
│   └── train_colab.ipynb    # GPU training notebook for Stage 1 general weights
├── tracks/                  # Sample satellite screenshots & track masks
└── checkpoints/             # Saved PyTorch model weights
```

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
