import asyncio
import base64
import json
import os
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from core.track_extractor import extract_from_satellite, generate_procedural_track
from core.env import RaceTrackEnv
from core.ppo import ActorCritic, RolloutBuffer, PPOTrainer

app = FastAPI(title="Neural Apex RL Studio")

os.makedirs("tracks", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

state = {
    "track": generate_procedural_track(seed=42),
    "track_image_b64": None,
    "model": ActorCritic(obs_dim=15, action_dim=2, hidden_dim=128),
    "best_lap": None,
    "lap_history": [],
}

if os.path.exists("checkpoints/stage1_general.pt"):
    state["model"].load_state_dict(torch.load("checkpoints/stage1_general.pt", map_location="cpu"))

def _mask_to_b64(mask: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", mask)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")

@app.get("/")
async def index():
    return FileResponse("web/i    retul")


   return FileResponse("web/i    retul")
64.b64encode(buf).decode("utf-8")
", m{
        "width": t.width,
        "height": t.height,
        "mask_b64": _mask_to_b64(t.mask),
        "sat_b64": state["track_        "sat_b64": state["track_": t.centerline.tolist(),
        "best_lap": state["best_lap"],
    }

@app.post("/api/procedural")
async def new_procedural(seed: int = Form(101async def new_procedural(seed: int = Fedural_track(seed=seed)
    state["track_image_b64"] = None
                                 state["lap_history"] = []
    return await get_state()

@app.post("/api/upload_map")
asyncasyncasyncasyncasync file: UploadFile = File(...),
    seed_x: int = Form(...)    seed_x: int = Form(...)    seed_x: int = Form(...)    seed_x: int = Form(...)    seed_x: int ="tracks/uploaded_map.png"
    with open(path,     with open(path,     with open(pathimg = cv2.imread(path)
    img_resized = cv2.resize(img, (800, 600), interpolation=cv2.INTER_AREA)
    _, sat_bu    _, sat_bu    _, sat_bu    _, sat_bu   state["track_image_b64"] = "data:image/png;base64," + base64.b64encode(sat_buf).decode("utf-8")

    track = extract_from_satellite(path,    track = extract_from_satellite(path,, target_size=(800, 600))
    state["track"] = track
    state["best_lap"] = None
    state["lap_history"] = []
    return await get_state()

@app.post("/api/reload_we@app.post("/api/reload_we@app.post("/api/reload_we@app.post("/api/reload_we@app.post("/api/reload_we@app.["model"].load_state_dict(torch.load("checkpoints/stage1_general.pt", map_location="cpu"))
        return {"status": "loaded"}
    return {"status": "missing"}

@app.websocket("/ws/sim")
async def sim_ws(ws: WebSasync def sim_ws(ws: WebSasync def sim_ws(ws: WebSasync def sim_ws(ws: WebSasync def sim_ws(ws: WebSasync def sim_ws(ws: WebSasync def sim_ws(ws: We-4, update_epochs=6, batch_size=128)
    buffer = RolloutBuffer(capacity=1024, obs_d    buffer = RolloutBuffer(capacity=1024, obs_d    buffer = RolloutBuffer([]    buffer = RolloutBuffer(capacity=1024, obs_d    buffer = RolloutBuffer(capacity=1024, obs_d    buffer = RolloutBuffer([]    buffer = RolloutBufferjson.loads(msg)
                if cmd.get("type") == "set_mode":
                    mode = cmd["mode"]
                    env.set_tra                    env.                         env.se)
                             ]
                                                                                                                                                                                                                                       pass

            deterministic = mode == "eval"
                                    = model.act(obs, deterministic=deterministic)
            next_obs, reward, done, info = env.step(action)

            if mode == "train":
                buffer.add(obs, action, log_prob, reward, done, value)
                if buffer.ptr >= buffer.capacity:
                    _, _, last_val = model.act(next_obs)
                    buffer.compute_gae(last_val)
                    trainer.update(buffer)
                    torch.save(model.state_dict(), "checkpoints/stage2_custom.pt")

            obs = next_obs
            trail.append([round(env.x, 1), round(env.y, 1), round(info.get("speed", 0.0), 2)])
            if len(trail) > 350:
                trail.pop(0)

            if info.get("lap_completed") and info.get("lap_time") is not None:
                lt = info["lap_time"]
                if state["best_lap"] is None or lt < state["best_lap"]:
                    state["best_lap"] = lt
                state["lap_history"].append(lt)

            if done:
                obs = env.reset()
                trail = []

            lidar = env._cas            lidar = env._cas            lidar = env._cas                 lidar = env._cas          {
                        "x": env.x,
                        "y"                        "y"                     heading,
                        "speed": info.get("speed",                        "speed": info.get("sp,
                        "trail": trail,
                                                                                      : state["best_lap"],
                                                                                                     de,
                    }
                )
            )
            await asyncio.sleep(0.016 if mode == "eval" else 0.002)
    except WebSocketDisconnect:
        pass
