import asyncio, base64, json, os, pickle, cv2, numpy as np, torch
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from core.track_extractor import extract_from_satellite, generate_procedural_track, build_track_from_waypoints, auto_extract_track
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

w_path = "checkpoints/stage2_custom.pt" if os.path.exists("checkpoints/stage2_custom.pt") else "checkpoints/stage1_general.pt"
if os.path.exists(w_path):
    state["model"].load_state_dict(torch.load(w_path, map_location="cpu"))

if os.path.exists("checkpoints/stats.json"):
    _st = json.load(open("checkpoints/stats.json"))
    state["best_lap"] = _st.get("best_lap")
    state["lap_history"] = _st.get("lap_history", [])

def _mask_to_b64(mask: np.ndarray) -> str:
    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGRA)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 0, 0, 255), thickness=4)
    _, buf = cv2.imencode(".png", vis)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")

@app.get("/")
async def index():
    return FileResponse("web/index.html")

@app.get("/api/state")
async def get_state():
    t = state["track"]
    return {
        "width": t.width, "height": t.height,
        "mask_b64": _mask_to_b64(t.mask),
        "sat_b64": state["track_image_b64"],
        "best_lap": state["best_lap"],
    }

@app.post("/api/procedural")
async def new_procedural(seed: int = Form(101)):
    state["track"] = generate_procedural_track(seed=seed)
    state["track_image_b64"] = None
    pickle.dump((state["track"], state["track_image_b64"]), open("checkpoints/last_track.pkl", "wb"))
    return await get_state()

@app.post("/api/upload_map")
async def upload_map(file: UploadFile = File(...), seed_x: int = Form(...), seed_y: int = Form(...), tol: int = Form(16)):
    raw = await file.read()
    path = "tracks/uploaded_map.png"
    with open(path, "wb") as f:
        f.write(raw)
    img = cv2.imread(path)
    img_resized = cv2.resize(img, (800, 600), interpolation=cv2.INTER_AREA)
    _, sat_buf = cv2.imencode(".png", img_resized)
    state["track_image_b64"] = "data:image/png;base64," + base64.b64encode(sat_buf).decode("utf-8")
    state["track"] = extract_from_satellite(path, seed_xy=(seed_x, seed_y), color_tol=tol, target_size=(800, 600))
    pickle.dump((state["track"], state["track_image_b64"]), open("checkpoints/last_track.pkl", "wb"))
    return await get_state()


@app.post("/api/trace_track")
async def trace_track(file: UploadFile = File(...), waypoints: str = Form(...), track_width: int = Form(32)):
    raw = await file.read()
    path = "tracks/uploaded_map.png"
    open(path, "wb").write(raw)
    raw_img = cv2.imread(path)
    ih, iw = raw_img.shape[:2]
    sc = min(760 / iw, 560 / ih)
    nw, nh = int(iw * sc), int(ih * sc)
    img_resized = np.full((600, 800, 3), 255, dtype=np.uint8)
    img_resized[(600 - nh)//2:(600 - nh)//2 + nh, (800 - nw)//2:(800 - nw)//2 + nw] = cv2.resize(raw_img, (nw, nh), interpolation=cv2.INTER_AREA)
    _, sat_buf = cv2.imencode(".png", img_resized)
    state["track_image_b64"] = "data:image/png;base64," + base64.b64encode(sat_buf).decode("utf-8")
    state["track"] = build_track_from_waypoints, auto_extract_track(json.loads(waypoints), track_width=track_width)
    pickle.dump((state["track"], state["track_image_b64"]), open("checkpoints/last_track.pkl", "wb"))
    return await get_state()


@app.post("/api/auto_extract")
async def auto_extract(file: UploadFile = File(...)):
    raw = await file.read()
    path = "tracks/uploaded_map.png"
    open(path, "wb").write(raw)
    raw_img = cv2.imread(path)
    ih, iw = raw_img.shape[:2]
    sc = min(760 / iw, 560 / ih)
    nw, nh = int(iw * sc), int(ih * sc)
    img_resized = np.full((600, 800, 3), 255, dtype=np.uint8)
    img_resized[(600 - nh)//2:(600 - nh)//2 + nh, (800 - nw)//2:(800 - nw)//2 + nw] = cv2.resize(raw_img, (nw, nh), interpolation=cv2.INTER_AREA)
    _, sat_buf = cv2.imencode(".png", img_resized)
    state["track_image_b64"] = "data:image/png;base64," + base64.b64encode(sat_buf).decode("utf-8")
    state["track"] = auto_extract_track(path, target_size=(800, 600))
    pickle.dump((state["track"], state["track_image_b64"]), open("checkpoints/last_track.pkl", "wb"))
    return await get_state()

@app.post("/api/reload_weights")
async def reload_weights():
    if os.path.exists("checkpoints/stage1_general.pt"):
        state["model"].load_state_dict(torch.load("checkpoints/stage1_general.pt", map_location="cpu"))
        return {"status": "loaded"}
    return {"status": "missing"}

@app.websocket("/ws/sim")
async def sim_ws(ws: WebSocket):
    await ws.accept()
    env = RaceTrackEnv(state["track"])
    model = state["model"]
    trainer = PPOTrainer(model, lr=1.5e-4, update_epochs=6, batch_size=128)
    buffer = RolloutBuffer(capacity=1024, obs_dim=15, action_dim=2)
    mode = "eval"
    obs = env.reset()
    trail = []
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                cmd = json.loads(msg)
                if cmd.get("type") == "set_mode":
                    mode = cmd["mode"]
                    env.set_track(state["track"])
                    obs = env.reset()
                    trail = []
                elif cmd.get("type") == "reset_track":
                    env.set_track(state["track"])
                    obs = env.reset()
                    trail = []
            except asyncio.TimeoutError:
                pass
            action, log_prob, value = model.act(obs, deterministic=False)
            if mode == "eval":
                mean_act, _, _ = model.act(obs, deterministic=True)
                action = 0.85 * mean_act + 0.15 * action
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
                json.dump({"best_lap": state["best_lap"], "lap_history": state["lap_history"]}, open("checkpoints/stats.json", "w"))
            if done:
                obs = env.reset()
                trail = []
            await ws.send_text(json.dumps({
                "x": env.x, "y": env.y, "heading": env.heading,
                "speed": info.get("speed", 0.0), "steer": info.get("steer", 0.0), "pedal": info.get("pedal", 0.0), "lat_g": round(abs(env.vx * env.angular_vel) * 2.15, 2), "lidar": env._cast_lidar().tolist(),
                "trail": trail, "lap_steps": env.lap_steps,
                "best_lap": state["best_lap"], "lap_history": state["lap_history"][-20:],
                "mode": mode,
            }))
            await asyncio.sleep(0.016 if mode == "eval" else 0.002)
    except WebSocketDisconnect:
        pass
