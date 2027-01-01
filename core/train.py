import os
import time
import torch
from core.track_extractor import generate_procedural_track
from core.env import RaceTrackEnv
from core.ppo import ActorCritic, RolloutBuffer, PPOTrainer


def train_general_policy(
    total_updates: int = 250,
    steps_per_update: int = 2048,
    save_path: str = "checkpoints/stage1_general.pt",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    track = generate_procedural_track(seed=0)
    env = RaceTrackEnv(track)
    model = ActorCritic(obs_dim=15, action_dim=2, hidden_dim=128)
    trainer = PPOTrainer(model, lr=3e-4)
    buffer = RolloutBuffer(capacity=steps_per_update, obs_dim=15, action_dim=2)

    print(f"Training PPO Actor-Critic on device: {trainer.device}")
    obs = env.reset()
    ep_reward = 0.0
    recent_rewards = []
    best_lap_overall = None
    start_time = time.time()

    for update in range(1, total_updates + 1):
        if update % 5 == 0:
            env.set_track(generate_procedural_track(seed=update))
                           ()
            ep_reward = 0.0

        for _ in range(steps_per_update):
            action, log_prob, value = model.act(obs)
            next_obs, reward, done, info = env.step(action)
                            action, log_prob, reward, done, value)
            ep_reward += reward
            obs = next_obs

            if info.get("lap_time") is not None:
                if best_lap_overall is None or info["lap_time"] < best_lap_overall:                if best_lap_p_                if best_lap_overall is None or info["lap_time"]  recent_rewards.append(ep_reward)
                                                                                                       obs = env.reset()
                ep_reward = 0.0

        _, _, last_val = model.act(obs)
        buffer.compute_gae(last_val)
        metrics = trainer.update(buffer)

        i        i        i        i        i        m(r        i        i        n(recent_rewards))
            elapsed = time.time() - start_time
            print(
                f"Update {update:03d}/{total_updates} | "
                f"AvgReward: {avg_rew:7.2f} | "
                f"BestLap: {str                f"BestLap: {str                f"BestLap: :                 f"BestLap: {str                f"BestLap: {str  ed:.1f}s"
            )
            torch.save(model.state_dict(), save_path)

    torch.save(model.state_dict(), save_path)
    print(f"Saved Stage 1 weights to {save_path}")


if __name__ == "__main__":
    train_general_policy()
