import argparse
import math
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# Split the dataset with episodes
DATASET_URL = "KelinLiIC/maniskill-pickcube"
TOTAL_EPISODE = 300  # from the dataset docs 0-299

MODEL_ID = "lerobot/smolvla_base"
BATCH_SIZE = 8
SEED = 42

def train_step(policy, loader, preprocess, optimizer):

    loss_sum = 0.0
    policy.train()

    progress = tqdm(loader, desc="train")
    for batch in progress:
        batch = preprocess(batch)
        loss, _ = policy.forward(batch)
        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(policy.parameters(), policy.config.optimizer_grad_clip_norm)
        optimizer.step()

        loss_value = loss.item()
        loss_sum += loss_value
        progress.set_postfix(loss=f"{loss_value:.4f}")

    return loss_sum / len(loader)

@torch.no_grad()
def test_step(policy, loader, preprocess):

    loss_sum = 0.0
    policy.eval()

    for batch in tqdm(loader, desc="val"):
        batch = preprocess(batch)
        loss, _ = policy.forward(batch)
        loss_sum += loss.item()

    return loss_sum / len(loader)

def save_checkpoint(folder, policy, preprocess, postprocess):
    """Save everything vla_server.py needs to run the model."""
    folder.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(folder)
    preprocess.save_pretrained(folder)
    postprocess.save_pretrained(folder)

def train(policy,
          train_dataloader,
          val_dataloader,
          preprocess,
          postprocess,
          optimizer,
          epochs,
          output_dir):

    best_val_loss = math.inf

    for epoch in range(1, epochs + 1):
        train_loss = train_step(policy, train_dataloader, preprocess, optimizer)
        val_loss = test_step(policy, val_dataloader, preprocess)

        tqdm.write(f"Epoch {epoch}/{epochs}: train={train_loss:.4f}, val={val_loss:.4f}")

        save_checkpoint(output_dir / "last", policy, preprocess, postprocess)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(output_dir / "best", policy, preprocess, postprocess)
            tqdm.write(f"Saved best checkpoint to {output_dir / 'best'}")

def main():
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on ManiSkill PickCube.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train/smolvla_pickcube"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    ep_range = np.arange(TOTAL_EPISODE)
    generator = torch.Generator().manual_seed(SEED)
    train_eps, val_eps = random_split(ep_range, [0.8, 0.2], generator=generator)

    metadata = LeRobotDatasetMetadata(DATASET_URL)
    

    config = SmolVLAConfig.from_pretrained(MODEL_ID, cli_overrides=[f"--device={device}"])
    offsets = {"action": [step / metadata.fps for step in config.action_delta_indices]}
    
    train_data_eps = LeRobotDataset(DATASET_URL, episodes=train_eps, delta_timestamps = offsets, return_uint8= True)
    val_data_eps = LeRobotDataset(DATASET_URL, episodes=val_eps, delta_timestamps = offsets, return_uint8= True)
    
    print(f"Train: {len(train_eps)} episodes, {len(train_data_eps)} frames", flush=True)
    print(f"Val:   {len(val_eps)} episodes, {len(val_data_eps)} frames", flush=True)

    train_loader = DataLoader(
        train_data_eps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=True,
        prefetch_factor=2,
        multiprocessing_context="spawn",
    )
    
    val_loader = DataLoader(
        val_data_eps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        prefetch_factor=2,
        multiprocessing_context="spawn",
    )

    features = dataset_to_policy_features(metadata.features)
    print(f"Input features: {list(features.keys())}")

    config.input_features = {
        key: features[key] for key in (*metadata.camera_keys, "observation.state")
    }
    config.output_features = {"action": features["action"]}
    config.push_to_hub = False

    policy = SmolVLAPolicy.from_pretrained(MODEL_ID, config=config)
    preprocess, postprocess = make_pre_post_processors(policy.config, dataset_stats=metadata.stats)
    optimizer = config.get_optimizer_preset().build(policy.parameters())

    train(
        policy,
        train_loader, 
        val_loader, 
        preprocess, 
        postprocess,  
        optimizer, 
        args.epochs, 
        args.output_dir,
    )


if __name__ == "__main__":
    main()
