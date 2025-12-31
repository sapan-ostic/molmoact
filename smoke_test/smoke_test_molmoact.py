#!/usr/bin/env python3
"""
MolmoAct Smoke Test: Multi-sample inference script with BridgeDataV2.

Loads MolmoAct model and runs inference on episodes from BridgeDataV2 dataset.
Generates comparison plots and GIFs for each episode.

Usage:
    python smoke_test/smoke_test_molmoact.py                          # Run episode 0 from each tfrecord
    python smoke_test/smoke_test_molmoact.py --num_episodes 5         # Run first 5 episodes from each tfrecord
    python smoke_test/smoke_test_molmoact.py --episode_index 3        # Run episode 3 (0-indexed) from each tfrecord
    python smoke_test/smoke_test_molmoact.py --episodes 0,5,10,15     # Run specific episodes by tfrecord index
    python smoke_test/smoke_test_molmoact.py --episode_ids 1,32,15    # Run specific episodes by episode_id metadata
    python smoke_test/smoke_test_molmoact.py --max_steps 20           # Limit to 20 steps per episode
    python smoke_test/smoke_test_molmoact.py --output_dir ./outputs   # Custom output directory
    python smoke_test/smoke_test_molmoact.py --checkpoint allenai/MolmoAct-7B-D-Pretrain-0812  # Custom checkpoint
"""

import os
import numpy as np
import torch
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ============================================================================
# CONFIGURATION - Add/remove tfrecord files here
# ============================================================================
TFRECORD_SAMPLES = [
    "/home/sapan-alienware/datasets/rlds/bridge_orig/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024",
    # Add more samples here:
    # "/path/to/bridge_dataset-train.tfrecord-00002-of-01024",
]

# Base URL for downloading missing samples
TFRECORD_BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"

# Default MolmoAct checkpoint - use Pretrain model for BridgeData V2 evaluation
# This model has norm_stats for: bridge_orig, bc_z, fractal20220817_data
DEFAULT_CHECKPOINT = "allenai/MolmoAct-7B-D-Pretrain-0812"
# ============================================================================


def download_if_missing(tfrecord_path: str) -> bool:
    """Download tfrecord if it doesn't exist."""
    if os.path.exists(tfrecord_path):
        return True
    
    filename = os.path.basename(tfrecord_path)
    url = TFRECORD_BASE_URL + filename
    
    print(f"      Downloading {filename}...")
    os.makedirs(os.path.dirname(tfrecord_path), exist_ok=True)
    
    import urllib.request
    try:
        urllib.request.urlretrieve(url, tfrecord_path)
        print(f"      Downloaded successfully!")
        return True
    except Exception as e:
        print(f"      Failed to download: {e}")
        return False


def count_episodes(tfrecord_path: str) -> int:
    """Count total number of episodes in a tfrecord file."""
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    
    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    count = 0
    for _ in raw_dataset:
        count += 1
    return count


def build_episode_index(tfrecord_path: str) -> dict:
    """
    Build a mapping from episode_id to tfrecord index.
    
    Args:
        tfrecord_path: Path to the tfrecord file
    
    Returns:
        Dictionary mapping episode_id -> (tfrecord_index, instruction, file_path)
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    
    feature_description = {
        'episode_metadata/episode_id': tf.io.FixedLenFeature([], tf.int64),
        'episode_metadata/file_path': tf.io.FixedLenFeature([], tf.string),
        'steps/language_instruction': tf.io.FixedLenSequenceFeature([], tf.string, allow_missing=True),
    }
    
    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    episode_index_map = {}
    
    for idx, raw_record in enumerate(raw_dataset):
        example = tf.io.parse_single_example(raw_record, feature_description)
        episode_id = int(example['episode_metadata/episode_id'].numpy())
        file_path = example['episode_metadata/file_path'].numpy().decode('utf-8')
        instructions = example['steps/language_instruction']
        instruction = instructions[0].numpy().decode('utf-8') if len(instructions) > 0 else ''
        
        episode_index_map[episode_id] = {
            'tfrecord_index': idx,
            'instruction': instruction,
            'file_path': file_path,
        }
    
    return episode_index_map


def load_episode(tfrecord_path: str, episode_index: int = 0, max_steps: int = 20):
    """
    Load a specific episode from BridgeDataV2 tfrecord file.
    
    Args:
        tfrecord_path: Path to the tfrecord file
        episode_index: Which episode to load (0-indexed). Each tfrecord contains ~50 episodes.
        max_steps: Maximum number of steps to load from the episode
    
    Returns:
        images, gt_actions, instruction, num_steps, total_episodes
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    
    feature_description = {
        'steps/observation/image_0': tf.io.FixedLenSequenceFeature([], tf.string, allow_missing=True),
        'steps/action': tf.io.FixedLenSequenceFeature([7], tf.float32, allow_missing=True),
        'steps/language_instruction': tf.io.FixedLenSequenceFeature([], tf.string, allow_missing=True),
    }
    
    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    
    # Single pass: iterate through dataset, process target episode, count total
    target_data = None
    total_episodes = 0
    
    for idx, raw_record in enumerate(raw_dataset):
        total_episodes += 1
        
        # Only process the episode we want
        if idx == episode_index:
            example = tf.io.parse_single_example(raw_record, feature_description)
            images_raw = example['steps/observation/image_0']
            actions_raw = example['steps/action']
            instructions = example['steps/language_instruction']
            
            instruction = instructions[0].numpy().decode('utf-8') if len(instructions) > 0 else "manipulate object"
            num_steps = min(max_steps, len(images_raw))
            
            images = []
            gt_actions = []
            for i in range(num_steps):
                img = tf.io.decode_jpeg(images_raw[i])
                images.append(Image.fromarray(img.numpy()))
                gt_actions.append(actions_raw[i].numpy())
            
            target_data = (images, np.array(gt_actions), instruction, num_steps)
    
    # Return results
    if target_data is None:
        if episode_index >= total_episodes:
            print(f"  WARNING: episode_index {episode_index} >= total episodes {total_episodes}")
        return None, None, None, 0, total_episodes
    
    images, gt_actions, instruction, num_steps = target_data
    return images, gt_actions, instruction, num_steps, total_episodes


def run_inference(model, processor, images, instruction, device, unnorm_key=None):
    """Run MolmoAct inference on all images in episode.
    
    Args:
        model: MolmoAct model
        processor: MolmoAct processor
        images: List of PIL images
        instruction: Task instruction string
        device: Torch device
        unnorm_key: Key for action unnormalization. If None, uses first available.
    
    Returns:
        pred_actions: Array of first actions from each chunk (num_steps, 7)
        action_chunks: List of full action chunks for each step (list of arrays, each (chunk_size, 7))
    """
    pred_actions = []
    action_chunks = []  # Store full action chunks for visualization
    
    # Determine unnorm_key if not provided
    if unnorm_key is None:
        if hasattr(model, 'norm_stats') and model.norm_stats:
            unnorm_key = list(model.norm_stats.keys())[0]
            print(f"  Using unnorm_key: {unnorm_key}")
        else:
            unnorm_key = "bridge_orig"  # fallback
    
    for image in images:
        # MolmoAct uses a reasoning prompt structure
        prompt = (
            f"The task is {instruction}. "
            "What is the action that the robot should take. "
            f"To figure out the action that the robot should take to {instruction}, "
            "let's think through it step by step. "
            "First, what is the depth map for the first image? "
            "Second, what is the trajectory of the end effector in the first image? "
            "Based on the depth map of the first image and the trajectory of the end effector in the first image, "
            "along with other images from different camera views as additional information, "
            "what is the action that the robot should take?"
        )
        
        # Apply chat template
        text = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [dict(type="text", text=prompt)]
                }
            ], 
            tokenize=False, 
            add_generation_prompt=True,
        )
        
        # Process image and text
        # MolmoAct expects images as a list of lists (batch of image sequences)
        img_rgb = image.convert("RGB")
        inputs = processor(
            images=[[img_rgb]],
            text=text,
            padding=True,
            return_tensors="pt",
        )
        
        # Move inputs to the correct device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate output
        with torch.inference_mode():
            with torch.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                generated_ids = model.generate(**inputs, max_new_tokens=512)
        
        # Only get generated tokens; decode them to text
        generated_tokens = generated_ids[:, inputs['input_ids'].size(1):]
        generated_text = processor.batch_decode(
            generated_tokens, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        # Parse action from generated text
        action = model.parse_action(generated_text, unnorm_key=unnorm_key)
        
        
        # Handle case where action parsing returns a list of actions (action chunk)
        if isinstance(action, list) and len(action) > 0:
            if isinstance(action[0], list):
                # Full action chunk: list of action lists
                action_chunk = np.array(action, dtype=np.float32)
                first_action = action_chunk[0]
            else:
                # Single action as list
                action_chunk = np.array([action], dtype=np.float32)
                first_action = np.array(action, dtype=np.float32)
        else:
            # Fallback to zeros if parsing fails
            print(f"  Warning: Failed to parse action from: {generated_text[:100]}...")
            first_action = np.zeros(7, dtype=np.float32)
            action_chunk = np.array([first_action])
        
        pred_actions.append(first_action)
        action_chunks.append(action_chunk)
    
    return np.array(pred_actions), action_chunks


def generate_plots(images, gt_actions, pred_actions, instruction, output_dir, episode_name, action_chunks=None):
    """Generate comparison plots and GIF for an episode.
    
    Args:
        images: List of PIL images
        gt_actions: Ground truth actions (num_steps, 7)
        pred_actions: Predicted first actions (num_steps, 7)
        instruction: Task instruction string
        output_dir: Output directory path
        episode_name: Name for the episode
        action_chunks: Optional list of action chunks for each step (list of arrays, each (chunk_size, 7))
    """
    num_steps = len(images)
    
    # Compute cumulative EE positions from action deltas
    gt_positions = np.cumsum(gt_actions[:, :3], axis=0)
    pred_positions = np.cumsum(pred_actions[:, :3], axis=0)
    
    # ========== 1. Static comparison plot ==========
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Episode: '{instruction}'\n{episode_name}", fontsize=12)
    
    # Position components
    for i, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
        axes[0, i].plot(gt_actions[:, i], f'{color}-', label='Ground Truth', linewidth=2)
        axes[0, i].plot(pred_actions[:, i], f'{color}--', label='Predicted', linewidth=2)
        axes[0, i].set_xlabel('Step')
        axes[0, i].set_ylabel(f'{label} Delta (m)')
        axes[0, i].set_title(f'Position {label}')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
    
    # Rotation components
    for i, (label, color) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], ['r', 'g', 'b'])):
        axes[1, i].plot(gt_actions[:, i+3], f'{color}-', label='Ground Truth', linewidth=2)
        axes[1, i].plot(pred_actions[:, i+3], f'{color}--', label='Predicted', linewidth=2)
        axes[1, i].set_xlabel('Step')
        axes[1, i].set_ylabel(f'{label} Delta (rad)')
        axes[1, i].set_title(f'Rotation {label}')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'action_comparison.png', dpi=150)
    plt.close()
    
    # ========== 2. 3D Trajectory plot ==========
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], 
            'b-', linewidth=2, label='Ground Truth')
    ax.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2], 
            'r--', linewidth=2, label='Predicted')
    
    ax.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')
    ax.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')
    ax.scatter(*pred_positions[-1], c='red', s=100, marker='^', label='Pred End')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f"3D End-Effector Trajectory\n'{instruction}'")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'trajectory_3d.png', dpi=150)
    plt.close()
    
    # ========== 3. Gripper comparison ==========
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(gt_actions[:, 6], 'b-', label='Ground Truth', linewidth=2, marker='o')
    ax.plot(pred_actions[:, 6], 'r--', label='Predicted', linewidth=2, marker='^')
    ax.axhline(y=0.5, color='gray', linestyle=':', label='Open/Close threshold')
    ax.set_xlabel('Step')
    ax.set_ylabel('Gripper Value')
    ax.set_title(f"Gripper Command\n'{instruction}'")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'gripper_comparison.png', dpi=150)
    plt.close()
    
    # ========== 4. Action Chunk Visualization (Static) ==========
    if action_chunks is not None and len(action_chunks) > 0:
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot ground truth trajectory
        ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], 
                'b-', linewidth=2, label='Ground Truth')
        
        # Plot predicted (executed) trajectory  
        ax.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2], 
                'r-', linewidth=2, label='Predicted (executed)')
        
        # Plot action chunks at selected frames (every 5 steps to avoid clutter)
        cmap = plt.cm.viridis
        chunk_frames = list(range(0, num_steps, max(1, num_steps // 5)))[:5]  # Show up to 5 chunks
        for i, frame in enumerate(chunk_frames):
            chunk = action_chunks[frame]
            if frame == 0:
                start_pos = np.array([0.0, 0.0, 0.0])
            else:
                start_pos = pred_positions[frame-1].copy()
            
            chunk_positions = np.cumsum(chunk[:, :3], axis=0) + start_pos
            chunk_with_start = np.vstack([[start_pos], chunk_positions])
            
            color = cmap(i / max(len(chunk_frames) - 1, 1))
            ax.plot(chunk_with_start[:, 0], chunk_with_start[:, 1], chunk_with_start[:, 2], 
                   '--', linewidth=1.5, color=color, alpha=0.7, 
                   label=f'Chunk @ step {frame+1} ({len(chunk)} actions)')
            
            # Mark chunk end
            ax.scatter(*chunk_positions[-1], c=[color], s=60, marker='d', edgecolors='black', linewidth=0.5)
        
        ax.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')
        ax.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')
        ax.scatter(*pred_positions[-1], c='red', s=100, marker='^', label='Pred End')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f"Action Chunk Trajectories\n'{instruction}'")
        ax.legend(loc='upper left', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'action_chunks_3d.png', dpi=150)
        plt.close()
    
    # ========== 5. Animated GIF with Action Chunks ==========
    # Compute action chunk trajectories (predicted future positions from each step)
    chunk_trajectories = []
    if action_chunks is not None:
        for i, chunk in enumerate(action_chunks):
            # Start from current predicted position
            if i == 0:
                start_pos = np.array([0.0, 0.0, 0.0])
            else:
                start_pos = pred_positions[i-1].copy()
            
            # Accumulate chunk deltas to get predicted future trajectory
            chunk_positions = np.cumsum(chunk[:, :3], axis=0) + start_pos
            chunk_trajectories.append(chunk_positions)
    
    # Compute bounds including action chunk trajectories
    all_pos = np.vstack([gt_positions, pred_positions])
    if chunk_trajectories:
        for chunk_pos in chunk_trajectories:
            all_pos = np.vstack([all_pos, chunk_pos])
    
    margin = 0.02
    x_min, x_max = all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin
    y_min, y_max = all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin
    z_min, z_max = all_pos[:, 2].min() - margin, all_pos[:, 2].max() + margin
    
    fig = plt.figure(figsize=(14, 6))
    ax_3d = fig.add_subplot(121, projection='3d')
    ax_img = fig.add_subplot(122)
    
    def update(frame):
        ax_3d.clear()
        ax_img.clear()
        
        ax_3d.set_xlim([x_min, x_max])
        ax_3d.set_ylim([y_min, y_max])
        ax_3d.set_zlim([z_min, z_max])
        
        # Plot executed trajectories up to current frame
        if frame > 0:
            ax_3d.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1], gt_positions[:frame+1, 2], 
                       'b-', linewidth=2, label='Ground Truth')
            ax_3d.plot(pred_positions[:frame+1, 0], pred_positions[:frame+1, 1], pred_positions[:frame+1, 2], 
                       'r-', linewidth=2, label='Predicted (executed)')
        
        # Plot action chunk trajectory (predicted future from current step)
        if chunk_trajectories and frame < len(chunk_trajectories):
            chunk_pos = chunk_trajectories[frame]
            chunk_size = len(chunk_pos)
            
            # Add starting point for the chunk line
            if frame == 0:
                start = np.array([[0.0, 0.0, 0.0]])
            else:
                start = pred_positions[frame-1:frame]
            chunk_with_start = np.vstack([start, chunk_pos])
            
            # Plot action chunk as dashed magenta line
            ax_3d.plot(chunk_with_start[:, 0], chunk_with_start[:, 1], chunk_with_start[:, 2], 
                       'm--', linewidth=2.5, alpha=0.8, label=f'Action Chunk ({chunk_size} steps)')
            
            # Mark each action in the chunk with small markers
            for j in range(len(chunk_pos)):
                alpha = 0.4 + 0.6 * (j / max(len(chunk_pos) - 1, 1))  # Fade in
                ax_3d.scatter(chunk_pos[j, 0], chunk_pos[j, 1], chunk_pos[j, 2], 
                             c='magenta', s=40, marker='d', alpha=alpha, edgecolors='black', linewidth=0.5)
        
        # Current positions
        ax_3d.scatter(*gt_positions[frame], c='blue', s=100, marker='o', edgecolors='black', zorder=5)
        ax_3d.scatter(*pred_positions[frame], c='red', s=100, marker='^', edgecolors='black', zorder=5)
        ax_3d.scatter(*gt_positions[0], c='green', s=150, marker='*', edgecolors='black', label='Start')
        
        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title(f'End-Effector Trajectory\nStep {frame+1}/{num_steps}')
        ax_3d.legend(loc='upper left', fontsize=8)
        ax_3d.view_init(elev=20, azim=45 + frame * 2)
        
        ax_img.imshow(images[frame])
        ax_img.set_title(f"Camera View - Step {frame+1}\n'{instruction}'")
        ax_img.axis('off')
        
        gt_grip = "open" if gt_actions[frame, 6] > 0.5 else "close"
        pred_grip = "open" if pred_actions[frame, 6] > 0.5 else "close"
        chunk_len = len(action_chunks[frame]) if action_chunks and frame < len(action_chunks) else 0
        info_text = f"GT: [{gt_actions[frame, 0]:.3f}, {gt_actions[frame, 1]:.3f}, {gt_actions[frame, 2]:.3f}] grip:{gt_grip}\n"
        info_text += f"Pred: [{pred_actions[frame, 0]:.3f}, {pred_actions[frame, 1]:.3f}, {pred_actions[frame, 2]:.3f}] grip:{pred_grip}\n"
        info_text += f"Action Chunk Size: {chunk_len}"
        ax_img.text(0.5, -0.1, info_text, transform=ax_img.transAxes, fontsize=9, 
                    ha='center', va='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        return []
    
    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=800, blit=False)
    anim.save(output_dir / 'trajectory.gif', writer='pillow', fps=1.5)
    plt.close()
    
    # ========== 6. Save statistics ==========
    stats = {
        'episode_name': episode_name,
        'instruction': instruction,
        'num_steps': num_steps,
        'position_errors': [np.linalg.norm(pred_actions[i, :3] - gt_actions[i, :3]) for i in range(num_steps)],
        'rotation_errors': [np.linalg.norm(pred_actions[i, 3:6] - gt_actions[i, 3:6]) for i in range(num_steps)],
        'total_errors': [np.linalg.norm(pred_actions[i] - gt_actions[i]) for i in range(num_steps)],
    }
    stats['mean_position_error'] = np.mean(stats['position_errors'])
    stats['mean_rotation_error'] = np.mean(stats['rotation_errors'])
    stats['mean_total_error'] = np.mean(stats['total_errors'])
    
    with open(output_dir / 'statistics.txt', 'w') as f:
        f.write(f"Episode: {episode_name}\n")
        f.write(f"Instruction: {instruction}\n")
        f.write(f"Number of steps: {num_steps}\n")
        f.write(f"\nMean Position Error: {stats['mean_position_error']:.4f}\n")
        f.write(f"Mean Rotation Error: {stats['mean_rotation_error']:.4f}\n")
        f.write(f"Mean Total Error: {stats['mean_total_error']:.4f}\n")
        f.write(f"\nPer-step errors:\n")
        for i in range(num_steps):
            f.write(f"  Step {i+1}: pos={stats['position_errors'][i]:.4f}, rot={stats['rotation_errors'][i]:.4f}, total={stats['total_errors'][i]:.4f}\n")
    
    return stats


def main(output_dir: str = None, max_steps: int = 20, episode_index: int = 0, 
         num_episodes: int = 1, checkpoint: str = None, episodes: list = None, episode_ids: list = None,
         unnorm_key: str = None):
    """
    Run MolmoAct inference on BridgeDataV2 episodes.
    
    Args:
        output_dir: Directory to save outputs
        max_steps: Maximum steps per episode
        episode_index: Starting episode index (0-indexed). Each tfrecord has ~50 episodes.
        num_episodes: Number of episodes to run from each tfrecord (starting from episode_index)
        checkpoint: HuggingFace checkpoint path or local path
        episodes: List of specific episode indices to run (overrides episode_index and num_episodes)
        episode_ids: List of specific episode_ids (from metadata) to run. Will lookup tfrecord index.
        unnorm_key: Key for action unnormalization stats. If None, uses first available key.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    
    print("=" * 70)
    print("MolmoAct Smoke Test - Multi-Episode BridgeDataV2 Inference")
    print("=" * 70)
    
    # Setup output directory
    if output_dir is None:
        output_dir = Path(__file__).parent / "outputs_molmoact"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Use default checkpoint if not specified
    if checkpoint is None:
        checkpoint = DEFAULT_CHECKPOINT
    
    # Check for CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Determine mode: by episode_ids, by episode indices, or by range
    use_episode_ids = episode_ids is not None
    
    print(f"\nDevice: {device}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Output directory: {output_dir}")
    print(f"Max steps per episode: {max_steps}")
    
    if use_episode_ids:
        print(f"Episode IDs to run: {episode_ids}")
        print(f"(Will lookup tfrecord indices from episode metadata)")
    elif episodes is not None:
        episode_list = episodes
        print(f"Episode indices to run: {episode_list}")
    else:
        episode_list = list(range(episode_index, episode_index + num_episodes))
        print(f"Episode index (start): {episode_index}")
        print(f"Number of episodes to run: {num_episodes}")
        print(f"Episode indices to run: {episode_list}")
    
    print(f"Number of tfrecord files: {len(TFRECORD_SAMPLES)}")
    
    # Filter to existing/downloadable samples
    valid_samples = []
    print("\n[1/3] Checking samples...")
    for tfrecord_path in TFRECORD_SAMPLES:
        if download_if_missing(tfrecord_path):
            valid_samples.append(tfrecord_path)
        else:
            print(f"      Skipping: {tfrecord_path}")
    
    if not valid_samples:
        print("ERROR: No valid samples found!")
        return
    
    print(f"      Found {len(valid_samples)} valid samples")
    
    # Load MolmoAct model
    print(f"\n[2/3] Loading MolmoAct model ({checkpoint})...")
    
    processor = AutoProcessor.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        torch_dtype="bfloat16",
        padding_side="left",
    )
    
    # Use 4-bit quantization to fit in 16GB GPU
    # Exclude vision backbone from quantization (it doesn't support 4-bit)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        llm_int8_skip_modules=["vision_backbone", "image_vit", "transformer.resblocks"],
    )
    
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print("      Model loaded!")
    
    # Process each sample
    print("\n[3/3] Processing episodes...")
    all_stats = []
    
    total_processed = 0
    for tfrecord_idx, tfrecord_path in enumerate(valid_samples):
        tfrecord_name = os.path.basename(tfrecord_path).replace('bridge_dataset-train.tfrecord-', '').replace('-of-01024', '')
        
        # Build episode index if using episode_ids
        if use_episode_ids:
            print(f"\n  Building episode index for tfrecord {tfrecord_name}...")
            ep_index_map = build_episode_index(tfrecord_path)
            available_ids = set(ep_index_map.keys())
            
            # Find which requested episode_ids are in this tfrecord
            episodes_to_process = []
            for ep_id in episode_ids:
                if ep_id in available_ids:
                    episodes_to_process.append((ep_id, ep_index_map[ep_id]))
            
            if not episodes_to_process:
                print(f"  No requested episode_ids found in tfrecord {tfrecord_name}")
                continue
            
            print(f"  Found {len(episodes_to_process)} matching episodes: {[e[0] for e in episodes_to_process]}")
        else:
            # Use episode indices directly
            episodes_to_process = [(idx, {'tfrecord_index': idx}) for idx in episode_list]
        
        # Process episodes from this tfrecord
        for ep_id_or_idx, ep_info in episodes_to_process:
            current_episode = ep_info['tfrecord_index']
            
            # Create unique episode directory
            if use_episode_ids:
                episode_dir_name = f"tfrecord{tfrecord_name}_episodeid{ep_id_or_idx:06d}"
            else:
                episode_dir_name = f"tfrecord{tfrecord_name}_episode{current_episode:03d}"
            episode_dir = output_dir / episode_dir_name
            episode_dir.mkdir(parents=True, exist_ok=True)
            
            total_processed += 1
            print(f"\n{'='*70}")
            if use_episode_ids:
                print(f"Processing: tfrecord {tfrecord_name}, episode_id {ep_id_or_idx} (index {current_episode})")
            else:
                print(f"Processing: tfrecord {tfrecord_name}, episode index {current_episode}")
            print('='*70)
            
            # Load episode
            print(f"  Loading episode {current_episode} from tfrecord...")
            result = load_episode(tfrecord_path, episode_index=current_episode, max_steps=max_steps)
            images, gt_actions, instruction, num_steps, total_episodes = result
            
            if images is None:
                print(f"  ERROR: Failed to load episode {current_episode}")
                continue
            
            # Skip if we've exceeded available episodes
            if current_episode >= total_episodes:
                print(f"  Skipping: episode {current_episode} >= total episodes {total_episodes}")
                break
                
            print(f"  Episode {current_episode}/{total_episodes-1} (0-indexed)")
            print(f"  Instruction: '{instruction}'")
            print(f"  Steps: {num_steps}")
            
            # Skip episodes with empty instructions if desired
            if not instruction or instruction.strip() == '':
                print("  WARNING: Empty instruction, using 'manipulate object'")
                instruction = "manipulate object"
            
            # Run inference
            print("  Running MolmoAct inference...")
            pred_actions, action_chunks = run_inference(model, processor, images, instruction, device, unnorm_key=unnorm_key)
            print(f"  Inference complete!")
            if action_chunks:
                chunk_sizes = [len(c) for c in action_chunks]
                print(f"  Action chunk sizes: min={min(chunk_sizes)}, max={max(chunk_sizes)}, avg={np.mean(chunk_sizes):.1f}")
            
            # Generate plots
            print("  Generating plots and GIF...")
            stats = generate_plots(images, gt_actions, pred_actions, instruction, episode_dir, episode_dir_name, action_chunks=action_chunks)
            all_stats.append(stats)
            
            print(f"  Mean Position Error: {stats['mean_position_error']:.4f}")
            print(f"  Mean Total Error: {stats['mean_total_error']:.4f}")
            print(f"  Outputs saved to: {episode_dir}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for stats in all_stats:
        print(f"\n{stats['episode_name']}:")
        print(f"  Instruction: '{stats['instruction']}'")
        print(f"  Mean Position Error: {stats['mean_position_error']:.4f}")
        print(f"  Mean Total Error: {stats['mean_total_error']:.4f}")
    
    if all_stats:
        overall_pos_err = np.mean([s['mean_position_error'] for s in all_stats])
        overall_total_err = np.mean([s['mean_total_error'] for s in all_stats])
        print(f"\nOverall Mean Position Error: {overall_pos_err:.4f}")
        print(f"Overall Mean Total Error: {overall_total_err:.4f}")
    
    print(f"\nAll outputs saved to: {output_dir}")
    print("=" * 70)
    print("MolmoAct smoke test completed!")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MolmoAct Multi-Sample Smoke Test")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for plots and GIFs")
    parser.add_argument("--max_steps", type=int, default=20, help="Maximum steps per episode")
    parser.add_argument("--episode_index", type=int, default=0, help="Starting episode index (0-indexed). Each tfrecord has ~50 episodes.")
    parser.add_argument("--num_episodes", type=int, default=1, help="Number of episodes to run from each tfrecord (starting from episode_index)")
    parser.add_argument("--checkpoint", type=str, default=None, help=f"HuggingFace checkpoint or local path (default: {DEFAULT_CHECKPOINT})")
    parser.add_argument("--episodes", type=str, default=None, help="Comma-separated list of specific episode indices to run (e.g., '0,5,10,15').")
    parser.add_argument("--episode_ids", type=str, default=None, help="Comma-separated list of episode_ids from metadata (e.g., '1,32,15'). Looks up the actual tfrecord index.")
    parser.add_argument("--unnorm_key", type=str, default=None, help="Key for action unnormalization stats. If not provided, uses first available key from model.")
    args = parser.parse_args()
    
    # Parse episodes list if provided
    episodes_list = None
    if args.episodes is not None:
        episodes_list = [int(x.strip()) for x in args.episodes.split(',')]
    
    # Parse episode_ids list if provided
    episode_ids_list = None
    if args.episode_ids is not None:
        episode_ids_list = [int(x.strip()) for x in args.episode_ids.split(',')]
    
    main(
        output_dir=args.output_dir, 
        max_steps=args.max_steps, 
        episode_index=args.episode_index, 
        num_episodes=args.num_episodes,
        checkpoint=args.checkpoint,
        episodes=episodes_list,
        episode_ids=episode_ids_list,
        unnorm_key=args.unnorm_key
    )
