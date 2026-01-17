
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import sys
from src.Dataset import AudioMNIST
from src.TransformerMonai import MonaiDecoderOnlyModel
from src.custom_transforms import TrimSilence, FixLength

def calculate_accuracy(pred, true):
    """Token-level accuracy"""
    pred = pred.flatten()
    true = true.flatten()
    correct = (pred == true).sum().item()
    total = len(true)
    return correct / total if total > 0 else 0.0

def calculate_fidelity(pred, true):
    """Token overlap similarity"""
    pred_set = set(pred.flatten().cpu().numpy().tolist())
    true_set = set(true.flatten().cpu().numpy().tolist())
    intersection = len(pred_set.intersection(true_set))
    union = len(pred_set.union(true_set))
    return intersection / union if union > 0 else 0.0

def calculate_top_f1(pred, true, top_k=20):
    """F1 score for top predictions"""
    pred_flat = pred.flatten().cpu().numpy()
    true_flat = true.flatten().cpu().numpy()
    
    pred_set = set(np.unique(pred_flat[:min(top_k, len(pred_flat))]))
    true_set = set(np.unique(true_flat[:min(top_k, len(true_flat))]))
    
    intersection = len(pred_set.intersection(true_set))
    if intersection == 0:
        return 0.0
    
    precision = intersection / len(pred_set) if pred_set else 0
    recall = intersection / len(true_set) if true_set else 0
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)

def run_metrics():
    
    print("=" * 70)
    print("audioMNIST Metrics")
    print("=" * 70)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Parameters (match your training)
    vocab_size = 256
    BOS_TOKEN = 256
    seq_length = 352
    
    # k values to test
    k_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    
    #1. Load models
    print("\n1. Loading models...")

    VQVAE_PATH = 'saved_models/vqvae_monai_cw16.pth'
    if os.path.exists(VQVAE_PATH):
        try:
            vqvae_model = torch.load(VQVAE_PATH, map_location=device, weights_only=False)
            vqvae_model.eval()
            print(f"Loaded VQ-VAE from {VQVAE_PATH}")
        except Exception as e:
            print(f"Error loading VQ-VAE: {e}")
            return None
    else:
        print(f"VQ-VAE not found at {VQVAE_PATH}")
        return None
        
    TRANSFORMER_PATH = 'saved_models/MONAI_Transformer_epochs_20.pt'
    
    if os.path.exists(TRANSFORMER_PATH):
        try:
            transformer_model = torch.load(TRANSFORMER_PATH, map_location=device, weights_only=False)
            transformer_model.eval()
            print(f"Loaded Transformer: {TRANSFORMER_PATH}")
                
        except Exception as e:
            print(f"Error loading: {e}")
            return None
    else:
        print(f"Model not found: {TRANSFORMER_PATH}")
        return None
    
    #2. Create test sequences
    print("\n2. Loading datasets...")
    data_dir = '../Data'

    transforms = T.Compose([
        TrimSilence(5),
        FixLength(16000)
    ])
    
    # Load full dataset
    full_dataset = AudioMNIST(data_dir, transform=transforms)
    print(f"Total samples in dataset: {len(full_dataset)}")
    
    # Split exactly like your training script
    train_size = int(0.8 * len(full_dataset))
    val_size = int(0.10 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    
    print(f"Splitting: Train={train_size}, Val={val_size}, Test={test_size}")
    
    _, _, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    #3. Encode audio to VQ indices 
    print("\n3. Encoding audio to VQ indices...")
    
    test_sequences = []
    
    # Use a subset 
    subset_size = min(100, len(test_dataset))
    
    # Process each audio sample
    for idx in tqdm(range(subset_size), desc="Encoding audio"):
        audio, label = test_dataset[idx]
        audio = audio.unsqueeze(0).to(device)  
        
        # Encode to VQ indices using VQ-VAE
        with torch.no_grad():
            if hasattr(vqvae_model, 'model') and hasattr(vqvae_model.model, 'index_quantize'):
                vqvae_indices = vqvae_model.model.index_quantize(audio).flatten(1)
            elif hasattr(vqvae_model, 'encode'):
                vqvae_indices = vqvae_model.encode(audio)[0].flatten(1)
            else:
                print("VQ-VAE doesn't have expected encoding method")
                return None
        
        # Get the indices as a 1D tensor
        indices_tensor = vqvae_indices[0].long()  # [seq_length]
        
        # Trim or pad to expected sequence length
        if len(indices_tensor) > seq_length:
            indices_tensor = indices_tensor[:seq_length]
        elif len(indices_tensor) < seq_length:
            padding = torch.zeros(seq_length - len(indices_tensor), 
                                 dtype=torch.long, device=device)
            indices_tensor = torch.cat([indices_tensor, padding])
        
        test_sequences.append(indices_tensor)
    
    print(f"Encoded {len(test_sequences)} audio sequences")
    print(f"Sequence length: {seq_length} VQ tokens)")
    
    #4. Test each k value with data 
    print("\n4. Testing different context lengths (k)...")
    print("-" * 70)
    
    
    results = {
        'k': k_values,
        'accuracy': [],
        'fidelity': [],
        'top_f1': []
    }

    num_test_samples = len(test_sequences)
    print(f"Testing on {num_test_samples} samples")

    for k in k_values:
        print(f"\nTesting k = {k} (start with {k} tokens, generate {seq_length-k} tokens)...")
        
        acc_list, fid_list, f1_list = [], [], []
    
        for seq_idx, true_indices in enumerate(tqdm(test_sequences, desc=f"k={k}")):
            # Get true VQ indices (excluding BOS token)
            true_indices_full = true_indices

            context = torch.cat([
                torch.tensor([BOS_TOKEN], device=device, dtype=torch.long),
                true_indices_full[:k] 
            ]).unsqueeze(0)  
            
            # How many tokens to generate
            tokens_to_generate = seq_length - k
            
            # Generate the rest using transformer
            generated = transformer_model.generate(
                idx=context,
                max_new_tokens=tokens_to_generate
            )
            
            if generated.shape[1] > k+1:
                pred_indices = generated[0, k+1:]  
            else:
                pred_indices = generated[0, 1:]   # Fallback
            
    
            true_indices_to_predict = true_indices_full[k:] 
            
            # Make sure we compare same length
            min_len = min(len(pred_indices), len(true_indices_to_predict))
            pred_trimmed = pred_indices[:min_len]
            true_trimmed = true_indices_to_predict[:min_len]
            
            # Calculate metrics
            acc = calculate_accuracy(pred_trimmed, true_trimmed)
            fid = calculate_fidelity(pred_trimmed, true_trimmed)
            f1 = calculate_top_f1(pred_trimmed, true_trimmed)
            
            acc_list.append(acc)
            fid_list.append(fid)
            f1_list.append(f1)
        
        # Store averages
        results['accuracy'].append(np.mean(acc_list))
        results['fidelity'].append(np.mean(fid_list))
        results['top_f1'].append(np.mean(f1_list))
        
        print(f"  Accuracy: {results['accuracy'][-1]:.4f}")
        print(f"  Fidelity: {results['fidelity'][-1]:.4f}")
        print(f"  Top-F1:   {results['top_f1'][-1]:.4f}")

        random_chance = 1.0 / vocab_size
        print(f"  Random chance: {random_chance:.4f} (1/{vocab_size})")
    
    #5. Create the plot 
    print("\n5. Generating plot...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    log2_k = np.log2(k_values)
    
    # Plot lines with markers

    ax.plot(log2_k, results['accuracy'], 'o-', linewidth=3, markersize=10,
            label='Accuracy', color='blue', alpha=0.8, markeredgecolor='black')
    ax.plot(log2_k, results['fidelity'], 's-', linewidth=3, markersize=10,
            label='Fidelity', color='green', alpha=0.8, markeredgecolor='black')
    ax.plot(log2_k, results['top_f1'], '^-', linewidth=3, markersize=10,
            label='Top F1 Score', color='red', alpha=0.8, markeredgecolor='black')
    
    # Labels and title
    ax.set_xlabel('log₂(Context)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Metric Value', fontsize=14, fontweight='bold')
    ax.set_title('audioMNIST MonaiTransformer Metrics vs Log(Context)',
                fontsize=16, fontweight='bold', pad=20)
    
    # Formatting
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, framealpha=0.9, loc='best')
    
    # X-axis as powers of 2
    ax.set_xticks(log2_k)
    ax.set_xticklabels([f'{int(x)}' for x in log2_k], fontsize=12)
    
    # Y-axis from 0 to 1
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_yticklabels([f'{x:.1f}' for x in np.arange(0, 1.1, 0.1)], fontsize=11)
    
    plt.tight_layout()
    
    # Save
    save_path = 'audioMNIST_metrics_plot16cw.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    
    #6. Show results 
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY:")
    print("=" * 70)
    print(f"{'k':>6} {'log2(k)':>10} {'Accuracy':>12} {'Fidelity':>12} {'Top-F1':>12}")
    print("-" * 70)
    
    for i, k in enumerate(k_values):
        print(f"{k:6d} {log2_k[i]:10.1f} "
              f"{results['accuracy'][i]:12.4f} "
              f"{results['fidelity'][i]:12.4f} "
              f"{results['top_f1'][i]:12.4f}")
    
    print("=" * 70)
    plt.show()
    return results

if __name__ == '__main__':
    print("Starting...")
    results = run_metrics()
       