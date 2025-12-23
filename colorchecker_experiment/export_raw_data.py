"""
Export Most Detailed Raw Training and Testing Data
==================================================
This script extracts and prints ALL raw data from training and testing:
- Per-epoch training losses and validation errors
- Per-image predictions, ground truth, and errors
- Complete statistical breakdowns
- Raw prediction values (normalized and unnormalized)
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
import os
from tqdm import tqdm

# Import models and dataset setup
# (Assuming these are already defined in the notebook environment)
# If running standalone, you'll need to import from the notebook

def angular_error(pred, target):
    """Standard metric: angle between predicted and true illuminant"""
    pred = F.normalize(pred, p=2, dim=1)
    target = F.normalize(target, p=2, dim=1)
    cos = (pred * target).sum(dim=1).clamp(-1, 1)
    return torch.acos(cos) * 180 / 3.14159

def export_all_raw_data(rgb_model, rel_model, train_loader, val_loader, test_loader, device, 
                       rgb_model_path='RGBModel_best.pth', rel_model_path='RelationalModel_best.pth'):
    """
    Export ALL raw data from training and testing.
    Returns comprehensive dictionary with all metrics.
    """
    
    # Load models if paths provided
    if rgb_model_path and os.path.exists(rgb_model_path):
        rgb_model.load_state_dict(torch.load(rgb_model_path, map_location=device))
        print(f"✓ Loaded RGB model from {rgb_model_path}")
    
    if rel_model_path and os.path.exists(rel_model_path):
        rel_model.load_state_dict(torch.load(rel_model_path, map_location=device))
        print(f"✓ Loaded Relational model from {rel_model_path}")
    
    rgb_model.eval()
    rel_model.eval()
    
    all_data = {
        'training': {
            'rgb': {'epochs': [], 'train_losses': [], 'val_errors': []},
            'relational': {'epochs': [], 'train_losses': [], 'val_errors': []}
        },
        'validation': {
            'rgb': {'predictions': [], 'ground_truth': [], 'errors': [], 'per_image': []},
            'relational': {'predictions': [], 'ground_truth': [], 'errors': [], 'per_image': []}
        },
        'test': {
            'rgb': {'predictions': [], 'ground_truth': [], 'errors': [], 'per_image': []},
            'relational': {'predictions': [], 'ground_truth': [], 'errors': [], 'per_image': []},
            'comparison': []
        },
        'statistics': {}
    }
    
    print("\n" + "="*80)
    print("EXTRACTING RAW DATA FROM VALIDATION SET")
    print("="*80)
    
    # VALIDATION SET - Detailed per-image data
    val_rgb_preds = []
    val_rel_preds = []
    val_gt = []
    val_rgb_errors = []
    val_rel_errors = []
    val_image_names = []
    
    with torch.no_grad():
        for batch_idx, (imgs, illums) in enumerate(tqdm(val_loader, desc="Validation")):
            imgs, illums = imgs.to(device), illums.to(device)
            
            rgb_pred = rgb_model(imgs)
            rel_pred = rel_model(imgs)
            
            # Normalize for angular error
            rgb_pred_norm = F.normalize(rgb_pred, p=2, dim=1)
            rel_pred_norm = F.normalize(rel_pred, p=2, dim=1)
            illums_norm = F.normalize(illums, p=2, dim=1)
            
            rgb_err = angular_error(rgb_pred_norm, illums_norm)
            rel_err = angular_error(rel_pred_norm, illums_norm)
            
            # Store all data
            for i in range(imgs.size(0)):
                global_idx = batch_idx * val_loader.batch_size + i
                img_name = f"val_{global_idx:04d}"  # Fallback name
                
                # Try to get actual image name if dataset has it
                if hasattr(val_loader.dataset, 'images') and global_idx < len(val_loader.dataset.images):
                    img_name = val_loader.dataset.images[global_idx]
                
                val_data = {
                    'image_index': global_idx,
                    'image_name': img_name,
                    'ground_truth_r': float(illums[i, 0].cpu().numpy()),
                    'ground_truth_g': float(illums[i, 1].cpu().numpy()),
                    'ground_truth_b': float(illums[i, 2].cpu().numpy()),
                    'ground_truth_normalized_r': float(illums_norm[i, 0].cpu().numpy()),
                    'ground_truth_normalized_g': float(illums_norm[i, 1].cpu().numpy()),
                    'ground_truth_normalized_b': float(illums_norm[i, 2].cpu().numpy()),
                    'rgb_pred_r': float(rgb_pred[i, 0].cpu().numpy()),
                    'rgb_pred_g': float(rgb_pred[i, 1].cpu().numpy()),
                    'rgb_pred_b': float(rgb_pred[i, 2].cpu().numpy()),
                    'rgb_pred_normalized_r': float(rgb_pred_norm[i, 0].cpu().numpy()),
                    'rgb_pred_normalized_g': float(rgb_pred_norm[i, 1].cpu().numpy()),
                    'rgb_pred_normalized_b': float(rgb_pred_norm[i, 2].cpu().numpy()),
                    'rgb_error_degrees': float(rgb_err[i].cpu().numpy()),
                    'relational_pred_r': float(rel_pred[i, 0].cpu().numpy()),
                    'relational_pred_g': float(rel_pred[i, 1].cpu().numpy()),
                    'relational_pred_b': float(rel_pred[i, 2].cpu().numpy()),
                    'relational_pred_normalized_r': float(rel_pred_norm[i, 0].cpu().numpy()),
                    'relational_pred_normalized_g': float(rel_pred_norm[i, 1].cpu().numpy()),
                    'relational_pred_normalized_b': float(rel_pred_norm[i, 2].cpu().numpy()),
                    'relational_error_degrees': float(rel_err[i].cpu().numpy()),
                    'error_difference': float(rel_err[i].cpu().numpy() - rgb_err[i].cpu().numpy()),
                }
                
                all_data['validation']['rgb']['per_image'].append({
                    'image_index': val_data['image_index'],
                    'image_name': val_data['image_name'],
                    'ground_truth': [val_data['ground_truth_r'], val_data['ground_truth_g'], val_data['ground_truth_b']],
                    'prediction': [val_data['rgb_pred_r'], val_data['rgb_pred_g'], val_data['rgb_pred_b']],
                    'prediction_normalized': [val_data['rgb_pred_normalized_r'], val_data['rgb_pred_normalized_g'], val_data['rgb_pred_normalized_b']],
                    'error_degrees': val_data['rgb_error_degrees']
                })
                
                all_data['validation']['relational']['per_image'].append({
                    'image_index': val_data['image_index'],
                    'image_name': val_data['image_name'],
                    'ground_truth': [val_data['ground_truth_r'], val_data['ground_truth_g'], val_data['ground_truth_b']],
                    'prediction': [val_data['relational_pred_r'], val_data['relational_pred_g'], val_data['relational_pred_b']],
                    'prediction_normalized': [val_data['relational_pred_normalized_r'], val_data['relational_pred_normalized_g'], val_data['relational_pred_normalized_b']],
                    'error_degrees': val_data['relational_error_degrees']
                })
                
                val_rgb_preds.append([val_data['rgb_pred_r'], val_data['rgb_pred_g'], val_data['rgb_pred_b']])
                val_rel_preds.append([val_data['relational_pred_r'], val_data['relational_pred_g'], val_data['relational_pred_b']])
                val_gt.append([val_data['ground_truth_r'], val_data['ground_truth_g'], val_data['ground_truth_b']])
                val_rgb_errors.append(val_data['rgb_error_degrees'])
                val_rel_errors.append(val_data['relational_error_degrees'])
                val_image_names.append(img_name)
    
    all_data['validation']['rgb']['predictions'] = val_rgb_preds
    all_data['validation']['rgb']['ground_truth'] = val_gt
    all_data['validation']['rgb']['errors'] = val_rgb_errors
    all_data['validation']['relational']['predictions'] = val_rel_preds
    all_data['validation']['relational']['ground_truth'] = val_gt
    all_data['validation']['relational']['errors'] = val_rel_errors
    
    print("\n" + "="*80)
    print("EXTRACTING RAW DATA FROM TEST SET")
    print("="*80)
    
    # TEST SET - Detailed per-image data
    test_rgb_preds = []
    test_rel_preds = []
    test_gt = []
    test_rgb_errors = []
    test_rel_errors = []
    test_image_names = []
    
    with torch.no_grad():
        for batch_idx, (imgs, illums) in enumerate(tqdm(test_loader, desc="Test")):
            imgs, illums = imgs.to(device), illums.to(device)
            
            rgb_pred = rgb_model(imgs)
            rel_pred = rel_model(imgs)
            
            # Normalize for angular error
            rgb_pred_norm = F.normalize(rgb_pred, p=2, dim=1)
            rel_pred_norm = F.normalize(rel_pred, p=2, dim=1)
            illums_norm = F.normalize(illums, p=2, dim=1)
            
            rgb_err = angular_error(rgb_pred_norm, illums_norm)
            rel_err = angular_error(rel_pred_norm, illums_norm)
            
            # Store all data
            for i in range(imgs.size(0)):
                global_idx = batch_idx * test_loader.batch_size + i
                img_name = f"test_{global_idx:04d}"  # Fallback name
                
                # Try to get actual image name if dataset has it
                if hasattr(test_loader.dataset, 'images') and global_idx < len(test_loader.dataset.images):
                    img_name = test_loader.dataset.images[global_idx]
                
                test_data = {
                    'image_index': global_idx,
                    'image_name': img_name,
                    'ground_truth_r': float(illums[i, 0].cpu().numpy()),
                    'ground_truth_g': float(illums[i, 1].cpu().numpy()),
                    'ground_truth_b': float(illums[i, 2].cpu().numpy()),
                    'ground_truth_normalized_r': float(illums_norm[i, 0].cpu().numpy()),
                    'ground_truth_normalized_g': float(illums_norm[i, 1].cpu().numpy()),
                    'ground_truth_normalized_b': float(illums_norm[i, 2].cpu().numpy()),
                    'rgb_pred_r': float(rgb_pred[i, 0].cpu().numpy()),
                    'rgb_pred_g': float(rgb_pred[i, 1].cpu().numpy()),
                    'rgb_pred_b': float(rgb_pred[i, 2].cpu().numpy()),
                    'rgb_pred_normalized_r': float(rgb_pred_norm[i, 0].cpu().numpy()),
                    'rgb_pred_normalized_g': float(rgb_pred_norm[i, 1].cpu().numpy()),
                    'rgb_pred_normalized_b': float(rgb_pred_norm[i, 2].cpu().numpy()),
                    'rgb_error_degrees': float(rgb_err[i].cpu().numpy()),
                    'relational_pred_r': float(rel_pred[i, 0].cpu().numpy()),
                    'relational_pred_g': float(rel_pred[i, 1].cpu().numpy()),
                    'relational_pred_b': float(rel_pred[i, 2].cpu().numpy()),
                    'relational_pred_normalized_r': float(rel_pred_norm[i, 0].cpu().numpy()),
                    'relational_pred_normalized_g': float(rel_pred_norm[i, 1].cpu().numpy()),
                    'relational_pred_normalized_b': float(rel_pred_norm[i, 2].cpu().numpy()),
                    'relational_error_degrees': float(rel_err[i].cpu().numpy()),
                    'error_difference': float(rel_err[i].cpu().numpy() - rgb_err[i].cpu().numpy()),
                }
                
                all_data['test']['rgb']['per_image'].append({
                    'image_index': test_data['image_index'],
                    'image_name': test_data['image_name'],
                    'ground_truth': [test_data['ground_truth_r'], test_data['ground_truth_g'], test_data['ground_truth_b']],
                    'prediction': [test_data['rgb_pred_r'], test_data['rgb_pred_g'], test_data['rgb_pred_b']],
                    'prediction_normalized': [test_data['rgb_pred_normalized_r'], test_data['rgb_pred_normalized_g'], test_data['rgb_pred_normalized_b']],
                    'error_degrees': test_data['rgb_error_degrees']
                })
                
                all_data['test']['relational']['per_image'].append({
                    'image_index': test_data['image_index'],
                    'image_name': test_data['image_name'],
                    'ground_truth': [test_data['ground_truth_r'], test_data['ground_truth_g'], test_data['ground_truth_b']],
                    'prediction': [test_data['relational_pred_r'], test_data['relational_pred_g'], test_data['relational_pred_b']],
                    'prediction_normalized': [test_data['relational_pred_normalized_r'], test_data['relational_pred_normalized_g'], test_data['relational_pred_normalized_b']],
                    'error_degrees': test_data['relational_error_degrees']
                })
                
                all_data['test']['comparison'].append(test_data)
                
                test_rgb_preds.append([test_data['rgb_pred_r'], test_data['rgb_pred_g'], test_data['rgb_pred_b']])
                test_rel_preds.append([test_data['relational_pred_r'], test_data['relational_pred_g'], test_data['relational_pred_b']])
                test_gt.append([test_data['ground_truth_r'], test_data['ground_truth_g'], test_data['ground_truth_b']])
                test_rgb_errors.append(test_data['rgb_error_degrees'])
                test_rel_errors.append(test_data['relational_error_degrees'])
                test_image_names.append(img_name)
    
    all_data['test']['rgb']['predictions'] = test_rgb_preds
    all_data['test']['rgb']['ground_truth'] = test_gt
    all_data['test']['rgb']['errors'] = test_rgb_errors
    all_data['test']['relational']['predictions'] = test_rel_preds
    all_data['test']['relational']['ground_truth'] = test_gt
    all_data['test']['relational']['errors'] = test_rel_errors
    
    # Calculate comprehensive statistics
    print("\n" + "="*80)
    print("CALCULATING STATISTICS")
    print("="*80)
    
    from scipy import stats
    
    # Validation statistics
    val_rgb_errors = np.array(val_rgb_errors)
    val_rel_errors = np.array(val_rel_errors)
    
    all_data['statistics']['validation'] = {
        'rgb': {
            'mean_error': float(np.mean(val_rgb_errors)),
            'median_error': float(np.median(val_rgb_errors)),
            'std_error': float(np.std(val_rgb_errors)),
            'min_error': float(np.min(val_rgb_errors)),
            'max_error': float(np.max(val_rgb_errors)),
            'percentiles': {
                '25th': float(np.percentile(val_rgb_errors, 25)),
                '50th': float(np.percentile(val_rgb_errors, 50)),
                '75th': float(np.percentile(val_rgb_errors, 75)),
                '90th': float(np.percentile(val_rgb_errors, 90)),
                '95th': float(np.percentile(val_rgb_errors, 95)),
                '99th': float(np.percentile(val_rgb_errors, 99))
            }
        },
        'relational': {
            'mean_error': float(np.mean(val_rel_errors)),
            'median_error': float(np.median(val_rel_errors)),
            'std_error': float(np.std(val_rel_errors)),
            'min_error': float(np.min(val_rel_errors)),
            'max_error': float(np.max(val_rel_errors)),
            'percentiles': {
                '25th': float(np.percentile(val_rel_errors, 25)),
                '50th': float(np.percentile(val_rel_errors, 50)),
                '75th': float(np.percentile(val_rel_errors, 75)),
                '90th': float(np.percentile(val_rel_errors, 90)),
                '95th': float(np.percentile(val_rel_errors, 95)),
                '99th': float(np.percentile(val_rel_errors, 99))
            }
        }
    }
    
    # Test statistics
    test_rgb_errors = np.array(test_rgb_errors)
    test_rel_errors = np.array(test_rel_errors)
    
    t_stat, p_value = stats.ttest_rel(test_rgb_errors, test_rel_errors)
    mean_diff = np.mean(test_rel_errors) - np.mean(test_rgb_errors)
    pooled_std = np.sqrt((np.std(test_rgb_errors)**2 + np.std(test_rel_errors)**2) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
    improvement = (np.mean(test_rgb_errors) - np.mean(test_rel_errors)) / np.mean(test_rgb_errors) * 100
    
    all_data['statistics']['test'] = {
        'rgb': {
            'mean_error': float(np.mean(test_rgb_errors)),
            'median_error': float(np.median(test_rgb_errors)),
            'std_error': float(np.std(test_rgb_errors)),
            'min_error': float(np.min(test_rgb_errors)),
            'max_error': float(np.max(test_rgb_errors)),
            'percentiles': {
                '25th': float(np.percentile(test_rgb_errors, 25)),
                '50th': float(np.percentile(test_rgb_errors, 50)),
                '75th': float(np.percentile(test_rgb_errors, 75)),
                '90th': float(np.percentile(test_rgb_errors, 90)),
                '95th': float(np.percentile(test_rgb_errors, 95)),
                '99th': float(np.percentile(test_rgb_errors, 99))
            }
        },
        'relational': {
            'mean_error': float(np.mean(test_rel_errors)),
            'median_error': float(np.median(test_rel_errors)),
            'std_error': float(np.std(test_rel_errors)),
            'min_error': float(np.min(test_rel_errors)),
            'max_error': float(np.max(test_rel_errors)),
            'percentiles': {
                '25th': float(np.percentile(test_rel_errors, 25)),
                '50th': float(np.percentile(test_rel_errors, 50)),
                '75th': float(np.percentile(test_rel_errors, 75)),
                '90th': float(np.percentile(test_rel_errors, 90)),
                '95th': float(np.percentile(test_rel_errors, 95)),
                '99th': float(np.percentile(test_rel_errors, 99))
            }
        },
        'comparison': {
            'mean_difference': float(mean_diff),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'improvement_percent': float(improvement),
            'significant': bool(p_value < 0.05)
        }
    }
    
    return all_data

def print_raw_data_summary(all_data):
    """Print comprehensive summary of all raw data"""
    
    print("\n" + "="*80)
    print("COMPLETE RAW DATA SUMMARY")
    print("="*80)
    
    # Validation Summary
    print("\n" + "-"*80)
    print("VALIDATION SET RESULTS")
    print("-"*80)
    print(f"\nRGB Model - Validation Set:")
    print(f"  Total images: {len(all_data['validation']['rgb']['errors'])}")
    print(f"  Mean error: {all_data['statistics']['validation']['rgb']['mean_error']:.6f}°")
    print(f"  Median error: {all_data['statistics']['validation']['rgb']['median_error']:.6f}°")
    print(f"  Std dev: {all_data['statistics']['validation']['rgb']['std_error']:.6f}°")
    print(f"  Min error: {all_data['statistics']['validation']['rgb']['min_error']:.6f}°")
    print(f"  Max error: {all_data['statistics']['validation']['rgb']['max_error']:.6f}°")
    
    print(f"\nRelational Model - Validation Set:")
    print(f"  Total images: {len(all_data['validation']['relational']['errors'])}")
    print(f"  Mean error: {all_data['statistics']['validation']['relational']['mean_error']:.6f}°")
    print(f"  Median error: {all_data['statistics']['validation']['relational']['median_error']:.6f}°")
    print(f"  Std dev: {all_data['statistics']['validation']['relational']['std_error']:.6f}°")
    print(f"  Min error: {all_data['statistics']['validation']['relational']['min_error']:.6f}°")
    print(f"  Max error: {all_data['statistics']['validation']['relational']['max_error']:.6f}°")
    
    # Test Summary
    print("\n" + "-"*80)
    print("TEST SET RESULTS")
    print("-"*80)
    print(f"\nRGB Model - Test Set:")
    print(f"  Total images: {len(all_data['test']['rgb']['errors'])}")
    print(f"  Mean error: {all_data['statistics']['test']['rgb']['mean_error']:.6f}°")
    print(f"  Median error: {all_data['statistics']['test']['rgb']['median_error']:.6f}°")
    print(f"  Std dev: {all_data['statistics']['test']['rgb']['std_error']:.6f}°")
    print(f"  Min error: {all_data['statistics']['test']['rgb']['min_error']:.6f}°")
    print(f"  Max error: {all_data['statistics']['test']['rgb']['max_error']:.6f}°")
    
    print(f"\nRelational Model - Test Set:")
    print(f"  Total images: {len(all_data['test']['relational']['errors'])}")
    print(f"  Mean error: {all_data['statistics']['test']['relational']['mean_error']:.6f}°")
    print(f"  Median error: {all_data['statistics']['test']['relational']['median_error']:.6f}°")
    print(f"  Std dev: {all_data['statistics']['test']['relational']['std_error']:.6f}°")
    print(f"  Min error: {all_data['statistics']['test']['relational']['min_error']:.6f}°")
    print(f"  Max error: {all_data['statistics']['test']['relational']['max_error']:.6f}°")
    
    print(f"\nComparison:")
    print(f"  Mean difference: {all_data['statistics']['test']['comparison']['mean_difference']:.6f}°")
    print(f"  Improvement: {all_data['statistics']['test']['comparison']['improvement_percent']:.2f}%")
    print(f"  t-statistic: {all_data['statistics']['test']['comparison']['t_statistic']:.6f}")
    print(f"  p-value: {all_data['statistics']['test']['comparison']['p_value']:.6f}")
    print(f"  Significant: {all_data['statistics']['test']['comparison']['significant']}")
    
    # Print first 10 test images with full details
    print("\n" + "-"*80)
    print("FIRST 10 TEST IMAGES - COMPLETE RAW DATA")
    print("-"*80)
    for i in range(min(10, len(all_data['test']['comparison']))):
        data = all_data['test']['comparison'][i]
        print(f"\nImage {i+1}: {data['image_name']}")
        print(f"  Ground Truth (raw):        [{data['ground_truth_r']:.8f}, {data['ground_truth_g']:.8f}, {data['ground_truth_b']:.8f}]")
        print(f"  Ground Truth (normalized): [{data['ground_truth_normalized_r']:.8f}, {data['ground_truth_normalized_g']:.8f}, {data['ground_truth_normalized_b']:.8f}]")
        print(f"  RGB Pred (raw):            [{data['rgb_pred_r']:.8f}, {data['rgb_pred_g']:.8f}, {data['rgb_pred_b']:.8f}]")
        print(f"  RGB Pred (normalized):     [{data['rgb_pred_normalized_r']:.8f}, {data['rgb_pred_normalized_g']:.8f}, {data['rgb_pred_normalized_b']:.8f}]")
        print(f"  RGB Error:                 {data['rgb_error_degrees']:.6f}°")
        print(f"  Relational Pred (raw):     [{data['relational_pred_r']:.8f}, {data['relational_pred_g']:.8f}, {data['relational_pred_b']:.8f}]")
        print(f"  Relational Pred (normalized): [{data['relational_pred_normalized_r']:.8f}, {data['relational_pred_normalized_g']:.8f}, {data['relational_pred_normalized_b']:.8f}]")
        print(f"  Relational Error:           {data['relational_error_degrees']:.6f}°")
        print(f"  Error Difference:          {data['error_difference']:.6f}°")

def save_raw_data(all_data, output_dir='simplecube_raw_data_export'):
    """Save all raw data to files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON (complete data)
    json_path = os.path.join(output_dir, 'complete_raw_data.json')
    with open(json_path, 'w') as f:
        json.dump(all_data, f, indent=2)
    print(f"\n✓ Saved complete data to {json_path}")
    
    # Save CSV files for easy analysis
    # Test set comparison
    test_df = pd.DataFrame(all_data['test']['comparison'])
    test_csv = os.path.join(output_dir, 'test_set_comparison.csv')
    test_df.to_csv(test_csv, index=False)
    print(f"✓ Saved test comparison to {test_csv}")
    
    # Validation RGB
    val_rgb_df = pd.DataFrame(all_data['validation']['rgb']['per_image'])
    val_rgb_csv = os.path.join(output_dir, 'validation_rgb_per_image.csv')
    val_rgb_df.to_csv(val_rgb_csv, index=False)
    print(f"✓ Saved validation RGB to {val_rgb_csv}")
    
    # Validation Relational
    val_rel_df = pd.DataFrame(all_data['validation']['relational']['per_image'])
    val_rel_csv = os.path.join(output_dir, 'validation_relational_per_image.csv')
    val_rel_df.to_csv(val_rel_csv, index=False)
    print(f"✓ Saved validation Relational to {val_rel_csv}")
    
    # Test RGB
    test_rgb_df = pd.DataFrame(all_data['test']['rgb']['per_image'])
    test_rgb_csv = os.path.join(output_dir, 'test_rgb_per_image.csv')
    test_rgb_df.to_csv(test_rgb_csv, index=False)
    print(f"✓ Saved test RGB to {test_rgb_csv}")
    
    # Test Relational
    test_rel_df = pd.DataFrame(all_data['test']['relational']['per_image'])
    test_rel_csv = os.path.join(output_dir, 'test_relational_per_image.csv')
    test_rel_df.to_csv(test_rel_csv, index=False)
    print(f"✓ Saved test Relational to {test_rel_csv}")
    
    # Statistics summary
    stats_df = pd.DataFrame({
        'metric': ['mean_error', 'median_error', 'std_error', 'min_error', 'max_error'],
        'validation_rgb': [
            all_data['statistics']['validation']['rgb']['mean_error'],
            all_data['statistics']['validation']['rgb']['median_error'],
            all_data['statistics']['validation']['rgb']['std_error'],
            all_data['statistics']['validation']['rgb']['min_error'],
            all_data['statistics']['validation']['rgb']['max_error']
        ],
        'validation_relational': [
            all_data['statistics']['validation']['relational']['mean_error'],
            all_data['statistics']['validation']['relational']['median_error'],
            all_data['statistics']['validation']['relational']['std_error'],
            all_data['statistics']['validation']['relational']['min_error'],
            all_data['statistics']['validation']['relational']['max_error']
        ],
        'test_rgb': [
            all_data['statistics']['test']['rgb']['mean_error'],
            all_data['statistics']['test']['rgb']['median_error'],
            all_data['statistics']['test']['rgb']['std_error'],
            all_data['statistics']['test']['rgb']['min_error'],
            all_data['statistics']['test']['rgb']['max_error']
        ],
        'test_relational': [
            all_data['statistics']['test']['relational']['mean_error'],
            all_data['statistics']['test']['relational']['median_error'],
            all_data['statistics']['test']['relational']['std_error'],
            all_data['statistics']['test']['relational']['min_error'],
            all_data['statistics']['test']['relational']['max_error']
        ]
    })
    stats_csv = os.path.join(output_dir, 'statistics_summary.csv')
    stats_df.to_csv(stats_csv, index=False)
    print(f"✓ Saved statistics summary to {stats_csv}")

# Main execution (for notebook use)
if __name__ == "__main__":
    print("This script is designed to be run from within the notebook environment.")
    print("It requires the models, datasets, and loaders to be already defined.")
    print("\nTo use in notebook, run:")
    print("  from export_raw_data import export_all_raw_data, print_raw_data_summary, save_raw_data")
    print("  all_data = export_all_raw_data(rgb_model, rel_model, train_loader, val_loader, test_loader, device)")
    print("  print_raw_data_summary(all_data)")
    print("  save_raw_data(all_data)")

