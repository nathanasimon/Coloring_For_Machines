import torch
import numpy as np
from scipy import stats
from dataset import get_dataloaders
from models.rgb_model import RGBShadowDetector
from models.relational_model import RelationalShadowDetector
import matplotlib.pyplot as plt
import seaborn as sns
import os

def compute_metrics(pred, target, threshold=0.5):
    """Compute multiple metrics"""
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    # IoU
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection
    iou = (intersection + 1e-8) / (union + 1e-8)
    
    # Pixel Accuracy
    correct = (pred_binary == target_binary).sum()
    total = target_binary.numel()
    accuracy = correct / total
    
    # Precision and Recall
    tp = (pred_binary * target_binary).sum()
    fp = (pred_binary * (1 - target_binary)).sum()
    fn = ((1 - pred_binary) * target_binary).sum()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    return {
        'iou': iou.item(),
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }

def evaluate_model(model, dataloader, device):
    """Evaluate model on entire dataset"""
    model.eval()
    all_metrics = []
    
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            
            # Compute metrics for each sample
            for i in range(images.size(0)):
                metrics = compute_metrics(outputs[i:i+1], masks[i:i+1])
                all_metrics.append(metrics)
    
    # Aggregate metrics
    aggregated = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        aggregated[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'values': values
        }
    
    return aggregated

def statistical_comparison(rgb_metrics, rel_metrics):
    """
    Perform statistical tests
    Returns: p-values and effect sizes
    """
    results = {}
    
    for metric in ['iou', 'accuracy', 'precision', 'recall', 'f1']:
        rgb_vals = rgb_metrics[metric]['values']
        rel_vals = rel_metrics[metric]['values']
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(rel_vals, rgb_vals)
        
        # Cohen's d effect size
        mean_diff = np.mean(rel_vals) - np.mean(rgb_vals)
        pooled_std = np.sqrt((np.std(rgb_vals)**2 + np.std(rel_vals)**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results[metric] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'rgb_mean': np.mean(rgb_vals),
            'rel_mean': np.mean(rel_vals),
            'improvement': (np.mean(rel_vals) - np.mean(rgb_vals)) / np.mean(rgb_vals) * 100 if np.mean(rgb_vals) > 0 else 0
        }
    
    return results

def main():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Load models
    rgb_model = RGBShadowDetector().to(device)
    rgb_model.load_state_dict(torch.load('models/rgb_best.pth', map_location=device))
    
    rel_model = RelationalShadowDetector().to(device)
    rel_model.load_state_dict(torch.load('models/relational_best.pth', map_location=device))
    
    # Get test dataloader
    _, _, test_loader = get_dataloaders('data/SBU/SBUgray', batch_size=8)
    
    # Evaluate both models
    print("Evaluating RGB model...")
    rgb_metrics = evaluate_model(rgb_model, test_loader, device)
    
    print("Evaluating Relational model...")
    rel_metrics = evaluate_model(rel_model, test_loader, device)
    
    # Statistical comparison
    print("\nPerforming statistical tests...")
    stats_results = statistical_comparison(rgb_metrics, rel_metrics)
    
    # Print results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    print(f"\n{'Metric':<15} {'RGB':<10} {'Relational':<10} {'Improvement':<12} {'p-value':<10} {'Cohen\'s d':<10}")
    print("-"*70)
    
    for metric in ['iou', 'accuracy', 'precision', 'recall', 'f1']:
        rgb_mean = stats_results[metric]['rgb_mean']
        rel_mean = stats_results[metric]['rel_mean']
        improvement = stats_results[metric]['improvement']
        p_value = stats_results[metric]['p_value']
        cohens_d = stats_results[metric]['cohens_d']
        
        print(f"{metric.upper():<15} {rgb_mean:<10.4f} {rel_mean:<10.4f} {improvement:>+10.2f}% {p_value:<10.4f} {cohens_d:<10.3f}")
    
    # Save results
    os.makedirs('results', exist_ok=True)
    np.save('results/statistical_comparison.npy', stats_results)
    
    return stats_results

if __name__ == "__main__":
    main()

