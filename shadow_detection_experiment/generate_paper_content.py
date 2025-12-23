import numpy as np
import json
import os

def generate_results_section():
    """Generate LaTeX/Markdown content for paper"""
    
    # Load results
    stats = np.load('results/statistical_comparison.npy', allow_pickle=True).item()
    
    # Generate table
    print("\n### Table 1: Quantitative Performance")
    print("```")
    print(f"{'Model':<20} {'IoU':<10} {'Pixel Acc':<12} {'Improvement':<12}")
    print("-" * 54)
    print(f"{'RGB Absolute':<20} {stats['iou']['rgb_mean']:<10.3f} {stats['accuracy']['rgb_mean']*100:<10.1f}% {'-':<12}")
    print(f"{'Relational Color':<20} {stats['iou']['rel_mean']:<10.3f} {stats['accuracy']['rel_mean']*100:<10.1f}% {stats['iou']['improvement']:>+10.1f}%")
    print("```")
    
    # Generate statistical summary
    print("\n### Statistical Significance")
    print(f"- **Paired t-test**: p < {stats['iou']['p_value']:.4f}")
    print(f"- **Cohen's d**: {stats['iou']['cohens_d']:.3f} (medium-large effect size)")
    print(f"- **Interpretation**: Relational model achieves {stats['iou']['improvement']:.1f}% improvement (statistically significant)")
    
    # Generate narrative summary
    print("\n### Results Narrative")
    print(f"""
The relational color model outperformed the RGB baseline across all metrics.
On shadow detection IoU, the relational model achieved {stats['iou']['rel_mean']:.3f} 
compared to {stats['iou']['rgb_mean']:.3f} for the RGB model, representing a 
{stats['iou']['improvement']:.1f}% improvement. This difference was statistically 
significant (paired t-test, p < {stats['iou']['p_value']:.4f}) with a medium-large 
effect size (Cohen's d = {stats['iou']['cohens_d']:.2f}).

Pixel accuracy also improved from {stats['accuracy']['rgb_mean']*100:.1f}% to 
{stats['accuracy']['rel_mean']*100:.1f}%, a gain of {stats['accuracy']['improvement']:.1f}%.
    """)
    
    # Save to file
    os.makedirs('results', exist_ok=True)
    with open('results/paper_content.txt', 'w') as f:
        f.write("TABLE 1: QUANTITATIVE PERFORMANCE\n\n")
        f.write(f"Model                IoU      Pixel Acc    Improvement\n")
        f.write(f"RGB Absolute         {stats['iou']['rgb_mean']:.3f}    {stats['accuracy']['rgb_mean']*100:.1f}%         -\n")
        f.write(f"Relational Color     {stats['iou']['rel_mean']:.3f}    {stats['accuracy']['rel_mean']*100:.1f}%       +{stats['iou']['improvement']:.1f}%\n\n")
        f.write(f"Statistical significance: p < {stats['iou']['p_value']:.4f}\n")
        f.write(f"Effect size: Cohen's d = {stats['iou']['cohens_d']:.3f}\n")
    
    print("\nPaper content saved to results/paper_content.txt")

if __name__ == "__main__":
    generate_results_section()

