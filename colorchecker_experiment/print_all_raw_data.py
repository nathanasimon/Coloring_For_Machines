"""
Print All Raw Training and Testing Data
=======================================
Run this script to print ALL raw data to console.
This should be run AFTER training is complete in the notebook.
"""

# This script should be run from within the notebook environment
# where all models, loaders, and variables are already defined.

def print_all_raw_data():
    """Print all raw data - designed to be called from notebook"""
    
    from export_raw_data import export_all_raw_data, print_raw_data_summary
    
    print("\n" + "="*100)
    print("EXPORTING AND PRINTING ALL RAW DATA")
    print("="*100)
    
    # Export all data
    all_data = export_all_raw_data(
        rgb_model, 
        rel_model, 
        train_loader, 
        val_loader, 
        test_loader, 
        device,
        rgb_model_path='RGBModel_best.pth',
        rel_model_path='RelationalModel_best.pth'
    )
    
    # Print comprehensive summary
    print_raw_data_summary(all_data)
    
    # Print ALL test images with complete details
    print("\n" + "="*100)
    print("ALL TEST IMAGES - COMPLETE RAW DATA")
    print("="*100)
    for i, data in enumerate(all_data['test']['comparison']):
        print(f"\n{'='*100}")
        print(f"TEST IMAGE {i+1}/{len(all_data['test']['comparison'])}: {data['image_name']}")
        print(f"{'='*100}")
        print(f"GROUND TRUTH:")
        print(f"  Raw RGB:        [{data['ground_truth_r']:.10f}, {data['ground_truth_g']:.10f}, {data['ground_truth_b']:.10f}]")
        print(f"  Normalized RGB: [{data['ground_truth_normalized_r']:.10f}, {data['ground_truth_normalized_g']:.10f}, {data['ground_truth_normalized_b']:.10f}]")
        print(f"\nRGB MODEL PREDICTION:")
        print(f"  Raw RGB:        [{data['rgb_pred_r']:.10f}, {data['rgb_pred_g']:.10f}, {data['rgb_pred_b']:.10f}]")
        print(f"  Normalized RGB: [{data['rgb_pred_normalized_r']:.10f}, {data['rgb_pred_normalized_g']:.10f}, {data['rgb_pred_normalized_b']:.10f}]")
        print(f"  Angular Error:  {data['rgb_error_degrees']:.10f}°")
        print(f"\nRELATIONAL MODEL PREDICTION:")
        print(f"  Raw RGB:        [{data['relational_pred_r']:.10f}, {data['relational_pred_g']:.10f}, {data['relational_pred_b']:.10f}]")
        print(f"  Normalized RGB: [{data['relational_pred_normalized_r']:.10f}, {data['relational_pred_normalized_g']:.10f}, {data['relational_pred_normalized_b']:.10f}]")
        print(f"  Angular Error:  {data['relational_error_degrees']:.10f}°")
        print(f"\nCOMPARISON:")
        print(f"  Error Difference (Relational - RGB): {data['error_difference']:.10f}°")
        print(f"  RGB Better: {data['rgb_error_degrees'] < data['relational_error_degrees']}")
        print(f"  Relational Better: {data['relational_error_degrees'] < data['rgb_error_degrees']}")
    
    # Print ALL validation images
    print("\n" + "="*100)
    print("ALL VALIDATION IMAGES - COMPLETE RAW DATA")
    print("="*100)
    for i, data in enumerate(all_data['validation']['rgb']['per_image']):
        rel_data = all_data['validation']['relational']['per_image'][i]
        print(f"\n{'='*100}")
        print(f"VALIDATION IMAGE {i+1}/{len(all_data['validation']['rgb']['per_image'])}: {data['image_name']}")
        print(f"{'='*100}")
        print(f"GROUND TRUTH:")
        print(f"  Raw RGB:        {data['ground_truth']}")
        print(f"  Normalized RGB: {data['prediction_normalized']}")
        print(f"\nRGB MODEL:")
        print(f"  Raw Prediction:        {data['prediction']}")
        print(f"  Normalized Prediction: {data['prediction_normalized']}")
        print(f"  Angular Error:          {data['error_degrees']:.10f}°")
        print(f"\nRELATIONAL MODEL:")
        print(f"  Raw Prediction:        {rel_data['prediction']}")
        print(f"  Normalized Prediction: {rel_data['prediction_normalized']}")
        print(f"  Angular Error:          {rel_data['error_degrees']:.10f}°")
    
    # Print complete error arrays
    print("\n" + "="*100)
    print("COMPLETE ERROR ARRAYS")
    print("="*100)
    print(f"\nVALIDATION SET - RGB ERRORS (all {len(all_data['validation']['rgb']['errors'])} values):")
    for i, err in enumerate(all_data['validation']['rgb']['errors']):
        print(f"  [{i:4d}] {err:.10f}°")
    
    print(f"\nVALIDATION SET - RELATIONAL ERRORS (all {len(all_data['validation']['relational']['errors'])} values):")
    for i, err in enumerate(all_data['validation']['relational']['errors']):
        print(f"  [{i:4d}] {err:.10f}°")
    
    print(f"\nTEST SET - RGB ERRORS (all {len(all_data['test']['rgb']['errors'])} values):")
    for i, err in enumerate(all_data['test']['rgb']['errors']):
        print(f"  [{i:4d}] {err:.10f}°")
    
    print(f"\nTEST SET - RELATIONAL ERRORS (all {len(all_data['test']['relational']['errors'])} values):")
    for i, err in enumerate(all_data['test']['relational']['errors']):
        print(f"  [{i:4d}] {err:.10f}°")
    
    # Print all predictions
    print("\n" + "="*100)
    print("ALL PREDICTIONS - RAW VALUES")
    print("="*100)
    print(f"\nTEST SET - RGB PREDICTIONS (all {len(all_data['test']['rgb']['predictions'])} predictions):")
    for i, pred in enumerate(all_data['test']['rgb']['predictions']):
        print(f"  [{i:4d}] [{pred[0]:.10f}, {pred[1]:.10f}, {pred[2]:.10f}]")
    
    print(f"\nTEST SET - RELATIONAL PREDICTIONS (all {len(all_data['test']['relational']['predictions'])} predictions):")
    for i, pred in enumerate(all_data['test']['relational']['predictions']):
        print(f"  [{i:4d}] [{pred[0]:.10f}, {pred[1]:.10f}, {pred[2]:.10f}]")
    
    print(f"\nTEST SET - GROUND TRUTH (all {len(all_data['test']['rgb']['ground_truth'])} values):")
    for i, gt in enumerate(all_data['test']['rgb']['ground_truth']):
        print(f"  [{i:4d}] [{gt[0]:.10f}, {gt[1]:.10f}, {gt[2]:.10f}]")
    
    print("\n" + "="*100)
    print("✓ ALL RAW DATA PRINTED")
    print("="*100)
    
    return all_data

# For notebook use
if __name__ == "__main__":
    print("Run this from the notebook after training:")
    print("  from print_all_raw_data import print_all_raw_data")
    print("  all_data = print_all_raw_data()")

