"""
Illuminant Estimation Visualization
====================================
This script shows what illuminant estimation actually does:
1. An image under neutral white light (ground truth)
2. The same image under different colored lights (tungsten, daylight, fluorescent)
3. How knowing the illuminant lets you correct the image back to neutral

Run this script directly:
    python visualize_illuminant_estimation.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# Path to SimpleCube++ dataset
# SimpleCube++ dataset directory
# Can be set via environment variable or will search common locations
SIMPLE_CUBE_DIR = os.environ.get('SIMPLE_CUBE_DIR', None)
if SIMPLE_CUBE_DIR is None:
    # Try common locations
    possible_paths = [
        'SimpleCube++',
        '../SimpleCube++',
        os.path.join(os.path.dirname(__file__), '..', 'SimpleCube++'),
    ]
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path) and os.path.exists(os.path.join(abs_path, 'train')):
            SIMPLE_CUBE_DIR = abs_path
            break

def load_bright_image():
    """Load a good example image from SimpleCube++ dataset."""
    if SIMPLE_CUBE_DIR is None or not os.path.exists(SIMPLE_CUBE_DIR):
        print("Warning: SimpleCube++ dataset not found, using synthetic image")
        img = np.ones((300, 400, 3)) * 0.5
        img[50:150, 50:150] = [0.9, 0.2, 0.2]  # Red
        img[50:150, 200:300] = [0.2, 0.8, 0.2]  # Green
        img[150:250, 50:150] = [0.2, 0.2, 0.9]  # Blue
        img[150:250, 200:300] = [1.0, 1.0, 1.0]  # White
        return img
    
    # Try train directory first
    train_dir = os.path.join(SIMPLE_CUBE_DIR, "train", "PNG")
    test_dir = os.path.join(SIMPLE_CUBE_DIR, "test", "PNG")
    
    # Use a specific good example image: monument scene (good visual interest)
    preferred_image = "00_0347.png"
    
    # Try preferred image first
    for img_dir in [train_dir, test_dir]:
        preferred_path = os.path.join(img_dir, preferred_image)
        if os.path.exists(preferred_path):
            print(f"Using preferred example image: {preferred_image}")
            img = Image.open(preferred_path).convert("RGB")
            img = img.resize((400, 300))
            return np.array(img).astype(np.float32) / 255.0
    
    # Fallback: find brightest image
    img_dirs = []
    if os.path.exists(train_dir):
        img_dirs.append(train_dir)
    if os.path.exists(test_dir):
        img_dirs.append(test_dir)
    
    if not img_dirs:
        print("Warning: SimpleCube++ dataset not found, using synthetic image")
        img = np.ones((300, 400, 3)) * 0.5
        img[50:150, 50:150] = [0.9, 0.2, 0.2]  # Red
        img[50:150, 200:300] = [0.2, 0.8, 0.2]  # Green
        img[150:250, 50:150] = [0.2, 0.2, 0.9]  # Blue
        img[150:250, 200:300] = [1.0, 1.0, 1.0]  # White
        return img
    
    # Get all available images
    all_img_files = []
    for img_dir in img_dirs:
        if os.path.exists(img_dir):
            img_files = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".png")]
            all_img_files.extend(img_files)
    
    if not all_img_files:
        print("Warning: No images found, using synthetic image")
        img = np.ones((300, 400, 3)) * 0.5
        img[50:150, 50:150] = [0.9, 0.2, 0.2]  # Red
        img[50:150, 200:300] = [0.2, 0.8, 0.2]  # Green
        img[150:250, 50:150] = [0.2, 0.2, 0.9]  # Blue
        img[150:250, 200:300] = [1.0, 1.0, 1.0]  # White
        return img
    
    # Check brightness of multiple images and pick the brightest
    brightest_img = None
    max_brightness = 0
    brightest_path = None
    
    # Check up to 50 images to find a bright one
    for img_path in all_img_files[:50]:
        try:
            img = Image.open(img_path).convert("RGB")
            img_array = np.array(img).astype(np.float32) / 255.0
            # Calculate average brightness
            brightness = img_array.mean()
            if brightness > max_brightness:
                max_brightness = brightness
                brightest_img = img_array
                brightest_path = img_path
        except Exception as e:
            continue
    
    if brightest_img is not None:
        # Resize to reasonable size for visualization
        img_pil = Image.fromarray((brightest_img * 255).astype(np.uint8))
        img_pil = img_pil.resize((400, 300))
        img_array = np.array(img_pil).astype(np.float32) / 255.0
        print(f"Selected bright image: {os.path.basename(brightest_path)} (avg brightness: {max_brightness:.3f})")
        return img_array
    
    # Fallback: use first image
    img = Image.open(all_img_files[0]).convert("RGB")
    img = img.resize((400, 300))
    return np.array(img).astype(np.float32) / 255.0

def apply_illuminant(img, illuminant):
    """
    Simulate what a camera captures under a colored light.
    
    The key insight: Camera RGB = Object Color × Illuminant Color
    
    Under neutral white light [1, 1, 1], colors appear as they "truly" are.
    Under tungsten [1.2, 0.9, 0.6], everything shifts warm/orange.
    Under daylight [0.8, 0.9, 1.2], everything shifts cool/blue.
    """
    result = img.copy()
    result[:,:,0] *= illuminant[0]  # Red channel
    result[:,:,1] *= illuminant[1]  # Green channel
    result[:,:,2] *= illuminant[2]  # Blue channel
    return np.clip(result, 0, 1)

def correct_illuminant(img, illuminant):
    """
    Correct an image by dividing out the illuminant.
    
    If we KNOW the illuminant, we can undo its effect:
    Corrected = Camera RGB / Illuminant
    
    This recovers (approximately) the original object colors.
    """
    result = img.copy()
    result[:,:,0] /= illuminant[0]
    result[:,:,1] /= illuminant[1]
    result[:,:,2] /= illuminant[2]
    return np.clip(result, 0, 1)

# Define some illuminants
illuminants = {
    'Neutral (white light)': [1.0, 1.0, 1.0],
    'Tungsten (warm/orange)': [1.3, 1.0, 0.7],
    'Daylight (cool/blue)': [0.85, 0.95, 1.2],
    'Fluorescent (greenish)': [0.9, 1.1, 0.9],
}

# Load a real image from SimpleCube++ dataset
print("Loading image from SimpleCube++ dataset...")
scene = load_bright_image()

# ============================================
# FIGURE 1: Same scene under different lights
# ============================================
print("Generating Figure 1: Same scene under different illuminants...")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, (name, illum) in enumerate(illuminants.items()):
    img_under_light = apply_illuminant(scene, illum)
    axes[idx].imshow(img_under_light)
    axes[idx].set_title(f'{name}\nIlluminant RGB: {illum}', fontsize=11)
    axes[idx].axis('off')

fig.suptitle('The Same Scene Under Different Illuminants\n(This is what the camera captures)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('illuminants_comparison.png', dpi=150, bbox_inches='tight')
print("  Saved: illuminants_comparison.png")
plt.show()

# ============================================
# FIGURE 2: The correction process
# ============================================
print("Generating Figure 2: Correction process...")
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# Take the tungsten-lit image as our example
tungsten_illum = [1.3, 1.0, 0.7]
img_tungsten = apply_illuminant(scene, tungsten_illum)

# Show the process
axes[0].imshow(scene)
axes[0].set_title('Ground Truth\n(Under neutral white light)', fontsize=10)
axes[0].axis('off')

axes[1].imshow(img_tungsten)
axes[1].set_title(f'Camera Capture\n(Under tungsten light {tungsten_illum})', fontsize=10)
axes[1].axis('off')

# Add arrow annotation
axes[2].text(0.5, 0.5, f'Model predicts:\nIlluminant ≈ {tungsten_illum}\n\n→ Divide out\nthe illuminant', 
             ha='center', va='center', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[2].axis('off')
axes[2].set_title('Illuminant Estimation', fontsize=10)

# Corrected image
img_corrected = correct_illuminant(img_tungsten, tungsten_illum)
axes[3].imshow(img_corrected)
axes[3].set_title('Corrected Image\n(Illuminant removed)', fontsize=10)
axes[3].axis('off')

fig.suptitle('What Illuminant Estimation Does: Predict the Light Color, Then Correct For It', 
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('correction_process.png', dpi=150, bbox_inches='tight')
print("  Saved: correction_process.png")
plt.show()

# ============================================
# FIGURE 3: Why this is hard (the ambiguity)
# ============================================
print("Generating Figure 3: Ambiguity problem...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Use the same image for both scenarios to demonstrate the ambiguity
# Load the preferred image
preferred_image = "00_0347.png"

if SIMPLE_CUBE_DIR is None or not os.path.exists(SIMPLE_CUBE_DIR):
    # Fallback to synthetic
    neutral_scene = np.ones((150, 150, 3)) * 0.7
    warm_light = [1.2, 1.0, 0.8]
    scenario_a = apply_illuminant(neutral_scene, warm_light)
    warm_scene = np.ones((150, 150, 3))
    warm_scene[:,:] = [0.84, 0.70, 0.56]
    neutral_light = [1.0, 1.0, 1.0]
    scenario_b = apply_illuminant(warm_scene, neutral_light)
else:
    train_dir = os.path.join(SIMPLE_CUBE_DIR, "train", "PNG")
    test_dir = os.path.join(SIMPLE_CUBE_DIR, "test", "PNG")
    
    img_path = None
    for img_dir in [train_dir, test_dir]:
        candidate_path = os.path.join(img_dir, preferred_image)
        if os.path.exists(candidate_path):
            img_path = candidate_path
            break

    if img_path:
        # Load the same image for both scenarios
        img = Image.open(img_path).convert("RGB")
        img_array = np.array(img).astype(np.float32) / 255.0
        # Resize for the ambiguity figure
        img_pil = Image.fromarray((img_array * 255).astype(np.uint8)).resize((150, 150))
        img_array = np.array(img_pil).astype(np.float32) / 255.0
        
        # Scenario A: Same image under warm light
        warm_light = [1.2, 1.0, 0.8]
        scenario_a = apply_illuminant(img_array, warm_light)
        
        # Scenario B: Create a warm-tinted version of the same image under neutral light
        # This simulates a naturally warm-colored scene under white light
        warm_tinted_scene = img_array.copy()
        warm_tinted_scene[:,:,0] *= 1.15  # Boost red
        warm_tinted_scene[:,:,2] *= 0.85  # Reduce blue
        warm_tinted_scene = np.clip(warm_tinted_scene, 0, 1)
        neutral_light = [1.0, 1.0, 1.0]
        scenario_b = apply_illuminant(warm_tinted_scene, neutral_light)
    else:
        # Fallback to synthetic
        neutral_scene = np.ones((150, 150, 3)) * 0.7
        warm_light = [1.2, 1.0, 0.8]
        scenario_a = apply_illuminant(neutral_scene, warm_light)
        warm_scene = np.ones((150, 150, 3))
        warm_scene[:,:] = [0.84, 0.70, 0.56]
        neutral_light = [1.0, 1.0, 1.0]
        scenario_b = apply_illuminant(warm_scene, neutral_light)

axes[0].imshow(scenario_a)
axes[0].set_title(f'Real image under warm light\nIlluminant: {warm_light}\nCamera sees: ~{[round(x,2) for x in scenario_a[75,75]]}', 
                  fontsize=10)
axes[0].axis('off')

axes[1].imshow(scenario_b)
axes[1].set_title(f'Real image under neutral light\nIlluminant: {neutral_light}\nCamera sees: ~{[round(x,2) for x in scenario_b[75,75]]}', 
                  fontsize=10)
axes[1].axis('off')

axes[2].text(0.5, 0.5, 
             'THE PROBLEM:\n\n'
             'These produce nearly\nidentical RGB values!\n\n'
             'The camera cannot tell:\n'
             '"Is this a gray thing\nunder yellow light?"\n\n'
             'OR\n\n'
             '"Is this a yellow thing\nunder white light?"', 
             ha='center', va='center', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
axes[2].axis('off')

fig.suptitle('The Fundamental Ambiguity: Same RGB, Different Scenes', 
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('ambiguity_problem.png', dpi=150, bbox_inches='tight')
print("  Saved: ambiguity_problem.png")
plt.show()

# ============================================
# Summary
# ============================================
print("\n" + "="*60)
print("SUMMARY: What the models are predicting")
print("="*60)
print("""
The GROUND TRUTH is the RGB color of the light source:
  - Tungsten lamp: ~[1.3, 1.0, 0.7] (warm, orange-ish)
  - Daylight:      ~[0.85, 0.95, 1.2] (cool, blue-ish)
  - Neutral:       ~[1.0, 1.0, 1.0] (white)

The MODEL looks at a photograph and outputs THREE NUMBERS:
its guess at [R, G, B] of the illuminant.

WHY THIS MATTERS:
If you know the illuminant, you can correct the image.
Your phone does this automatically (white balance).

WHY THIS IS HARD:
The camera only sees: Object Color × Light Color
It can't tell if yellowness comes from the object or the light.
That's why relational features help: they look at the WHOLE SCENE
to figure out what's the light vs what's the objects.
""")
print("="*60)
print("\nAll images saved:")
print("  - illuminants_comparison.png")
print("  - correction_process.png") 
print("  - ambiguity_problem.png")
print("\nDone!")

