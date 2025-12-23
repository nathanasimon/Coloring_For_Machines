"""
Create a synthetic shadow dataset for testing/demonstration
This generates images with synthetic shadows for experimentation
"""
import numpy as np
from PIL import Image
import os
from pathlib import Path

def create_synthetic_shadow_image(size=(256, 256), seed=None):
    """Create a synthetic image with a shadow"""
    if seed is not None:
        np.random.seed(seed)
    
    # Create base image (simulate a scene)
    img = np.random.randint(50, 200, (*size, 3), dtype=np.uint8)
    
    # Add some structure (simulate objects)
    center_x, center_y = size[1] // 2, size[0] // 2
    y, x = np.ogrid[:size[0], :size[1]]
    
    # Create circular object
    mask_circle = (x - center_x)**2 + (y - center_y)**2 < (size[0]//4)**2
    img[mask_circle] = np.random.randint(100, 255, (mask_circle.sum(), 3))
    
    # Create shadow region (elliptical shadow)
    shadow_center_x = center_x + np.random.randint(-50, 50)
    shadow_center_y = center_y + np.random.randint(50, 150)
    shadow_a = np.random.randint(30, 80)
    shadow_b = np.random.randint(50, 120)
    shadow_angle = np.random.uniform(0, np.pi/4)
    
    # Create elliptical shadow mask
    cos_a = np.cos(shadow_angle)
    sin_a = np.sin(shadow_angle)
    dx = x - shadow_center_x
    dy = y - shadow_center_y
    shadow_mask = ((dx * cos_a + dy * sin_a)**2 / shadow_a**2 + 
                   (dx * -sin_a + dy * cos_a)**2 / shadow_b**2) < 1
    
    # Apply shadow (darken region)
    shadow_factor = np.random.uniform(0.3, 0.6)
    img[shadow_mask] = (img[shadow_mask] * shadow_factor).astype(np.uint8)
    
    # Create shadow mask (binary)
    shadow_mask_binary = shadow_mask.astype(np.uint8) * 255
    
    return img, shadow_mask_binary

def generate_synthetic_dataset(num_images=100, output_dir='data/SBU/SBUgray'):
    """Generate synthetic shadow dataset"""
    image_dir = Path(output_dir) / 'ShadowImages'
    mask_dir = Path(output_dir) / 'ShadowMasks'
    
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {num_images} synthetic shadow images...")
    for i in range(num_images):
        img, mask = create_synthetic_shadow_image(seed=i)
        
        # Save image
        img_pil = Image.fromarray(img)
        img_pil.save(image_dir / f'image_{i:04d}.jpg')
        
        # Save mask
        mask_pil = Image.fromarray(mask, mode='L')
        mask_pil.save(mask_dir / f'image_{i:04d}.png')
        
        if (i + 1) % 20 == 0:
            print(f"Generated {i + 1}/{num_images} images...")
    
    print(f"Dataset created at {output_dir}")
    print(f"  Images: {image_dir}")
    print(f"  Masks: {mask_dir}")

if __name__ == "__main__":
    generate_synthetic_dataset(num_images=200)

