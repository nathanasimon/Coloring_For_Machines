import os
import urllib.request
import zipfile
from pathlib import Path
import sys

def download_sbu_dataset():
    """
    Download SBU Shadow Dataset
    
    Note: The SBU dataset requires manual download due to access restrictions.
    This script will check if the dataset exists and extract it if found.
    """
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    output_zip = data_dir / "SBUgray.zip"
    extract_dir = data_dir / "SBU"
    
    # Check if already extracted
    shadow_images = extract_dir / "SBUgray" / "ShadowImages"
    shadow_masks = extract_dir / "SBUgray" / "ShadowMasks"
    
    if shadow_images.exists() and shadow_masks.exists():
        num_images = len(list(shadow_images.glob("*.jpg"))) + len(list(shadow_images.glob("*.png")))
        print(f"✓ Dataset already exists at {extract_dir}")
        print(f"  Images: {num_images}")
        return True
    
    # Check if zip file exists
    if output_zip.exists():
        file_size = output_zip.stat().st_size
        print(f"Found {output_zip} ({file_size / (1024*1024):.1f} MB)")
        
        # Verify it's a valid zip file
        try:
            with zipfile.ZipFile(output_zip, 'r') as zip_ref:
                file_list = zip_ref.namelist()
                print(f"  Contains {len(file_list)} files")
        except zipfile.BadZipFile:
            print(f"  Error: {output_zip} is not a valid zip file. Please re-download.")
            return False
        
        # Extract
        print(f"\nExtracting {output_zip} to {extract_dir}...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with zipfile.ZipFile(output_zip, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            print(f"✓ Extraction complete!")
        except Exception as e:
            print(f"  Error during extraction: {e}")
            return False
        
        # Verify structure
        if shadow_images.exists() and shadow_masks.exists():
            num_images = len(list(shadow_images.glob("*.jpg"))) + len(list(shadow_images.glob("*.png")))
            num_masks = len(list(shadow_masks.glob("*.png"))) + len(list(shadow_masks.glob("*.jpg")))
            print(f"\n✓ Dataset verified:")
            print(f"  Images: {num_images}")
            print(f"  Masks: {num_masks}")
            print(f"\nDataset ready at: {extract_dir}/SBUgray/")
            return True
        else:
            print("\n⚠ Warning: Expected directory structure not found.")
            print("Checking extracted contents...")
            for item in extract_dir.iterdir():
                print(f"  {item}")
            return False
    
    # Try automatic download from Stony Brook
    download_url = "http://www3.cs.stonybrook.edu/~cvl/content/datasets/shadow_db/SBU-shadow.zip"
    print(f"\nAttempting to download from: {download_url}")
    try:
        import urllib.request
        print("Downloading SBU Shadow Dataset (~286MB, this may take a few minutes)...")
        urllib.request.urlretrieve(download_url, output_zip)
        print(f"✓ Download complete: {output_zip}")
        # Recursively call to extract
        return download_sbu_dataset()
    except Exception as e:
        print(f"Automatic download failed: {e}")
    
    # If we get here, dataset needs to be downloaded manually
    print("\n" + "="*70)
    print("SBU Shadow Dataset Download Instructions")
    print("="*70)
    print("\nOption 1: Automatic download (if above failed)")
    print(f"  Download from: {download_url}")
    print(f"  Save as: {output_zip}")
    print(f"  Place in: {data_dir.absolute()}")
    print("  Run this script again to extract it")
    print("\nOption 2: Manual download from Stony Brook website")
    print("  1. Visit: http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/")
    print("  2. Click 'Download the SBU shadow dataset' button")
    print(f"  3. Place SBU-shadow.zip in: {data_dir.absolute()}")
    print("  4. Run this script again to extract it")
    print("\nOption 2: Use alternative dataset")
    print("  - ISTD Dataset: https://github.com/DeepInsight-PCALab/ST-CGAN")
    print("  - Or use synthetic dataset: python3 create_synthetic_dataset.py")
    print("\n" + "="*70)
    print(f"\nWaiting for {output_zip} to be placed in {data_dir.absolute()}...")
    print("(You can download it manually and place it there, then run this script again)")
    
    return False

if __name__ == "__main__":
    success = download_sbu_dataset()
    sys.exit(0 if success else 1)
