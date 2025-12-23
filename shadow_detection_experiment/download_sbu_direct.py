"""
Attempt to download SBU dataset by simulating form submission
"""
import requests
from pathlib import Path
import zipfile

def download_sbu():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    output_zip = data_dir / "SBUgray.zip"
    
    # Try form-based download
    url = "http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/index.html"
    
    # Try POST request to download endpoint
    download_urls = [
        "http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/download.php",
        "http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/SBUgray.zip",
        "http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/data/SBUgray.zip",
    ]
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
        'Accept': '*/*',
        'Referer': url
    }
    
    for download_url in download_urls:
        try:
            print(f"Trying {download_url}...")
            # Try GET first
            response = requests.get(download_url, headers=headers, stream=True, timeout=30)
            
            if response.status_code == 200:
                content_type = response.headers.get('Content-Type', '')
                content_length = response.headers.get('Content-Length', '0')
                
                # Check if it's actually a zip file
                if 'zip' in content_type or content_length > 1000000:  # > 1MB
                    print(f"Downloading ({int(content_length)/(1024*1024):.1f} MB)...")
                    with open(output_zip, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    # Verify it's a valid zip
                    try:
                        with zipfile.ZipFile(output_zip, 'r') as z:
                            print(f"✓ Downloaded {len(z.namelist())} files")
                            return True
                    except:
                        print("  Invalid zip file, trying next URL...")
                        output_zip.unlink()
                else:
                    print(f"  Response is not a zip file (Content-Type: {content_type})")
            else:
                print(f"  HTTP {response.status_code}")
        except Exception as e:
            print(f"  Error: {e}")
    
    # Try POST with form data
    try:
        print("\nTrying form submission...")
        form_url = "http://www3.cs.stonybrook.edu/~cvl/projects/shadow_noisy_label/download.php"
        form_data = {'file': 'SBUgray.zip'}
        response = requests.post(form_url, data=form_data, headers=headers, stream=True, timeout=30)
        
        if response.status_code == 200 and len(response.content) > 1000000:
            print(f"Downloading via form submission...")
            with open(output_zip, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            try:
                with zipfile.ZipFile(output_zip, 'r') as z:
                    print(f"✓ Downloaded {len(z.namelist())} files")
                    return True
            except:
                output_zip.unlink()
    except Exception as e:
        print(f"Form submission failed: {e}")
    
    print("\n✗ Automated download failed. Manual download required.")
    return False

if __name__ == "__main__":
    download_sbu()

