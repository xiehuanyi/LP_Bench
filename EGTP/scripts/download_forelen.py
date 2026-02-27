import os
import argparse
from huggingface_hub import snapshot_download

def download_dataset(local_dir):
    repo_id = "abinzzz/ForeLen"
    
    print(f"Downloading dataset {repo_id} to {local_dir}...")
    
    # Download the entire repository
    # Using snapshot_download is more efficient for full repo download than individual file downloads
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False
    )
    
    print("Download complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ForeLen dataset from Hugging Face.")
    parser.add_argument("--local_dir", type=str, default="../data/ForeLen", help="Local directory to save the dataset.")
    args = parser.parse_args()
    
    download_dataset(args.local_dir)
