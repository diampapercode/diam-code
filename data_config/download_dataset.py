import os
import subprocess
import shutil


def download_dataset(data_dir="Data"):
    repo_url = "https://github.com/disagreementdataset/disagreement-dataset.git"
    temp_dir = os.path.join(data_dir, "temp_repo")

    os.makedirs(data_dir, exist_ok=True)

    if os.path.exists(os.path.join(data_dir, "metadata.csv")):
        print("Dataset already appears to be present in Data/")
        return

    print("Cloning the official disagreement dataset repository...")
    try:
        subprocess.run(["git", "clone", repo_url, temp_dir], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Failed to clone repository: {e}")
        return

    print("Moving files to Data/ directory...")
    for item in os.listdir(temp_dir):
        if item == ".git":
            continue
        s = os.path.join(temp_dir, item)
        d = os.path.join(data_dir, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

    print("Cleaning up temporary directory...")
    try:
        if os.name == 'nt':
            subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", temp_dir.replace("/", "\\")])
        else:
            shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"Warning: Could not completely remove {temp_dir}: {e}")

    print("Dataset successfully downloaded and set up in Data/!")


if __name__ == "__main__":
    download_dataset()
