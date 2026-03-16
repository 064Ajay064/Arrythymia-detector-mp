import os
import urllib.request
import zipfile
import shutil
import sys

PTBXL_URL = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
DOWNLOAD_PATH = "ptbxl.zip"
EXTRACT_PATH = "ptbxl_extracted"
TARGET_DIR = os.path.join("data", "ptbxl")

def reporthook(blocknum, blocksize, totalsize):
    readsofar = blocknum * blocksize
    if totalsize > 0:
        percent = readsofar * 1e2 / totalsize
        s = "\r%5.1f%% %*d / %d bytes" % (
            percent, len(str(totalsize)), readsofar, totalsize)
        sys.stderr.write(s)
        if readsofar >= totalsize: # near the end
            sys.stderr.write("\n")
    else: # total size is unknown
        sys.stderr.write("read %d bytes\n" % (readsofar,))

def download_dataset():
    if not os.path.exists("data"):
        os.makedirs("data")

    if os.path.exists(TARGET_DIR) and os.path.exists(os.path.join(TARGET_DIR, "ptbxl_database.csv")):
        print(f"Dataset already exists at {TARGET_DIR}.")
        return

    # Download
    print(f"Downloading PTB-XL dataset (~2.7 GB) from\n{PTBXL_URL}")
    print("This may take a while depending on your internet connection...")
    urllib.request.urlretrieve(PTBXL_URL, DOWNLOAD_PATH, reporthook)
    print("Download complete.")

    # Extract
    print(f"Extracting {DOWNLOAD_PATH}...")
    with zipfile.ZipFile(DOWNLOAD_PATH, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_PATH)
    print("Extraction complete.")

    # Move contents to data/ptbxl
    extracted_folder = os.path.join(EXTRACT_PATH, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
    
    if os.path.exists(TARGET_DIR):
        shutil.rmtree(TARGET_DIR)
        
    print(f"Moving dataset to {TARGET_DIR} ...")
    shutil.move(extracted_folder, TARGET_DIR)
    
    # Cleanup
    print("Cleaning up temporary files...")
    os.remove(DOWNLOAD_PATH)
    shutil.rmtree(EXTRACT_PATH)
    
    print(f"Success! PTB-XL dataset is now ready at {TARGET_DIR}.")
    
if __name__ == "__main__":
    download_dataset()
