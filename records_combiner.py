from pathlib import Path
import modal
import os

##################### App #####################

app = modal.App(name="urdu-audio-preprocessing")
volume_current = modal.Volume.from_name("synthetic-audio-dataset-standard", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("pandas")


################# Rendering frames #################

@app.function(
    concurrency_limit= 100,
    image=image,
    volumes={
        "/current-volume": volume_current,
    },
    timeout=60*30,
    cpu=22
)
def combiner() -> str:
    from pathlib import Path
    import os
    import pandas as pd

    current_volume = Path("/current-volume")
    
    folder_path = current_volume / "record_files"
    
    records = parse_record_files_parallel(folder_path)
    
    df = pd.DataFrame(records)
    df = df.sort_values(by=['number'])
    
    # saving 
    df.to_csv(current_volume / "combined_records.csv", index=False)
    df.to_json(current_volume / "combined_records.json", orient="records", lines=True, index=False)
    
    volume_current.commit()
    return f"Processed"



def parse_record_files(folder_path):
    """
    Parses record text files from a given folder path and returns a list of dictionaries.

    Each file is expected to have two lines: the first line contains text, and the second line contains an ID.
    File names are expected in the format 'record_n.txt'.

    Args:
        folder_path (str): The path to the folder containing the record files.

    Returns:
        list: A list of dictionaries, where each dictionary represents a record
              with 'number', 'text', and 'ID' keys.
              Returns an empty list if the folder does not exist or contains no valid record files.
    """
    records = []
    if not os.path.isdir(folder_path):
        return []

    for filename in os.listdir(folder_path):
        if filename.startswith("record_") and filename.endswith(".txt"):
            try:
                # Extract the number from the filename
                n_str = filename.replace("record_", "").replace(".txt", "")
                n = int(n_str)

                filepath = os.path.join(folder_path, filename)
                with open(filepath, 'r') as f:
                    lines = f.readlines()
                    if len(lines) >= 2:
                        text = lines[0].strip()
                        record_id = lines[1].strip()
                        records.append({
                            "filename": filename,
                            "number": n,
                            "text": text,
                            "ID": record_id
                        })
                        print(n)
            except (ValueError, IndexError, FileNotFoundError):
                # Skip files that don't match the expected format or are unreadable
                continue
    return records

def parse_record_files_parallel(folder_path):
    """
    Parses record text files from a given folder path in parallel and returns a list of dictionaries.

    Each file is expected to have two lines: the first line contains text, and the second line contains an ID.
    File names are expected in the format 'record_n.txt'.

    Args:
        folder_path (str): The path to the folder containing the record files.

    Returns:
        list: A list of dictionaries, where each dictionary represents a record
              with 'number', 'text', and 'ID' keys.
              Returns an empty list if the folder does not exist or contains no valid record files.
    """
    records = []
    if not os.path.isdir(folder_path):
        return []

    from concurrent.futures import ThreadPoolExecutor

    def process_file(filename):
        if filename.startswith("record_") and filename.endswith(".txt"):
            try:
                # Extract the number from the filename
                n_str = filename.replace("record_", "").replace(".txt", "")
                n = int(n_str)

                filepath = os.path.join(folder_path, filename)
                with open(filepath, 'r') as f:
                    lines = f.readlines()
                    if len(lines) >= 2:
                        text = lines[0].strip()
                        record_id = lines[1].strip()
                        return {
                            "filename": filename,
                            "number": n,
                            "text": text,
                            "ID": record_id
                        }
            except (ValueError, IndexError, FileNotFoundError):
                pass
        return None

    with ThreadPoolExecutor() as executor:
        results = executor.map(process_file, os.listdir(folder_path))
        for result in results:
            if result:
                records.append(result)
                print(result["number"])
    return records
    



##################### Main function #####################

@app.local_entrypoint()
def main():
    combiner.remote()


    