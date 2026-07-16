from pathlib import Path
import modal

##################### App #####################

app = modal.App(name="urdu-audio-preprocessing")
# volume_current = modal.Volume.from_name("synthetic-audio-dataset-standard", create_if_missing=True)
volume_preprocessed = modal.Volume.from_name("synthetic-audio-dataset-preprocessed", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("pandas", "pydub")


################# Rendering frames #################

@app.function(
    concurrency_limit= 100,
    image=image,
    volumes={
        "/preprocessed-volume": volume_preprocessed,
    },
    timeout=60*30,
)
def audio_operation(s, e, container_no) -> str:
    from pathlib import Path
    import os
    import pandas as pd

    preprocessed_volume = Path("/preprocessed-volume")

    # os.makedirs(preprocessed_volume / "standard-30k", exist_ok=True)
    df = pd.read_csv(preprocessed_volume / "combined_records.csv")

    
    
    
    
    volume_preprocessed.commit()
    return f"Processed files from {s} to {e}"


##################### Main function #####################

@app.local_entrypoint()
def main():
    batch_size = 300
    start = 0
    end = 30000
    
    args = []
    container_no = 1
    for batch in range(start, end, batch_size):
        args.append((batch, batch + batch_size, container_no))
        container_no += 1
    
    print(args)
    
    res = list(audio_preprocessing.starmap(args))


    