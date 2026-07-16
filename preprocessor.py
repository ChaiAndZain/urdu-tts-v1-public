from pathlib import Path
import modal

##################### App #####################

app = modal.App(name="urdu-audio-preprocessing")
volume_current = modal.Volume.from_name("synthetic-audio-dataset-news-10k", create_if_missing=True)
volume_preprocessed = modal.Volume.from_name("synthetic-audio-dataset-preprocessed", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("pandas")


################# Rendering frames #################

@app.function(
    max_containers= 100,
    image=image,
    volumes={
        "/current-volume": volume_current,
        "/preprocessed-volume": volume_preprocessed,
    },
    timeout=60*30,
)
def audio_preprocessing(s, e, container_no) -> str:
    from pathlib import Path
    import os
    import pandas as pd

    current_volume = Path("/current-volume")
    preprocessed_volume = Path("/preprocessed-volume")

    os.makedirs(preprocessed_volume / "news-10k", exist_ok=True)

    # reading all the file names in a folder sa list
    list_of_files = os.listdir(current_volume / "audio_files")
    
    for i in range(s, e):
        file_name = list_of_files[i]
        input_file = current_volume / f"audio_files/{file_name}"
        # wav file output
        output_file = preprocessed_volume / f"news-10k/{file_name.replace('.mp3', '.wav')}"

        # ffmpeg
        os.system(
            f"ffmpeg -i {input_file} -ac 1 -ar 24000 -c:a pcm_s16le -hide_banner -loglevel error -nostats {output_file}"
        )   
    
    volume_current.commit()
    volume_preprocessed.commit()
    return f"Processed files from {s} to {e}"


##################### Main function #####################

@app.local_entrypoint()
def main():
    batch_size = 100
    start = 0
    end = 9000
    
    args = []
    container_no = 1
    for batch in range(start, end, batch_size):
        args.append((batch, batch + batch_size, container_no))
        container_no += 1
    
    print(args)
    
    res = list(audio_preprocessing.starmap(args))


    