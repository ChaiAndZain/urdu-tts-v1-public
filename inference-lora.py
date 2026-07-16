
from pathlib import Path
import modal
import random
import string

##################### Utils #####################
def randomString(stringLength=10):
    letters = string.ascii_lowercase
    return ''.join(random.choice(letters) for i in range(stringLength))




##################### App #####################
app = modal.App(name="csm-finetune")

volume_output = modal.Volume.from_name("audio-output-generations", create_if_missing=True)
volume_sys = modal.Volume.from_name("csm-finetune-sys", create_if_missing=True)



################# Combining frames #################
image = modal.Image.from_registry(
    "ubuntu:22.04",
    add_python="3.11",
).apt_install(
    "build-essential", "ffmpeg"
).run_commands(
    [
        # "pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo",
        "pip install unsloth",
        # "pip install sentencepiece protobuf huggingface_hub hf_transfer",
        "pip install transformers==4.52.3",
        # "pip install datasets[audio] librosa torchaudio",
        "pip install -U datasets",
    ],
    gpu="T4"
).env({"CC": "/usr/bin/gcc"}).pip_install(
    "librosa", 'datasets[audio]', "torchaudio"
)


@app.function(
        image=image,
        volumes={
            "/volume-output": volume_output,
            "/volume-sys": volume_sys,
        },
        timeout=60*60*12,
        gpu="L4", # fp16 high TLOPS GPUs are better: L4, L40S, 
        cpu=4,
        secrets=[modal.Secret.from_dotenv()],
    )
def CsmTrainer() -> int:
    ############# Imports #############
    print("#"*25, "--Importing Pakages--", "#"*25)
    import os
    import torch # type: ignore
    import pandas as pd
    import soundfile as sf # type: ignore
    from unsloth import FastModel # type: ignore
    from datasets import load_dataset, Audio, Dataset # type: ignore
    from transformers import AutoProcessor, CsmForConditionalGeneration, TrainingArguments, Trainer # type: ignore
    from transformers import TrainerCallback, TrainerState, TrainingArguments, TrainerControl # type: ignore
    from huggingface_hub import login # type: ignore
    hf_token = os.getenv("HF_READ_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        print("Warning: HF_READ_TOKEN environment variable is not set. HuggingFace login skipped.")
    print("#"*25, "--Pakages Imported--", "#"*25)
    
    
    
    ############# Loading CSM model #############
    print("#"*25, "--Loading CSM model--", "#"*25)
    model, processor = FastModel.from_pretrained(
        model_name = "/volume-sys/lora_model_synthetic_v1", # Path to your saved LoRA adapters
        auto_model = CsmForConditionalGeneration,
        # You can use 4bit for faster inference and less VRAM
        # load_in_4bit = True,
    )

    # Move the model to the GPU for inference
    model.to("cuda")
    print("✅ Fine-tuned model loaded successfully!")


    # --- 2. Prepare for Inference ---
    # Let's generate speech for a new sentence.
    # Since your training data was in Urdu, it's best to use Urdu text.
    text = "یہ ایک آزمائشی آواز ہے جو فائن ٹیونڈ ماڈل سے بنائی گئی ہے۔"

    # Use a speaker_id that was present in your training data (e.g., 0)
    speaker_id = 0

    # The model expects input formatted as a conversation using the chat template.
    conversation = [
        {
            "role": str(speaker_id),
            "content": [
                {"type": "text", "text": text}
            ],
        }
    ]

    # Apply the chat template to create the model inputs
    model_inputs = processor.apply_chat_template(
        conversation,
        return_dict=True,
        return_tensors="pt",
        text_kwargs = {
            "padding": "max_length", 
            "max_length": 512, 
            "pad_to_multiple_of": 8,
            "padding_side": "right",
        }
    ).to("cuda")


    # --- 3. Generate Audio ---
    print("\nGenerating audio...")
    audio_values = model.generate(
        **model_inputs,
        max_new_tokens=125, # 125 tokens is ~10 seconds of audio. Increase for longer sentences.
        # Generation parameters (you can tune these for best results)
        depth_decoder_temperature=0.6,
        depth_decoder_top_k=0,
        depth_decoder_top_p=0.9,
        temperature=0.8,
        top_k=50,
        top_p=1.0,
        #####################################
        output_audio=True
    )
    print("✅ Audio generated successfully!")


    # --- 4. Display and Save the Audio ---
    # Extract the audio array, move to CPU, and convert to float32
    audio_np = audio_values[0].to(torch.float32).cpu().numpy()

    # Save the generated audio to a file
    output_filename = "/volume-output/finetuned_output-v1-in.wav"
    sf.write(output_filename, audio_np, 24000)
    print(f"✅ Audio saved to {output_filename}")
        
    

    volume_output.commit()
    volume_sys.commit()
    return 0
    
    

    


##################### Main function #####################
@app.local_entrypoint()
def main():
    res = CsmTrainer.remote()
    print(res)