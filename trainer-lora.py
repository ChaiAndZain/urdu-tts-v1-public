
from pathlib import Path
import modal
import random
import string

##################### Utils #####################
def randomString(stringLength=10):
    letters = string.ascii_lowercase
    return ''.join(random.choice(letters) for i in range(stringLength))




##################### App #####################
app = modal.App(name="csm-finetune-v2")

volume_data = modal.Volume.from_name("synthetic-audio-dataset-preprocessed", create_if_missing=True)
volume_output = modal.Volume.from_name("audio-output-generations", create_if_missing=True)
volume_sys = modal.Volume.from_name("csm-finetune-sys", create_if_missing=True)



################# Combining frames #################
image = modal.Image.from_registry(
    "ubuntu:24.04",
    add_python="3.11",
).apt_install(
    "build-essential", "ffmpeg"
).run_commands(
    [
        "apt-get update",
        "pip install torch torchvision torchaudio --force-reinstall --no-cache-dir --index-url https://download.pytorch.org/whl/cu128",
        # "pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo",
        "pip install unsloth",
        # "pip install sentencepiece protobuf huggingface_hub hf_transfer",
        "pip install transformers==4.52.3",
        # "pip install datasets[audio] librosa torchaudio",
        "pip install -U datasets",
        # update ffmpeg
        "apt-get install -y ffmpeg"
    ],
    gpu="B200"
).env({"CC": "/usr/bin/gcc"}).pip_install(
    "librosa", 'datasets[audio]', "torchaudio"
)


@app.function(
        image=image,
        volumes={
            "/volume-data": volume_data,
            "/volume-output": volume_output,
            "/volume-sys": volume_sys,
        },
        timeout=60*60*24,
        gpu="H100", # fp16 high TLOPS GPUs are better: L4, L40S, 
        cpu=5,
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
    hf_token = os.getenv("HF_WRITE_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        print("Warning: HF_WRITE_TOKEN environment variable is not set. HuggingFace login skipped.")
    print("#"*25, "--Pakages Imported--", "#"*25, "\n\n\n")
    
    ############# Preparing Data csv #############
    print("#"*25, "--Preparing Data csv b1--", "#"*25)
    df = pd.read_csv("/volume-data/records.csv")
    df["audio"] = df["audio_files"].apply(lambda x: os.path.join("/volume-data/standard-30k", x))
    df = df.rename(columns={'ID': 'speaker_id'})
    df_selected = df[['audio', 'text', 'speaker_id']].copy()
    df_final = df_selected
    # df_final.to_csv("dataset.csv", index=False)
    print("#"*25, "--Data csv Prepared--", "#"*25, "\n\n\n")
    
    ############ Meraging two csv to create a long 1 csv with same colum labels #######
    # droping the speaker ID column
    df_final = df_final.drop(columns=['speaker_id'])
    
    df_final.to_csv("/volume-sys/dataset.csv", index=False)
    # print(df_final.info())
    print(df_final.head())
    print(df_final.tail())
    print("#"*25, "--Merging Done--", "#"*25, "\n\n\n")
    
    
    
    ############# Loading Dataset #############
    print("#"*25, "--Loading Dataset--", "#"*25)
    
    csv_file_path = "/volume-sys/dataset.csv"
    # Ensure your CSV has columns named 'audio_file_path', 'text', and 'speaker_id'
    raw_ds = load_dataset("csv", data_files=csv_file_path, split="train")
    print(raw_ds.column_names)
    
    # Getting the speaker id is important for multi-speaker models and speaker consistency
    speaker_key = "speaker_id" # Assuming your CSV has a 'speaker_id' column
    if speaker_key not in raw_ds.column_names:
        # If 'speaker_id' is not found, check for 'source' or add a default
        if "source" in raw_ds.column_names:
            speaker_key = "source"
        else:
            print("Unsloth: No speaker ID column found ('speaker_id' or 'source'), adding default 'source' of 0 for all examples")
            new_column = ["0"] * len(raw_ds)
            raw_ds = raw_ds.add_column("source", new_column)
            speaker_key = "source" # Set speaker_key to the newly added column

    target_sampling_rate = 24000
    # Cast the 'audio' column (which now contains file paths) to the Audio feature.
    raw_ds = raw_ds.cast_column("audio", Audio(sampling_rate=target_sampling_rate))
    print(raw_ds[0])
    
    print("#"*25, "--Dataset Loaded--", "#"*25, "\n\n\n")
    
    
    
    ############# Preprocessing Data #############
    print("#"*25, "--Preprocessing Data--", "#"*25)
    
    processor = AutoProcessor.from_pretrained("unsloth/csm-1b")
    def preprocess_example(example):
        # The 'audio' column will now contain a dictionary with 'array' (audio data) and 'sampling_rate' after being cast to Audio type.
        conversation = [
            {
                "role": str(example[speaker_key]),
                "content": [
                    {"type": "text", "text": example["text"]},
                    {"type": "audio", "path": example["audio"]["array"]}, # Access the audio array here
                ],
            }
        ]

        try:
            model_inputs = processor.apply_chat_template(
                conversation,
                tokenize=True,
                return_dict=True,
                output_labels=True,
                text_kwargs = {
                    "padding": "max_length", # pad to the max_length
                    "max_length": 512, # max length of text tokens
                    "pad_to_multiple_of": 8,
                    "padding_side": "right",
                },
                audio_kwargs = {
                    "sampling_rate": 24_000,
                    "max_length": 24001*30, # max_length = sampling_rate * duration_of_longest_audio_in_seconds
                    "padding": "max_length",
                },
                common_kwargs = {"return_tensors": "pt"},
            )
        except Exception as e:
            print(f"Error processing example with text '{example['text'][:50]}...': {e}")
            return None

        required_keys = ["input_ids", "attention_mask", "labels", "input_values", "input_values_cutoffs"]
        processed_example = {}
        for key in required_keys:
            if key not in model_inputs:
                print(f"Warning: Required key '{key}' not found in processor output for example.")
                return None

            # Ensure the value is a tensor if it's supposed to be
            value = model_inputs[key][0] # Access the first element of the batch
            processed_example[key] = value


        # Final check (optional but good)
        if not all(isinstance(processed_example[key], torch.Tensor) for key in processed_example):
            print(f"Error: Not all required keys are tensors in final processed example. Keys: {list(processed_example.keys())}")
            return None

        return processed_example

    max_retries = 3
    for i in range(max_retries):
        try:
            processed_ds = raw_ds.map(
                preprocess_example,
                remove_columns=raw_ds.column_names,
                desc="Preprocessing dataset",
                num_proc=os.cpu_count()
            )
            break
        except Exception as err:
            if i >= max_retries - 1:
                raise err
            else:
                print(f"Retrying (attempt {i + 1}/{max_retries}) due to error: {err}")
                
    print(processed_ds)
    print("#"*25, "--Data Preprocessed--", "#"*25, "\n\n\n")
    
    
    
    ############# Loading CSM model #############
    print("#"*25, "--Loading CSM model--", "#"*25)
    model, _ = FastModel.from_pretrained(
        model_name = "unsloth/csm-1b",
        max_seq_length= 2048, # Choose any for long context!
        dtype = None, # Leave as None for auto-detection
        auto_model = CsmForConditionalGeneration,
        load_in_4bit = False, # Select True for 4bit - reduces memory usage
    )
    
    model_l = FastModel.get_peft_model(
        model,
        r = 8, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16, # gnerally l_a = 2*r
        lora_dropout = 0.05, # Supports any, but = 0 is optimized
        bias = "none",    # Supports any, but = "none" is optimized
        # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = 3407,
        use_rslora = False,  # We support rank stabilized LoRA
        loftq_config = None, # And LoftQ
    )
    
    print("#"*25, "--CSM model Loaded--", "#"*25, "\n\n\n")
    
    
    
    ############# GPU stats #############
    print("#"*25, "--GPU stats--", "#"*25)
    
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.")
    
    print("#"*25, "--GPU stats Done--", "#"*25, "\n\n\n")
    
    
    
    ############# Loagger #############
    class MyCustomLoggerCallback(TrainerCallback):
        def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
            """
            Event called after logging the last logs.
            """
            if logs is not None:
                # The 'logs' dictionary contains the metrics that the Trainer just logged.
                # These typically include 'loss', 'learning_rate', 'epoch', and 'step'.

                # Check if 'loss' (training loss) is in logs and if state.global_step is available
                if "loss" in logs and state.global_step is not None:
                    print(f"Step: {state.global_step}, Training Loss: {logs['loss']:.6f}")

                # You can also check for evaluation loss if evaluation happens at this step
                if "eval_loss" in logs:
                    print(f"Step: {state.global_step}, Evaluation Loss: {logs['eval_loss']:.4f}")
                    
    my_logger_callback = MyCustomLoggerCallback()
    
    
    ############# Setting up trainer #############
    print("#"*25, "--Setting up Trainer--", "#"*25)
    print("CPUs:", os.cpu_count())
    print("GPUs:", torch.cuda.device_count())
    
    trainer = Trainer(
        model = model_l,
        train_dataset = processed_ds,
        args = TrainingArguments(
            per_device_train_batch_size = 16,
            gradient_accumulation_steps = 8,
            warmup_steps = 10,
            learning_rate = 2e-5,
            logging_steps = 20,
            optim = "adamw_8bit",
            weight_decay = 0.005,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "/volume-sys/outputs",
            run_name = "csm-synthetic-v3",
            report_to = "none",
            fp16 = True, # <--- Add this line for half-precision training
            # or bf16 = True, if your GPU supports bfloat16 and you prefer it
            num_train_epochs = 3,
            save_strategy="steps", # Save checkpoints based on steps
            save_steps=500,
            dataloader_num_workers=os.cpu_count() * 2, # type: ignore
            dataloader_pin_memory=True,
            torch_compile=False,          
        ),
        callbacks=[my_logger_callback],
    )
    
    print("#"*25, "--Trainer Setup Done--", "#"*25, "\n\n\n")
    
    ############# Training #############
    print("#"*25, "--Training--", "#"*25)
    trainer_stats = trainer.train()
    print("#"*25, "--Training Done--", "#"*25, "\n\n\n")

    
    ############# Pushing to HF #############
    print("#"*25, "--Pushing to HF--", "#"*25)
    
    hf_username = os.getenv("HF_USERNAME", "zain-mirza")
    hf_repo_name_lora = os.getenv("HF_REPO_NAME_LORA", "csm-lora-synthetic-v3")
    repo_id_s = f"{hf_username}/{hf_repo_name_lora}"

    try:
        model_l.save_pretrained("/volume-sys/lora_model_synthetic_v3")
        processor.save_pretrained("/volume-sys/lora_model_synthetic_v3")
        print("Model saved locally")
    except Exception as err:
        print(f"Error saving model locally: {err}")
    
    
    max_retries = 3
    for i in range(max_retries):
        try:
            model_l.push_to_hub(repo_id_s)
            processor.push_to_hub(repo_id_s)
            break
        except Exception as err:
            if i >= max_retries - 1:
                print("could not push to HF, procedding next")
            else:
                print(f"Retrying for seperate model (attempt {i + 1}/{max_retries}) due to error: {err}")

    print("#"*25, "--Pushing to HF Done--", "#"*25, "\n\n\n")
    
    ############# GPU stats #############
    print("#"*25, "--GPU stats--", "#"*25)
    
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
    print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
    print(
        f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training."
    )
    print(f"Peak reserved memory = {used_memory} GB.")
    print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    print(f"Peak reserved memory % of max memory = {used_percentage} %.")
    print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")
    
    print("#"*25, "--GPU stats Done--", "#"*25, "\n\n\n")
    

    ############# Inference #############
    print("#"*25, "--Performing Inference--", "#"*25)
    
    text = "یہ ان کے لیے ملازمت کا معاملہ نہیں ایک مشن تھا"
    speaker_id = 0
    inputs = processor(
        f"[{speaker_id}]{text}",
        add_special_tokens=True,
        text_kwargs = {
            "padding": "max_length", 
            "max_length": 512, 
            "pad_to_multiple_of": 8,
            "padding_side": "right",
        }
    ).to("cuda")
    
    audio_values = model_l.generate(
        **inputs,
        max_new_tokens=125, # 125 tokens is 10 seconds of audio, for longer speech increase this
        # play with these parameters to get the best results
        depth_decoder_temperature=0.6,
        depth_decoder_top_k=0,
        depth_decoder_top_p=0.9,
        temperature=0.8,
        top_k=50,
        top_p=1.0,
        #########################################################
        output_audio=True
    )
    audio = audio_values[0].to(torch.float32).cpu().numpy()
    sf.write("/volume-output/generated-sample-synthetic-v3.wav", audio, 24000)
    
    print("#"*25, "--Inference Done--", "#"*25, "\n\n\n")
    
    volume_data.commit()
    volume_output.commit()
    volume_sys.commit()
    return 0
    
    

    


##################### Main function #####################
@app.local_entrypoint()
def main():
    res = CsmTrainer.remote()
    print(res)
