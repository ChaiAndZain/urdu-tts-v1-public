# Urdu CSM (Contextual Speech Model) Fine-Tuning Pipeline

A complete, production-ready, serverless training and inference pipeline for fine-tuning the **Contextual Speech Model (CSM)** on Urdu audio datasets. This project leverages **Unsloth** for highly optimized, memory-efficient model training and **Modal** for serverless GPU execution (B200, H100, L4, T4).

---

## 🌟 Features
- **Serverless Scaling**: Fully integrated with Modal to scale audio preprocessing, dataset combination, and deep learning training on demand.
- **Unsloth Optimized**: Train `unsloth/csm-1b` with minimal VRAM footprint, fast throughput, and support for LoRA/QLoRA or full parameter fine-tuning.
- **Automatic Audio Pipeline**: Built-in high-throughput parallel audio resampling and formatting (24kHz, mono, PCM 16-bit).

---

## 📂 Project Structure

```bash
├── preprocessor.py        # High-throughput parallel audio conversion and resampling on Modal
├── records_combiner.py    # Merges individual text and ID records into a consolidated CSV dataset
├── quick.py               # Utility to align custom record indices with standard audio files
├── trainer-full-finetune.py # Full parameter fine-tuning script on Modal (GPU)
├── trainer-lora.py        # LoRA parameter-efficient fine-tuning script on Modal (GPU)
├── inference-full-private.py # Private full-finetuned model inference script on Modal (GPU)
├── inference-lora.py      # Audio generation using LoRA adapters on Modal (GPU)
├── duration_finder.py     # Diagnostic tool for estimating audio segment metadata
├── .gitignore             # Configured to prevent committing sensitive environment files
├── .env.example           # Template for required environment variables
└── README.md              # Project documentation
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ and `pip` installed.

### 2. Clone and Install Dependencies
Install the required packages, including `modal` and `python-dotenv` (which handles loading your secure local `.env` file):

```bash
pip install modal python-dotenv pandas pydub
```

### 3. Authenticate with Modal
If you haven't used Modal before, authenticate your local machine:

```bash
modal setup
```

This will open a browser window to link your local CLI to your Modal account.

### 4. Configuration (`.env`)
Copy the `.env.example` file to `.env` and fill in your details:

```bash
cp .env.example .env
```

Open `.env` and configure your Hugging Face credentials:
```env
# Hugging Face Configuration
# Write token used for training and pushing to Hugging Face Hub
HF_WRITE_TOKEN=your_hf_write_token_here

# Read token used for loading private models / inference
HF_READ_TOKEN=your_hf_read_token_here

# Hugging Face Hub Settings
HF_USERNAME=your_hf_username_here
HF_REPO_NAME=csm-db1-3-r256-lora
HF_REPO_NAME_LORA=csm-lora-synthetic-v3
```

> ⚠️ **Security Note**: `.env` is listed in `.gitignore` and will never be committed to your version control. Always keep your tokens secret!

---

## 🚀 How to Run

### Phase 1: Preprocess Audio
Convert raw `.mp3` datasets into the standardized `.wav` format required by CSM (24kHz, 1-channel):

```bash
modal run preprocessor.py
```

### Phase 2: Metadata Combination
Assemble and parse all text/transcript record files into a unified dataset structure:

```bash
modal run records_combiner.py
```

### Phase 3: Fine-Tuning the Model
You can choose between **LoRA (Parameter-Efficient)** and **Full Parameter** fine-tuning.

#### Option A: LoRA Fine-Tuning (Recommended)
This uses Unsloth's optimized PEFT training, reducing training cost and fitting into standard GPU memory limits:

```bash
modal run trainer-lora.py
```
*Your LoRA adapters and processor will automatically be uploaded to your Hugging Face Hub repository configured in `.env`.*

#### Option B: Full Parameter Fine-Tuning (Private Model)
Runs a full fine-tuning pass on premium GPUs (H100). The checkpoints are stored privately in your Modal Persistent Volume:

```bash
modal run trainer-full-finetune.py
```

### Phase 4: Inference (Speech Generation)
Test your fine-tuned model by running inference to generate custom speech from text inputs.

#### Inference from LoRA Model:
```bash
modal run inference-lora.py
```

#### Inference from Private Full Model:
Runs inference using a fully fine-tuned model saved privately in your Persistent Volume (`/volume-sys/full_finetuned_model-v5`):

```bash
modal run inference-full-private.py
```

Generated audio clips will be saved in your configured Modal Volumes under the `/volume-output` path (e.g., `finetuned_output.wav`).

---
