# MixtU: Uncovering LLM-Generated Content in Mixed Text via Generative Scar

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)

## Table of Contents

- [🚀 Project Overview](#-project-overview)
- [🛠️ Mixed-Text Dataset Generator](#️-mixed-text-dataset-generator)
  - [✨ Features](#-features)
  - [📋 Prerequisites](#-prerequisites)
  - [⚙️ Setup & Installation](#️-setup--installation)
  - [▶️ Usage](#️-usage)
  - [📄 Output Format](#-output-format)
- [🔬 MixtU Detector](#-mixtu-detector)
  - [✨ Features](#-features-1)
  - [🧠 How It Works](#-how-it-works)
  - [⚙️ Setup & Installation](#️-setup--installation-1)
  - [▶️ Usage Guide](#️-usage-guide)
    - [1. Training a New Model](#1-training-a-new-model)
    - [2. Predicting with a Trained Model](#2-predicting-with-a-trained-model)
- [📄 License](#-license)



**MixtU** is a novel method designed for **mixed-text detection**, capable of precisely identifying which sentences in a document are human-written and which are AI-generated.

> As large language models (LLMs) have become increasingly powerful and fluent, the development of techniques to detect LLM-generated text has become increasingly critical. However, existing detection methods are mainly designed to detect whether an entire document is written by a human or an LLM, which may not apply to practical documents, often containing both types of content mixed. Therefore, this paper proposes to study finer-grained text detection, aiming to identify the type of each sentence within a mixed document.
>
> Specifically, we observe a phenomenon of **"Generative Scar"**: a sudden increase in the distance between adjacent sentence representations precisely where authorship changes from human to LLM-generated, or vice versa. Based on this, we propose a novel mixed text detection method named **MixtU**, which consists of three components. A **transition detection head** classifies the displacement vectors between adjacent sentence representations to identify the scar. A **sentence classification head** predicts the authorship probability for each sentence independently, providing a complementary signal based on stylistic features. An **arbiter head** resolves high-conflict cases by integrating predictions from the first two components using learned confidence and context cues. To make the evaluations, we construct the first mixed datasets in the field for mixed document detection. Experiments across multiple advanced LLMs show that MixtU improves the detection accuracy by up to **7%** as compared to 17 state-of-the-art baselines.

![MixtU Framework](./docs/Framework.png)

## 🚀 Project Overview

This repository contains two main components:

1.  [**Mixed-Text Dataset Generator**](#%EF%B8%8F-mixed-text-dataset-generator): A powerful script to create high-quality, mixed-author datasets.
2.  [**MixtU Detector**](#-mixtu-detector): The official PyTorch implementation of the MixtU model from our paper.

---

## 🛠️ Mixed-Text Dataset Generator

A script to generate high-quality, realistic mixed-text datasets by intelligently replacing sentences in genuine human-written texts from arXiv scientific abstracts.

### ✨ Features

-   🦾 **Realistic AI Integration**: Uses a "multi-sentence infilling" technique to replace multiple, non-adjacent sentences, simulating subtle and challenging real-world human-AI collaboration.
-   📚 **High-Quality Source**: Leverages abstracts from real scientific papers in the [Kaggle arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) as the human-written base.
-   ⚙️ **Highly Configurable**: Easily adjust generation parameters like the number of sentences to replace, context length, LLM model, and output size via command-line arguments.
-   🎯 **Ready for Training**: The output includes precise, sentence-level labels (`0` for Human, `1` for AI), perfect for fine-grained detector training.
-   ⚡️ **Efficient & Lightweight**: Uses random sampling to efficiently process a subset of the massive arXiv dataset (2M+ articles) without loading it all into memory.

### 📋 Prerequisites

Before you begin, ensure you have the following:

1.  **Python 3.8+**.
2.  **Kaggle API Credentials**:
    -   Follow the instructions [here](https://www.kaggle.com/docs/api#authentication) to download your `kaggle.json` API token.
    -   Place it in the `~/.kaggle/` directory (or `C:\Users\<Your-Username>\.kaggle\` on Windows).
3.  **OpenAI-compatible API Key**:
    -   The script works with the OpenAI API or any compatible endpoint (e.g., local LLMs served with LiteLLM, vLLM).

### ⚙️ Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/boydream123/Uncovering-LLM-Generated-Content-in-Mixed-Text-via-Generative-Scar.git
    cd Uncovering-LLM-Generated-Content-in-Mixed-Text-via-Generative-Scar/mixed-text-dataset-generator
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure your API Key:**
    We strongly recommend using environment variables for security.

    **On Linux/macOS:**
    ```bash
    export OPENAI_API_KEY="sk-your-key-here"
    ```
    **On Windows (Command Prompt):**
    ```cmd
    set OPENAI_API_KEY="sk-your-key-here"
    ```

    *(Optional)* If you are using a custom or self-hosted LLM endpoint, also set the base URL:
    ```bash
    export OPENAI_API_BASE="http://localhost:8000/v1"
    ```

### ▶️ Usage

Run the script from your terminal. The first run will download the Kaggle dataset (~2.3 GB), which may take some time. Subsequent runs will use the local cache.

**Basic Usage:**
Generate 100 samples and save to the default file `mixed_arxiv_dataset.json`.
```bash
python generate_dataset.py --num-samples 100
```

**Advanced Usage:**
Generate 500 samples, use a different model, increase the number of replacements, and specify a custom output file.
```bash
python generate_dataset.py \
  --num-samples 500 \
  --output-file my_custom_dataset.json \
  --model "meta-llama/Llama-3-8b-chat-hf" \
  --max-replace-count 4
```

To see all available options, run:
```bash
python generate_dataset.py --help
```

### 📄 Output Format

The script generates a single JSON file containing a list of document objects. Each object has the following structure:

```json
[
  {
    "doc_id": "0704.0046",
    "source_dataset": "Cornell-University/arxiv",
    "llm_used": "gpt-4-turbo",
    "sentences": [
      "A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive quarks and antiquarks at hadron colliders.",
      "This calculation is implemented in a Monte-Carlo program and represents a significant improvement over previous theoretical analyses.",
      "Our results show excellent agreement with experimental data from the Tevatron and LHC, particularly in the high transverse momentum region.",
      "...",
      "This work provides a robust framework for precision tests of the Standard Model and searches for new physics in heavy quark production channels."
    ],
    "labels": [0, 0, 1, 0, 1, 0],
    "modified_indices": [2, 4]
  }
]
```

**Field Descriptions:**

| Field Name         | Data Type      | Description                                                               |
| ------------------ | -------------- | ------------------------------------------------------------------------- |
| `doc_id`           | `string`       | The unique identifier of the original arXiv paper for traceability.       |
| `source_dataset`   | `string`       | The identifier for the source data, e.g., `"Cornell-University/arxiv"`.   |
| `llm_used`         | `string`       | The name of the language model used for infilling.                        |
| `sentences`        | `list[string]` | A list of all sentences in the final mixed-author document.             |
| `labels`           | `list[int]`    | A list of labels corresponding to `sentences`. `0`=Human, `1`=AI.         |
| `modified_indices` | `list[int]`    | A list of indices of the original sentences that were replaced by AI.     |

---

## 🔬 MixtU Detector

This is the official PyTorch implementation of the **MixtU** model, designed for mixed-text detection and tailored to work seamlessly with datasets produced by our [**Dataset Generator**](#%EF%B8%8F-mixed-text-dataset-generator).

### ✨ Features

-   🎯 **Pinpoint-Level Detection**: Instead of classifying an entire document, MixtU identifies the exact sentences written by an AI within a larger text.
-   🤖 **Innovative Arbiter Mechanism**: A sophisticated arbiter module resolves conflicts between sentence-level and transition-based predictions, significantly improving accuracy at authorship boundaries.
-   🧩 **Modular & Clean Code**: The project is logically structured into decoupled files for data handling, model architecture, training, and prediction, making it easy to understand and extend.
-   🤗 **Hugging Face Integration**: Built on `transformers`, allowing easy use of various pre-trained backbones like BERT, RoBERTa, DeBERTa, etc.
-   💻 **Powerful CLI**: Easily train, evaluate, and run inference using a rich set of command-line arguments, with no code modification required.

### 🧠 How It Works

The MixtU model tackles mixed-text detection via three cooperative components:

1.  **Sentence Classification**: Predicts the authorship (Human/AI) of each sentence independently based on its semantic representation.
2.  **Transition Detection**: Analyzes adjacent sentence pairs to predict whether an authorship change (e.g., Human to AI) has occurred between them.
3.  **Conflict Resolution (Arbiter)**: When the predictions from the first two modules conflict, a specialized **Arbiter** module is invoked to make a final, more informed decision on the ambiguous sentences.

### ⚙️ Setup & Installation

1.  **Navigate to the detector directory:**
    ```bash
    # If you have already cloned the repo, just navigate into the detector directory
    cd Uncovering-LLM-Generated-Content-in-Mixed-Text-via-Generative-Scar/mixtu-detector
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Prepare the Dataset:**
    -   Use our [**Dataset Generator**](#%EF%B8%8F-mixed-text-dataset-generator) to create a `mixed_arxiv_dataset.json` file.
    -   Alternatively, use your own data, ensuring it follows the [Output Format](#-output-format) structure.
    -   Place the dataset file (e.g., `mixed_arxiv_dataset.json`) in the `mixtu-detector` root directory.

### ▶️ Usage Guide

#### 1. Training a New Model

The `train.py` script handles data loading, splitting, model training, and evaluation. It automatically saves the model with the best F1-score on the test set.

**Basic Training Command:**
This command trains the model using default settings.
```bash
python train.py --data-path mixed_arxiv_dataset.json
```

**Advanced Training Command:**
This example customizes the training process with various arguments.
```bash
python train.py \
  --data-path mixed_arxiv_dataset.json \
  --model-save-path models/mixtu-qwen2.pth \
  --model-name qwen2 \
  --epochs 10 \
  --batch-size 8 \
  --learning-rate 3e-5
```

**All Training Arguments (`train.py`):**

| Argument                | Required | Default                    | Description                                                              |
| ----------------------- | :------: | -------------------------- | ------------------------------------------------------------------------ |
| `--data-path`           | **Yes**  | `mixed...json`             | Path to the JSON dataset file for training.                              |
| `--model-save-path`     |    No    | `best_mixtu_model.pth`     | Path to save the best-performing model checkpoint.                       |
| `--model-name`          |    No    | `qwen2`             | Hugging Face model name to use as the backbone (e.g., `bert-base-uncased`). |
| `--epochs`              |    No    | `5`                        | Total number of training epochs.                                         |
| `--batch-size`          |    No    | `4`                        | Number of documents per batch. Lower if you encounter memory issues.     |
| `--learning-rate`       |    No    | `2e-5`                     | Initial learning rate for the AdamW optimizer.                           |
| `--max-length`          |    No    | `512`                      | Max token length for a document. Longer documents will be truncated.     |
| `--hidden-dim`          |    No    | `768`                      | Hidden dimension of the transformer. Must match the chosen `model-name`. |
| `--test-split`          |    No    | `0.2`                      | Proportion of the dataset to hold out for testing.                       |
| `--seed`                |    No    | `42`                       | Random seed for reproducible train/test splits.                          |
| `--inference-threshold` |    No    | `0.5`                      | Conflict score threshold (τ) to engage the arbiter during evaluation.    |
| `--force-cpu`           |    No    | (Auto-detect)              | Force script to use CPU even if a GPU is available.                      |

#### 2. Predicting with a Trained Model

Once you have a trained model checkpoint (`.pth` file), use `predict.py` to analyze new text.

**Prediction Command:**
```bash
python predict.py \
  --model-path models/mixtu-qwen2.pth \
  --model-name qwen2 \
  --text "The first sentence is human. The second sentence was written by an AI. The third one is human again."
```
**Note:** The `--model-name` and `--hidden-dim` must match the model used during training.

**Example Output:**
```
Using device: cuda
Model loaded successfully from models/mixtu-qwen2.pth

--- Prediction Results ---
[Human-Written]  The first sentence is human.
[AI-Generated]   The second sentence was written by an AI.
[Human-Written]  The third one is human again.
```

**All Prediction Arguments (`predict.py`):**

| Argument                | Required | Default        | Description                                                              |
| ----------------------- | :------: | -------------- | ------------------------------------------------------------------------ |
| `--model-path`          | **Yes**  | -              | Path to the trained `.pth` model checkpoint file.                        |
| `--text`                | **Yes**  | -              | The document text to analyze, enclosed in quotes.                        |
| `--model-name`          | **Yes**  | `qwen2` | **Must match the model used for training.**                              |
| `--hidden-dim`          | **Yes**  | `768`          | **Must match the hidden dimension of the trained model.**                |
| `--max-length`          |    No    | `512`          | Max token length for the input document.                                 |
| `--inference-threshold` |    No    | `0.5`          | Conflict score threshold (τ) to engage the arbiter.                      |
| `--force-cpu`           |    No    | (Auto-detect)  | Force script to use CPU.                                                 |
---


## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.