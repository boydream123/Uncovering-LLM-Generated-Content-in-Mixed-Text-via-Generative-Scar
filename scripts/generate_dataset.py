# generate_dataset.py

"""
Mixed-Text Dataset Generator (Multi-Sentence Infilling)

This script generates a mixed human-AI text dataset by performing multi-sentence
infilling on abstracts from the Cornell-University/arxiv dataset.

It works by:
1.  Downloading the dataset locally using the kagglehub library.
2.  Efficiently sampling random articles from the large JSON-lines file.
3.  Using the 'abstract' field as the source human text.
4.  For each selected abstract, randomly replacing multiple sentences with
    LLM-generated infills.
5.  Assembling a new document with a mix of human and AI sentences.
6.  Saving the output with sentence-level labels (0=Human, 1=AI).

Prerequisites:
- Python 3.x
- Kaggle API credentials configured (`~/.kaggle/kaggle.json`)
- OpenAI-compatible API key set as an environment variable (OPENAI_API_KEY)

Usage:
    python generate_dataset.py --num-samples 100 --output-file mixed_dataset.json
"""
import os
import json
import random
import time
import argparse
import nltk
import kagglehub
from openai import OpenAI
from tqdm import tqdm

# --- Helper Functions ---

def setup_llm_client(api_key: str, base_url: str | None) -> OpenAI:
    """Initializes and returns an OpenAI-compatible client."""
    if not api_key:
        raise ValueError("OpenAI API key is missing. Please set the OPENAI_API_KEY environment variable.")
    return OpenAI(api_key=api_key, base_url=base_url)

def split_into_sentences(text: str) -> list[str]:
    """Splits a text string into a list of sentences with basic cleaning."""
    text = text.replace('\n', ' ').replace('\r', ' ')
    try:
        # Ensure the 'punkt' tokenizer data is available
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        print("NLTK 'punkt' model not found. Downloading...")
        nltk.download('punkt')
        
    return [sent.strip() for sent in nltk.sent_tokenize(text) if sent.strip()]

def generate_infill_sentence(
    context_before: str, 
    context_after: str, 
    client: OpenAI, 
    model_name: str,
    max_tokens: int
) -> str:
    """Calls the LLM API to generate a single sentence to fill the gap."""
    system_prompt = (
        "You are an expert scientific writer performing text infilling. "
        "Given a preceding and a following context from a scientific paper's abstract, "
        "write a single, coherent sentence that logically fits the gap. "
        "Provide only the generated sentence itself, with no extra text or formatting."
    )
    user_prompt = (
        f"PRECEDING CONTEXT:\n---\n{context_before}\n---\n\n"
        f"[YOUR SINGLE SENTENCE GOES HERE]\n\n"
        f"FOLLOWING CONTEXT:\n---\n{context_after}\n---"
    )
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        generated_text = response.choices[0].message.content.strip()
        sentences = split_into_sentences(generated_text)
        return sentences[0] if sentences else ""
    except Exception as e:
        print(f"LLM API call failed: {e}")
        return ""

# --- Core Logic ---

def create_multi_infilled_document(
    doc_id: str, 
    human_text: str, 
    llm_client: OpenAI, 
    args: argparse.Namespace
) -> dict | None:
    """Creates a mixed-text document by randomly replacing multiple sentences."""
    original_sentences = split_into_sentences(human_text)
    if len(original_sentences) < args.min_sentences_in_doc:
        return None

    max_possible_replaces = min(args.max_replace_count, len(original_sentences) // 3)
    if max_possible_replaces < args.min_replace_count:
        return None
    num_to_replace = random.randint(args.min_replace_count, max_possible_replaces)

    min_idx = args.context_sentences_before
    max_idx = len(original_sentences) - args.context_sentences_after - 1
    if min_idx > max_idx or (max_idx - min_idx + 1) < num_to_replace:
        return None
        
    target_indices = sorted(random.sample(range(min_idx, max_idx + 1), num_to_replace))
    new_sentences_map = {}
    print(f"\n[Doc {doc_id}] Planning to replace {num_to_replace} sentences at indices: {target_indices}")

    for index in target_indices:
        context_before_text = " ".join(original_sentences[index - args.context_sentences_before : index])
        context_after_text = " ".join(original_sentences[index + 1 : index + 1 + args.context_sentences_after])
        
        print(f"  - Generating replacement for index {index}...")
        generated_sentence = generate_infill_sentence(
            context_before_text, context_after_text, llm_client, args.model, args.llm_max_tokens
        )
        time.sleep(args.api_call_delay)

        if not generated_sentence:
            print(f"  - Generation failed for index {index}. Skipping this document.")
            return None
        
        new_sentences_map[index] = generated_sentence
    
    final_sentences, labels = [], []
    for i, sent in enumerate(original_sentences):
        if i in new_sentences_map:
            final_sentences.append(new_sentences_map[i])
            labels.append(1)
        else:
            final_sentences.append(sent)
            labels.append(0)
    
    return {
        "doc_id": doc_id,
        "source_dataset": args.kaggle_dataset,
        "llm_used": args.model,
        "sentences": final_sentences,
        "labels": labels,
        "modified_indices": target_indices
    }

# --- Main Execution Logic ---
def main(args: argparse.Namespace):
    """Main function to execute the dataset creation pipeline."""
    print("Starting dataset creation for 'multi-sentence random infilling'...")
    print(f"Using source dataset: {args.kaggle_dataset}")

    llm_client = setup_llm_client(args.api_key, args.api_base)

    # Step 1: Download dataset and locate the JSON file
    try:
        print(f"Downloading Kaggle dataset: {args.kaggle_dataset}...")
        dataset_path = kagglehub.dataset_download(args.kaggle_dataset)
        json_file_path = os.path.join(dataset_path, args.dataset_filename)
        print(f"Dataset located at: {json_file_path}")
        if not os.path.exists(json_file_path):
            raise FileNotFoundError(f"Dataset file not found: {json_file_path}")
    except Exception as e:
        print(f"FATAL: Failed to download or find Kaggle dataset. Ensure Kaggle API credentials are set up.")
        print(f"Error: {e}")
        return

    # Step 2: Efficiently sample from the large file
    print("Pre-scanning dataset to determine size for random sampling...")
    with open(json_file_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    print(f"Dataset contains {total_lines:,} records.")

    if total_lines < args.num_samples:
        print("Warning: Requested samples exceed total records. Will process all.")
        target_indices = set(range(total_lines))
    else:
        oversampling_factor = 3
        num_to_select = min(total_lines, args.num_samples * oversampling_factor)
        target_indices = set(random.sample(range(total_lines), k=num_to_select))
        print(f"Randomly selected {len(target_indices)} candidate records to process.")

    # Step 3: Process the selected lines
    mixed_dataset = []
    pbar = tqdm(total=args.num_samples, desc="Processing records")

    with open(json_file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if len(mixed_dataset) >= args.num_samples:
                break
            
            if i in target_indices:
                try:
                    doc = json.loads(line)
                    if 'id' not in doc or 'abstract' not in doc or not isinstance(doc.get('abstract'), str):
                        continue

                    result = create_multi_infilled_document(doc['id'], doc['abstract'], llm_client, args)
                    if result:
                        mixed_dataset.append(result)
                        pbar.update(1)
                
                except json.JSONDecodeError:
                    # Silently skip corrupted lines, or add a print statement for debugging
                    continue
                except Exception as e:
                    print(f"\nAn unexpected error occurred processing line {i+1}: {e}")
                    continue
    pbar.close()

    # Step 4: Save the final dataset
    if mixed_dataset:
        print(f"\nSuccessfully generated {len(mixed_dataset)} mixed-text documents.")
        print(f"Saving dataset to '{args.output_file}'...")
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(mixed_dataset, f, ensure_ascii=False, indent=2)
    else:
        print("\nNo datasets were generated. Check configuration and source data.")
        
    print("Dataset creation complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a mixed-text dataset using LLM infilling.")
    
    # API and Model Configuration
    parser.add_argument('--api-key', type=str, default=os.getenv("OPENAI_API_KEY"), help='OpenAI API Key. Defaults to OPENAI_API_KEY environment variable.')
    parser.add_argument('--api-base', type=str, default=os.getenv("OPENAI_API_BASE"), help='OpenAI API Base URL. For custom endpoints. Defaults to OPENAI_API_BASE env var.')
    parser.add_argument('--model', type=str, default="gpt-4-turbo", help='The identifier for the LLM model to use.')

    # Dataset Configuration
    parser.add_argument('--kaggle-dataset', type=str, default="Cornell-University/arxiv", help='Kaggle dataset path.')
    parser.add_argument('--dataset-filename', type=str, default="arxiv-metadata-oai-snapshot.json", help='The JSON filename within the Kaggle dataset.')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of mixed-text samples to generate.')
    parser.add_argument('--output-file', type=str, default="mixed_arxiv_dataset.json", help='Path to save the output JSON file.')

    # Sentence Infilling Logic Configuration
    parser.add_argument('--min-sentences-in-doc', type=int, default=10, help='Minimum number of sentences in an abstract to be considered for processing.')
    parser.add_argument('--context-sentences-before', type=int, default=2, help='Number of sentences to use as preceding context.')
    parser.add_argument('--context-sentences-after', type=int, default=2, help='Number of sentences to use as following context.')
    parser.add_argument('--llm-max-tokens', type=int, default=128, help='Max tokens for the LLM to generate for an infill.')

    # Multi-Sentence Replacement Configuration
    parser.add_argument('--max-replace-count', type=int, default=3, help='Maximum number of sentences to replace in a single document.')
    parser.add_argument('--min-replace-count', type=int, default=1, help='Minimum number of sentences to replace in a single document.')
    parser.add_argument('--api-call-delay', type=float, default=1.0, help='Delay in seconds between API calls to avoid rate limiting.')

    args = parser.parse_args()
    main(args)
