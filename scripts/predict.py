# predict.py
import torch
import argparse
import nltk
from transformers import AutoTokenizer

from mixtu_model import MixtU

def predict_document(model, tokenizer, sentences, device, max_length, threshold):
    """Performs prediction on a single document (list of sentences)."""
    model.eval()

    # Preprocessing
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        print("NLTK 'punkt' model not found. Downloading...")
        nltk.download('punkt')

    if isinstance(sentences, str): # If a single string is passed, tokenize it
        sentences = nltk.sent_tokenize(sentences)

    full_text = f" {tokenizer.sep_token} ".join(sentences)
    tokenized = tokenizer(full_text, max_length=max_length, padding='max_length', truncation=True, return_tensors='pt')
    
    input_ids = tokenized['input_ids'].to(device)
    attention_mask = tokenized['attention_mask'].to(device)
    
    sep_indices = [i for i, token_id in enumerate(input_ids[0]) if token_id == tokenizer.sep_token_id]
    sentence_repr_indices = [0]
    if len(sentences) > 1:
        sentence_repr_indices.extend(sep_indices[:-1])
    sentence_repr_indices = torch.tensor([sentence_repr_indices], dtype=torch.long).to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask, sentence_repr_indices)

    # Inference logic
    sent_mask = outputs['sent_mask'][0]
    num_sents = sent_mask.sum().item()
    if num_sents == 0: return [], sentences[:0]
    
    p_class = outputs['p_class'][0]
    final_sentences = sentences[:num_sents]

    if num_sents <= 1:
        preds = (p_class[sent_mask] > 0.5).int().cpu().tolist()
        return preds, final_sentences

    p_trans = outputs['p_trans'][0]
    z_arb = outputs['z_arb'][0]
    final_probs = torch.zeros(num_sents, device=device)
    conflict_score = torch.abs(p_trans - torch.abs(p_class[1:num_sents] - p_class[:num_sents-1]))

    for j in range(num_sents):
        c_j_minus_1 = conflict_score[j-1] if j > 0 else -1
        c_j = conflict_score[j] if j < num_sents - 1 else -1
        c_max = max(c_j_minus_1, c_j)
        if c_max > threshold:
            if c_j_minus_1 >= c_j: final_probs[j] = torch.sigmoid(z_arb[j-1, 1])
            else: final_probs[j] = torch.sigmoid(z_arb[j, 0])
        else:
            final_probs[j] = p_class[j]
            
    preds = (final_probs > 0.5).int().cpu().tolist()
    return preds, final_sentences

def main(args):
    device = 'cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu'
    print(f"Using device: {device}")

    # Load Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = MixtU(model_name=args.model_name, hidden_dim=args.hidden_dim, device=device).to(device)
    
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Model loaded successfully from {args.model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at '{args.model_path}'. Please provide a valid path.")
        exit()

    # Predict
    predictions, processed_sentences = predict_document(
        model, tokenizer, args.text, device, args.max_length, args.inference_threshold
    )
    
    # Print results
    print("\n--- Prediction Results ---")
    print("Document analyzed:")
    for sent, pred in zip(processed_sentences, predictions):
        label = "AI-Generated" if pred == 1 else "Human-Written"
        print(f"[{label}]\t {sent}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict sentence-level authorship of a document using a trained MixtU model.")
    
    parser.add_argument('--model-path', type=str, required=True, help='Path to the trained .pth model file.')
    parser.add_argument('--text', type=str, required=True, help='The text document to analyze, enclosed in quotes.')
    parser.add_argument('--model-name', type=str, default='qwen2', help='Name of the transformer model used for training.')
    parser.add_argument('--max-length', type=int, default=512, help='Maximum token length for the document.')
    parser.add_argument('--hidden-dim', type=int, default=768, help='Hidden dimension of the transformer model.')
    parser.add_argument('--inference-threshold', type=float, default=0.5, help='Conflict threshold (tau) for arbiter logic.')
    parser.add_argument('--force-cpu', action='store_true', help='Force use of CPU even if CUDA is available.')

    args = parser.parse_args()
    main(args)
