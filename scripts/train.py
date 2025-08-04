# train.py
import json
import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
import warnings

from mixtu_model import MixtU
from dataset import MixedTextDataset

warnings.filterwarnings("ignore")

def evaluate(model, dataloader, device, threshold, description="Evaluating"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=description)
        for batch in pbar:
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                sentence_repr_indices=batch['sentence_repr_indices'].to(device)
            )
            true_labels_b = batch['labels']

            for i in range(batch['input_ids'].size(0)):
                sent_mask = outputs['sent_mask'][i]
                num_sents = sent_mask.sum().item()
                if num_sents == 0: continue
                
                labels = true_labels_b[i][:num_sents].int().tolist()
                p_class = outputs['p_class'][i]

                if num_sents <= 1:
                    preds = (p_class[sent_mask] > 0.5).int().cpu().tolist()
                else:
                    p_trans = outputs['p_trans'][i]
                    z_arb = outputs['z_arb'][i]
                    final_probs = torch.zeros(num_sents, device=device)
                    conflict_score = torch.abs(p_trans - torch.abs(p_class[1:num_sents] - p_class[:num_sents-1]))

                    for j in range(num_sents):
                        c_j_minus_1 = conflict_score[j-1] if j > 0 else -1
                        c_j = conflict_score[j] if j < num_sents - 1 else -1
                        c_max = max(c_j_minus_1, c_j)

                        if c_max > threshold:
                            if c_j_minus_1 >= c_j:
                                final_probs[j] = torch.sigmoid(z_arb[j-1, 1])
                            else:
                                final_probs[j] = torch.sigmoid(z_arb[j, 0])
                        else:
                            final_probs[j] = p_class[j]
                    preds = (final_probs > 0.5).int().cpu().tolist()
                
                all_preds.extend(preds)
                all_labels.extend(labels)

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    print(f"{description} Results: Accuracy = {accuracy:.4f}, F1-Score = {f1:.4f}")
    return f1

def main(args):
    device = 'cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu'
    print(f"Using device: {device}")

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Load Data
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at '{args.data_path}'")
        exit()

    print(f"Loading data from: {args.data_path}")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        full_data = json.load(f)
    
    # Split Dataset
    test_size = int(len(full_data) * args.test_split)
    train_size = len(full_data) - test_size
    train_data, test_data = random_split(
        full_data, [train_size, test_size],
        generator=torch.Generator().manual_seed(args.seed) 
    )

    train_dataset = MixedTextDataset(train_data, tokenizer, args.max_length)
    test_dataset = MixedTextDataset(test_data, tokenizer, args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"Dataset split: {len(train_dataset)} training, {len(test_dataset)} testing samples.")

    # Initialize Model and Optimizer
    model = MixtU(model_name=args.model_name, hidden_dim=args.hidden_dim, device=device).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Training Loop
    best_test_f1 = -1.0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} Training")
        for batch in pbar:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                sentence_repr_indices=batch['sentence_repr_indices'].to(device),
                labels=batch['labels'].to(device)
            )
            loss = outputs.get('total_loss')
            if loss is not None and loss > 0:
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Avg Training Loss: {avg_loss:.4f}")
        
        # Evaluate on test set
        test_f1 = evaluate(model, test_loader, device, args.inference_threshold, "Testing on Test Set")
        
        if test_f1 > best_test_f1:
            best_test_f1 = test_f1
            torch.save(model.state_dict(), args.model_save_path)
            print(f"✅ New best model saved with Test F1-score: {best_test_f1:.4f}")

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{args.model_save_path}' with F1-score: {best_test_f1:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the MixtU model for mixed-text detection.")
    
    # Paths and Core Config
    parser.add_argument('--data-path', type=str, default='mixed_arxiv_dataset.json', help='Path to the JSON dataset file.')
    parser.add_argument('--model-save-path', type=str, default='best_mixtu_model.pth', help='Path to save the best trained model.')
    parser.add_argument('--model-name', type=str, default='qwen2', help='Name of the transformer model from Hugging Face.')
    
    # Training Hyperparameters
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for training and evaluation.')
    parser.add_argument('--learning-rate', type=float, default=2e-5, help='Learning rate for the optimizer.')
    parser.add_argument('--max-length', type=int, default=512, help='Maximum token length for input documents.')
    parser.add_argument('--hidden-dim', type=int, default=768, help='Hidden dimension of the transformer model.')
    
    # Logic and System Config
    parser.add_argument('--test-split', type=float, default=0.2, help='Proportion of data to use for testing.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible splits.')
    parser.add_argument('--inference-threshold', type=float, default=0.5, help='Conflict threshold (tau) for arbiter-based inference.')
    parser.add_argument('--force-cpu', action='store_true', help='Force use of CPU even if CUDA is available.')

    args = parser.parse_args()
    main(args)
