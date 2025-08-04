# dataset.py
import torch
from torch.utils.data import Dataset

class MixedTextDataset(Dataset):
    """
    Custom PyTorch Dataset for loading and tokenizing mixed-author text data
    from the pre-processed JSON file.
    """
    def __init__(self, data_list, tokenizer, max_length):
        self.data = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sep_token = tokenizer.sep_token

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        doc = self.data[idx]
        sentences = doc['sentences']
        labels = doc['labels']

        # Join sentences with the [SEP] token to form a single input stream
        full_text = f" {self.sep_token} ".join(sentences)
        
        tokenized = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)
        
        # Find indices of [SEP] tokens to identify sentence boundaries
        sep_indices = [i for i, token_id in enumerate(input_ids) if token_id == self.tokenizer.sep_token_id]
        
        # The representation for sentence `i` is the embedding of the `i-1`-th [SEP] token.
        # The first sentence is represented by the [CLS] token at index 0.
        sentence_repr_indices = [0] 
        if len(sentences) > 1:
            sentence_repr_indices.extend(sep_indices[:-1])
        
        num_sentences = len(sentence_repr_indices)
        
        # Ensure labels match the number of sentences that fit in max_length
        final_labels = labels[:num_sentences]
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(final_labels, dtype=torch.float),
            "sentence_repr_indices": torch.tensor(sentence_repr_indices, dtype=torch.long)
        }
