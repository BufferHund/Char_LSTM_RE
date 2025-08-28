import torch
from torch.utils.data import Dataset
import pandas as pd
import logging
from collections import Counter
import os

# --- 1. Configuration ---
DATA_FILE = "shortjokes.csv"
NUM_ROWS_TO_LOAD = 20000  # Or use config.NUM_ROWS_TO_LOAD
WORD_SEQ_LENGTH = 10      # Or use config.WORD_SEQ_LENGTH
MIN_CHAR_FREQ = 1

# --- 2. Vocabulary Class (for Characters) ---
class CharVocabulary:
    def __init__(self, min_freq=1):
        # <pad> is for padding sequences to the same length
        # <s> is start-of-word, </s> is end-of-word
        # <unk> is for unknown characters
        self.itos = {0: '<pad>', 1: '<s>', 2: '</s>', 3: '<unk>'}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.min_freq = min_freq

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, char_list):
        char_counts = Counter(char for char in char_list)
        for char, count in char_counts.items():
            if count >= self.min_freq and char not in self.stoi:
                idx = len(self.itos)
                self.itos[idx] = char
                self.stoi[char] = idx

# --- 3. Data Loading and Preprocessing ---
def load_and_process_data(file_path, num_rows, split_ratio=0.9):
    """Loads joke data, builds a character vocabulary, and tokenizes into character tensors."""
    logging.info(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path, nrows=num_rows)
        # Tokenize sentences into words, lowercase, and filter empty strings
        sentences = [[word for word in s.split(' ') if word] for s in df['Joke'].dropna().astype(str).str.lower()]
    except (FileNotFoundError, KeyError) as e:
        logging.error(f"Error loading data: {e}")
        return None, None, None

    # Split sentences into training and validation sets
    split_idx = int(len(sentences) * split_ratio)
    train_sentences = sentences[:split_idx]
    val_sentences = sentences[split_idx:]
    logging.info(f"Splitting data: {len(train_sentences)} training sentences, {len(val_sentences)} validation sentences.")

    # Build character vocabulary based ONLY on the training set characters
    train_chars = [char for sentence in train_sentences for word in sentence for char in word]
    char_vocab = CharVocabulary(min_freq=MIN_CHAR_FREQ)
    char_vocab.build_vocabulary(train_chars)
    logging.info(f"Character vocabulary size: {len(char_vocab)}")

    # Function to convert a list of sentences (lists of words) to a flat list of character-indexed tensors
    def convert_words_to_tensors(sents, vocab):
        tensor_list = []
        for sentence in sents:
            for word in sentence:
                indices = [vocab.stoi.get(c, vocab.stoi['<unk>']) for c in word]
                tensor_list.append(torch.tensor(indices, dtype=torch.long))
        return tensor_list

    train_indexed_words = convert_words_to_tensors(train_sentences, char_vocab)
    val_indexed_words = convert_words_to_tensors(val_sentences, char_vocab)

    return train_indexed_words, val_indexed_words, char_vocab

# --- 4. Hierarchical Dataset ---
class HCLMDataset(Dataset):
    def __init__(self, indexed_words, word_seq_length):
        self.indexed_words = indexed_words
        self.word_seq_length = word_seq_length

    def __len__(self):
        # We need `word_seq_length` for context and 1 for the target
        return len(self.indexed_words) - self.word_seq_length

    def __getitem__(self, idx):
        # Context: a list of character-indexed tensors
        context_words = self.indexed_words[idx : idx + self.word_seq_length]
        
        # Target: a single character-indexed tensor
        target_word = self.indexed_words[idx + self.word_seq_length]

        return context_words, target_word

# Example of how to use it:
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    if not os.path.exists(DATA_FILE):
        dummy_data = {'ID': [1, 2], 'Joke': ["a man walks into a bar .", "ouch ."]}
        pd.DataFrame(dummy_data).to_csv(DATA_FILE, index=False)

    train_words, val_words, char_vocab = load_and_process_data(DATA_FILE, num_rows=100)
    if train_words:
        dataset = HCLMDataset(train_words, word_seq_length=5)
        logging.info(f"Successfully created dataset with {len(dataset)} samples.")
        
        # Print one sample
        context, target = dataset[0]
        logging.info(f"Sample Context (list of tensors): {[c.tolist() for c in context]}")
        logging.info(f"Sample Target Tensor: {target.tolist()}")
