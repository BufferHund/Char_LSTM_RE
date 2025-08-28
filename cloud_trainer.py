
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd
import numpy as np
import logging
import os
import collections
from collections import Counter

# --- 1. Configuration ---
# You can adjust these hyperparameters for your cloud training session

# Data
DATA_FILE = "shortjokes.csv"
NUM_ROWS_TO_LOAD = 20000  # Use more data on a powerful machine
WORD_SEQ_LENGTH = 10
MIN_CHAR_FREQ = 1

# Model Dimensions
WORD_EMBEDDING_DIM = 256
CHAR_EMBEDDING_DIM = 128
WORD_HIDDEN_SIZE = 256
CHAR_HIDDEN_SIZE = 256
WORD_NUM_LAYERS = 2
CHAR_NUM_LAYERS = 2
CACHE_SIZE = 1000

# Training
BATCH_SIZE = 64
LEARNING_RATE = 0.002
EPOCHS = 10
MODEL_SAVE_PATH = "hierarchical_model_cloud.pth"


# --- 2. Data Handling ---

class CharVocabulary:
    """Manages the character vocabulary."""
    def __init__(self, min_freq=1):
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

def load_and_process_data(file_path, num_rows, split_ratio=0.9):
    """Loads data, builds char vocabulary, and tokenizes into word tensors."""
    logging.info(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path, nrows=num_rows)
        sentences = [[word for word in s.split(' ') if word] for s in df['Joke'].dropna().astype(str).str.lower()]
    except (FileNotFoundError, KeyError) as e:
        logging.error(f"Error loading data: {e}")
        return None, None, None

    split_idx = int(len(sentences) * split_ratio)
    train_sentences = sentences[:split_idx]
    val_sentences = sentences[split_idx:]
    logging.info(f"Splitting data: {len(train_sentences)} training, {len(val_sentences)} validation sentences.")

    train_chars = [char for sentence in train_sentences for word in sentence for char in word]
    char_vocab = CharVocabulary(min_freq=MIN_CHAR_FREQ)
    char_vocab.build_vocabulary(train_chars)
    logging.info(f"Character vocabulary size: {len(char_vocab)}")

    def convert_words_to_tensors(sents, vocab):
        return [torch.tensor([vocab.stoi.get(c, vocab.stoi['<unk>']) for c in word], dtype=torch.long) for s in sents for word in s]

    train_indexed_words = convert_words_to_tensors(train_sentences, char_vocab)
    val_indexed_words = convert_words_to_tensors(val_sentences, char_vocab)

    return train_indexed_words, val_indexed_words, char_vocab

class HCLMDataset(Dataset):
    """Dataset to provide context-target word pairs."""
    def __init__(self, indexed_words, word_seq_length):
        self.indexed_words = indexed_words
        self.word_seq_length = word_seq_length

    def __len__(self):
        return len(self.indexed_words) - self.word_seq_length

    def __getitem__(self, idx):
        context_words = self.indexed_words[idx : idx + self.word_seq_length]
        target_word = self.indexed_words[idx + self.word_seq_length]
        return context_words, target_word


# --- 3. Model Architecture ---

class CharLSTM(nn.Module):
    """A character-level LSTM module for encoding/decoding words."""
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers):
        super(CharLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)

    def forward(self, x, hidden):
        embedded = self.embedding(x)
        return self.lstm(embedded, hidden)

    def init_hidden(self, batch_size, device):
        weight = next(self.parameters()).data
        return (weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device),
                weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device))

class HCLM_Cache(nn.Module):
    """The Hierarchical Character Language Model with Cache."""
    def __init__(self, char_vocab_size, char_embedding_dim, word_hidden_size, 
                 char_hidden_size, word_num_layers, char_num_layers, cache_size):
        super(HCLM_Cache, self).__init__()
        self.char_vocab_size = char_vocab_size
        self.char_embedding_dim = char_embedding_dim
        self.word_hidden_size = word_hidden_size
        self.char_hidden_size = char_hidden_size
        self.word_num_layers = word_num_layers
        self.char_num_layers = char_num_layers

        self.char_encoder = CharLSTM(char_vocab_size, char_embedding_dim, char_hidden_size, char_num_layers)
        self.word_lstm = nn.LSTM(char_hidden_size, word_hidden_size, word_num_layers, batch_first=True)
        self.char_decoder = CharLSTM(char_vocab_size, char_embedding_dim, char_hidden_size, char_num_layers)
        self.char_fc = nn.Linear(char_hidden_size, char_vocab_size)
        
        self.word_to_char_hidden = nn.Linear(word_hidden_size, char_hidden_size * char_num_layers)
        self.word_to_char_cell = nn.Linear(word_hidden_size, char_hidden_size * char_num_layers)

        self.cache_size = cache_size
        self.cache_values = collections.deque(maxlen=cache_size)
        self.cache_keys = collections.deque(maxlen=cache_size)

        self.gate_mlp = nn.Sequential(
            nn.Linear(word_hidden_size, word_hidden_size // 2), nn.Tanh(),
            nn.Linear(word_hidden_size // 2, 1), nn.Sigmoid()
        )
        self.attention_w = nn.Linear(word_hidden_size, word_hidden_size, bias=False)
        self.attention_v = nn.Parameter(torch.randn(word_hidden_size))

    def init_hidden(self, batch_size, device):
        weight = next(self.parameters()).data
        return (weight.new(self.word_num_layers, batch_size, self.word_hidden_size).zero_().to(device),
                weight.new(self.word_num_layers, batch_size, self.word_hidden_size).zero_().to(device))

    def forward(self, context_words_padded, target_chars_padded, unpadded_targets):
        batch_size = context_words_padded.size(0)
        seq_len = context_words_padded.size(1)
        device = context_words_padded.device

        word_vectors = []
        for i in range(seq_len):
            char_encoder_hidden = self.char_encoder.init_hidden(batch_size, device)
            _, (char_encoder_hidden, _) = self.char_encoder(context_words_padded[:, i, :], char_encoder_hidden)
            word_vectors.append(char_encoder_hidden[-1])
        
        word_vectors_tensor = torch.stack(word_vectors, dim=1)
        _, (word_hidden, _) = self.word_lstm(word_vectors_tensor)
        word_context_vector = word_hidden[-1]

        char_decoder_state = (
            self.word_to_char_hidden(word_context_vector).view(self.char_num_layers, batch_size, self.char_hidden_size),
            self.word_to_char_cell(word_context_vector).view(self.char_num_layers, batch_size, self.char_hidden_size)
        )
        
        char_decoder_output, _ = self.char_decoder(target_chars_padded[:, :-1], char_decoder_state)
        char_predictions = self.char_fc(char_decoder_output)
        
        gen_loss = F.cross_entropy(char_predictions.transpose(1, 2), target_chars_padded[:, 1:], reduction='none')
        log_p_gen = -torch.sum(gen_loss, dim=1)

        log_p_copy = torch.full((batch_size,), -1e9, device=device)
        if len(self.cache_keys) > 0:
            cache_keys_tensor = torch.stack(list(self.cache_keys), dim=0).to(device)
            att_hidden = self.attention_w(cache_keys_tensor).unsqueeze(0)
            att_query = word_context_vector.unsqueeze(1)
            scores = torch.sum(self.attention_v * torch.tanh(att_hidden + att_query), dim=-1)
            p_copy_dist = torch.softmax(scores, dim=1)
            p_copy_word = torch.zeros(batch_size, device=device)
            for i in range(batch_size):
                target_word_tensor = unpadded_targets[i]
                for j, cached_word_tensor in enumerate(self.cache_values):
                    if torch.equal(target_word_tensor.to(device), cached_word_tensor.to(device)):
                        p_copy_word[i] += p_copy_dist[i, j]
            log_p_copy = torch.log(p_copy_word + 1e-9)

        lambda_gate = self.gate_mlp(word_context_vector).squeeze(-1)
        log_1_minus_lambda = torch.log(1 - lambda_gate + 1e-9)
        log_lambda = torch.log(lambda_gate + 1e-9)
        log_p_gen_contrib = log_1_minus_lambda + log_p_gen
        log_p_copy_contrib = log_lambda + log_p_copy
        max_val = torch.max(log_p_gen_contrib, log_p_copy_contrib)
        final_log_prob = max_val + torch.log(torch.exp(log_p_gen_contrib - max_val) + torch.exp(log_p_copy_contrib - max_val))

        return final_log_prob, word_context_vector

    def update_cache(self, word_tensors, context_vectors):
        for word_tensor, context_vec in zip(word_tensors, context_vectors):
            self.cache_values.append(word_tensor.detach().cpu())
            self.cache_keys.append(context_vec.detach().cpu())


# --- 4. Evaluation and Generation ---

def evaluate_bpc(model, dataloader, char_vocab, device):
    """Calculates the bits-per-character (BPC)."""
    model.eval()
    total_log_prob = 0
    total_chars = 0
    model.cache_keys.clear()
    model.cache_values.clear()
    with torch.no_grad():
        for batch in dataloader:
            if batch is None: continue
            context_words, target_chars, unpadded_targets = batch
            context_words, target_chars = context_words.to(device), target_chars.to(device)
            log_prob, context_vectors = model(context_words, target_chars, unpadded_targets)
            model.update_cache(unpadded_targets, context_vectors)
            total_log_prob += log_prob.sum().item()
            for word_tensor in unpadded_targets:
                total_chars += len(word_tensor) + 1
    if total_chars == 0: return float('inf')
    return - (total_log_prob / total_chars) / np.log(2)

def generate_sequence(model, char_vocab, seed_text, max_len, device):
    """Generates a sequence of words using greedy decoding."""
    model.eval()
    model.to(device)
    logging.info(f"--- Generating Text (Seed: '{seed_text}') ---")
    model.cache_keys.clear()
    model.cache_values.clear()
    seed_words = [word for word in seed_text.lower().split(' ') if word]
    generated_words = list(seed_words)
    with torch.no_grad():
        context_tensors = [torch.tensor([char_vocab.stoi.get(c, char_vocab.stoi['<unk>']) for c in word], dtype=torch.long) for word in seed_words]
        word_lstm_hidden = model.init_hidden(1, device)
        for word_tensor in context_tensors:
            word_tensor_b = word_tensor.unsqueeze(0).to(device)
            char_encoder_hidden = model.char_encoder.init_hidden(1, device)
            _, (char_encoder_hidden, _) = model.char_encoder(word_tensor_b, char_encoder_hidden)
            word_vec = char_encoder_hidden[-1].unsqueeze(0)
            _, word_lstm_hidden = model.word_lstm(word_vec, word_lstm_hidden)
            model.update_cache([word_tensor], word_lstm_hidden[0][-1])
        word_context_vector = word_lstm_hidden[0][-1]
        for _ in range(max_len):
            lambda_gate = model.gate_mlp(word_context_vector).squeeze()
            use_copy = (1 - lambda_gate).item() > 0.5 and len(model.cache_keys) > 0
            new_word_str, new_word_tensor = "", None
            if use_copy:
                cache_keys_tensor = torch.stack(list(model.cache_keys), dim=0).to(device)
                att_hidden = model.attention_w(cache_keys_tensor).unsqueeze(0)
                att_query = word_context_vector.unsqueeze(0)
                scores = torch.sum(model.attention_v * torch.tanh(att_hidden + att_query), dim=-1)
                copy_idx = torch.argmax(scores, dim=1).item()
                new_word_tensor = list(model.cache_values)[copy_idx]
                new_word_str = "".join([char_vocab.itos[i.item()] for i in new_word_tensor])
            else:
                char_decoder_state = (model.word_to_char_hidden(word_context_vector).view(model.char_num_layers, 1, model.char_hidden_size),
                                      model.word_to_char_cell(word_context_vector).view(model.char_num_layers, 1, model.char_hidden_size))
                char_input = torch.tensor([[char_vocab.stoi['<s>']]], dtype=torch.long, device=device)
                generated_chars = []
                for _ in range(30):
                    decoder_output, char_decoder_state = model.char_decoder(char_input, char_decoder_state)
                    char_preds = model.char_fc(decoder_output.squeeze(1))
                    next_char_idx = torch.argmax(F.softmax(char_preds, dim=1), dim=1).item()
                    if next_char_idx == char_vocab.stoi['</s>']: break
                    generated_chars.append(next_char_idx)
                    char_input = torch.tensor([[next_char_idx]], dtype=torch.long, device=device)
                new_word_tensor = torch.tensor(generated_chars, dtype=torch.long)
                new_word_str = "".join([char_vocab.itos[i] for i in generated_chars])
            if not new_word_str: break
            generated_words.append(new_word_str)
            new_word_tensor_b = new_word_tensor.unsqueeze(0).to(device)
            char_encoder_hidden = model.char_encoder.init_hidden(1, device)
            _, (char_encoder_hidden, _) = model.char_encoder(new_word_tensor_b, char_encoder_hidden)
            word_vec = char_encoder_hidden[-1].unsqueeze(0)
            _, word_lstm_hidden = model.word_lstm(word_vec, word_lstm_hidden)
            word_context_vector = word_lstm_hidden[0][-1]
            model.update_cache([new_word_tensor], [word_context_vector])
    return " ".join(generated_words)


# --- 5. Main Execution Block ---

def main():
    # Setup device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Ensure data file exists
    if not os.path.exists(DATA_FILE):
        logging.warning(f"{DATA_FILE} not found. Creating a dummy file.")
        pd.DataFrame({'Joke': ["What do you call a fake noodle? An Impasta."]}) .to_csv(DATA_FILE, index=False)

    # Load data
    train_indexed_words, val_indexed_words, char_vocab = load_and_process_data(DATA_FILE, NUM_ROWS_TO_LOAD)
    if not train_indexed_words:
        logging.error("Failed to load data. Exiting.")
        return

    train_dataset = HCLMDataset(train_indexed_words, WORD_SEQ_LENGTH)
    val_dataset = HCLMDataset(val_indexed_words, WORD_SEQ_LENGTH)

    def collate_fn(batch):
        contexts, unpadded_targets = zip(*batch)
        all_context_words = [word for context in contexts for word in context]
        if not all_context_words: return None
        padded_contexts_words = nn.utils.rnn.pad_sequence(all_context_words, batch_first=True, padding_value=char_vocab.stoi['<pad>'])
        padded_contexts = padded_contexts_words.view(len(contexts), WORD_SEQ_LENGTH, -1)
        s_token = torch.tensor([char_vocab.stoi['<s>']], dtype=torch.long)
        eos_token = torch.tensor([char_vocab.stoi['</s>']], dtype=torch.long)
        processed_targets = [torch.cat([s_token, t, eos_token]) for t in unpadded_targets]
        padded_targets = nn.utils.rnn.pad_sequence(processed_targets, batch_first=True, padding_value=char_vocab.stoi['<pad>'])
        return padded_contexts, padded_targets, list(unpadded_targets)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    # Initialize model and optimizer
    model = HCLM_Cache(
        char_vocab_size=len(char_vocab), char_embedding_dim=CHAR_EMBEDDING_DIM,
        word_hidden_size=WORD_HIDDEN_SIZE, char_hidden_size=CHAR_HIDDEN_SIZE,
        word_num_layers=WORD_NUM_LAYERS, char_num_layers=CHAR_NUM_LAYERS,
        cache_size=CACHE_SIZE
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop ---
    logging.info("--- Starting Training ---")
    best_val_bpc = float('inf')
    for epoch in range(EPOCHS):
        model.train()
        total_loss, num_batches = 0, 0
        for i, batch in enumerate(train_dataloader):
            if batch is None: continue
            context_words, target_chars, unpadded_targets = batch
            context_words, target_chars = context_words.to(device), target_chars.to(device)
            optimizer.zero_grad()
            final_log_prob, word_context_vector = model(context_words, target_chars, unpadded_targets)
            loss = -final_log_prob.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            model.update_cache(unpadded_targets, word_context_vector)
            total_loss += loss.item()
            num_batches += 1
            if i > 0 and i % 200 == 0:
                logging.info(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i}/{len(train_dataloader)}], Loss: {(total_loss/num_batches):.4f}")
        
        # --- Validation ---
        val_bpc = evaluate_bpc(model, val_dataloader, char_vocab, device)
        logging.info(f"--- Epoch {epoch+1} Finished. Validation BPC: {val_bpc:.4f} ---")
        if val_bpc < best_val_bpc:
            best_val_bpc = val_bpc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            logging.info(f"New best model saved to {MODEL_SAVE_PATH} (BPC: {best_val_bpc:.4f})")

    logging.info("--- Training Finished ---")
    
    # --- Final Generation ---
    logging.info("Loading best model for final sample generation...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    generated_text = generate_sequence(
        model, char_vocab, 
        seed_text="what is the difference between", 
        max_len=30, device=device
    )
    logging.info("--- Final Generated Sample ---")
    print(generated_text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main()
