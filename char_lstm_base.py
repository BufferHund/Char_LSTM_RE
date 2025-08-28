import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import logging

# --- 1. Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("A3_training_small.log"),
        logging.StreamHandler()
    ]
)

# --- 2. Configuration and Hyperparameters ---
# Using a subset of data allows for more epochs in a reasonable time.
NUM_ROWS_TO_LOAD = 20000 # Using a subset of the data
SEQUENCE_LENGTH = 100
BATCH_SIZE = 128
HIDDEN_SIZE = 256
EMBEDDING_DIM = 128
NUM_LAYERS = 2
LEARNING_RATE = 0.002
EPOCHS = 10 # We can afford more epochs with a smaller dataset
GENERATION_LENGTH = 500
MODEL_SAVE_PATH = "char_lstm_jokes_small_model.pth"
DATA_FILE = "shortjokes.csv"

# --- 3. Data Preprocessing ---
def load_data(file_path, num_rows):
    """Loads a subset of joke data from CSV and creates character mappings."""
    logging.info(f"Loading data from {file_path} (first {num_rows} rows)...")
    try:
        # Use nrows to read only the top part of the file, which is very memory-efficient
        df = pd.read_csv(file_path, nrows=num_rows)
        text = "
".join(df['Joke'].dropna().astype(str))
    except FileNotFoundError:
        logging.error(f"Data file not found at {file_path}")
        return None, None, None, None
    except KeyError:
        logging.error(f"'Joke' column not found in {file_path}. Please check the CSV format.")
        return None, None, None, None

    chars = sorted(list(set(text)))
    char_to_int = {ch: i for i, ch in enumerate(chars)}
    int_to_char = {i: ch for i, ch in enumerate(chars)}
    
    logging.info(f"Total characters in subset: {len(text)}")
    logging.info(f"Vocabulary size: {len(chars)}")
    
    return text, chars, char_to_int, int_to_char

class TextDataset(Dataset):
    def __init__(self, text, char_to_int, seq_length):
        self.text = text
        self.char_to_int = char_to_int
        self.seq_length = seq_length

    def __len__(self):
        return len(self.text) - self.seq_length

    def __getitem__(self, idx):
        input_seq_str = self.text[idx : idx + self.seq_length]
        target_seq_str = self.text[idx + 1 : idx + self.seq_length + 1]
        input_seq = torch.tensor([self.char_to_int[s] for s in input_seq_str], dtype=torch.long)
        target_seq = torch.tensor([self.char_to_int[s] for s in target_seq_str], dtype=torch.long)
        return input_seq, target_seq

# --- 4. Network Architecture ---
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers):
        super(CharLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        output = self.fc(output)
        return output, hidden

    def init_hidden(self, batch_size, device):
        weight = next(self.parameters()).data
        hidden = (weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device),
                  weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device))
        return hidden

# --- 5. Training and Generation Functions (Identical to before) ---
def train(model, dataloader, epochs, learning_rate, device, n_vocab):
    logging.info("--- Starting Training ---")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        hidden = model.init_hidden(BATCH_SIZE, device)
        for i, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            hidden = tuple([h.detach() for h in hidden])
            model.zero_grad()
            outputs, hidden = model(inputs, hidden)
            loss = criterion(outputs.view(-1, n_vocab), targets.view(-1))
            loss.backward()
            optimizer.step()
            if i % 100 == 0:
                logging.info(f"Epoch [{epoch+1}/{epochs}], Step [{i}/{len(dataloader)}], Loss: {loss.item():.4f}")
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
    logging.info(f"--- Training Finished. Model saved to {MODEL_SAVE_PATH} ---")

def generate(model, char_to_int, int_to_char, device, seed_char='Q', length=GENERATION_LENGTH):
    logging.info("--- Generating Text ---")
    model.to(device)
    model.eval()
    n_vocab = len(char_to_int)
    result = [seed_char]
    hidden = model.init_hidden(1, device)
    input_char = torch.tensor([[char_to_int.get(seed_char, 0)]], dtype=torch.long).to(device)
    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_char, hidden)
            probabilities = torch.softmax(output[0, -1], dim=0).cpu().numpy()
            next_char_idx = np.random.choice(n_vocab, p=probabilities)
            input_char = torch.tensor([[next_char_idx]], dtype=torch.long).to(device)
            result.append(int_to_char[next_char_idx])
    generated_text = "".join(result)
    logging.info("--- Generated Sample ---
" + generated_text)
    return generated_text

# --- 6. Main Execution Block ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    if not os.path.exists(DATA_FILE):
        logging.warning(f"{DATA_FILE} not found. Creating a dummy file.")
        dummy_data = {'ID': [1, 2], 'Joke': ["What do you call a fake noodle? An Impasta.", "I don't trust stairs. They're always up to something."]}
        pd.DataFrame(dummy_data).to_csv(DATA_FILE, index=False)

    text, chars, char_to_int, int_to_char = load_data(DATA_FILE, NUM_ROWS_TO_LOAD)
    if text is None: return

    dataset = TextDataset(text, char_to_int, SEQUENCE_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    n_vocab = len(chars)

    model = CharLSTM(n_vocab, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)
    train(model, dataloader, EPOCHS, LEARNING_RATE, device, n_vocab)
    generate(model, char_to_int, int_to_char, device)

if __name__ == "__main__":
    main()