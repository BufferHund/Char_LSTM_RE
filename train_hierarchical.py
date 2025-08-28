import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from hierarchical_data import load_and_process_data, HCLMDataset
from hierarchical_model import HCLM_Cache
import config
import logging
import os
import pandas as pd

# --- Training Function ---
def train():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logging.info(f"Using device: {device}")

    # 1. Load Data and create datasets
    logging.info("--- Loading and Processing Data ---")
    
    # Create a dummy jokes file if it doesn't exist
    if not os.path.exists(config.DATA_FILE):
        logging.warning(f"{config.DATA_FILE} not found. Creating a dummy file.")
        dummy_data = {'ID': [1, 2], 'Joke': ["What do you call a fake noodle? An Impasta.", "I don't trust stairs. They're always up to something."]}
        pd.DataFrame(dummy_data).to_csv(config.DATA_FILE, index=False)

    train_indexed_words, val_indexed_words, char_vocab = load_and_process_data(
        config.DATA_FILE, config.NUM_ROWS_TO_LOAD
    )

    if not train_indexed_words:
        logging.error("Failed to load data. Exiting.")
        return

    train_dataset = HCLMDataset(train_indexed_words, config.WORD_SEQ_LENGTH)
    val_dataset = HCLMDataset(val_indexed_words, config.WORD_SEQ_LENGTH)

    def collate_fn(batch):
        contexts, unpadded_targets = zip(*batch)
        
        # Pad all context words to the max length within the batch
        all_context_words = [word for context in contexts for word in context]
        if not all_context_words: return None # Skip empty batches
        
        padded_contexts_words = nn.utils.rnn.pad_sequence(all_context_words, batch_first=True, padding_value=char_vocab.stoi['<pad>'])
        
        padded_contexts = padded_contexts_words.view(len(contexts), config.WORD_SEQ_LENGTH, -1)

        # Add <s> and </s> to targets and pad them
        s_token = torch.tensor([char_vocab.stoi['<s>']], dtype=torch.long)
        eos_token = torch.tensor([char_vocab.stoi['</s>']], dtype=torch.long)
        
        processed_targets = [torch.cat([s_token, t, eos_token]) for t in unpadded_targets]
        padded_targets = nn.utils.rnn.pad_sequence(processed_targets, batch_first=True, padding_value=char_vocab.stoi['<pad>'])

        return padded_contexts, padded_targets, list(unpadded_targets)

    train_dataloader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, collate_fn=collate_fn)

    logging.info("--- Data Loaded ---")

    # 2. Initialize Model, Loss, and Optimizer
    model = HCLM_Cache(
        char_vocab_size=len(char_vocab),
        char_embedding_dim=config.CHAR_EMBEDDING_DIM,
        word_hidden_size=config.WORD_HIDDEN_SIZE,
        char_hidden_size=config.CHAR_HIDDEN_SIZE,
        word_num_layers=config.WORD_NUM_LAYERS,
        char_num_layers=config.CHAR_NUM_LAYERS,
        cache_size=config.CACHE_SIZE
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    logging.info("--- Starting Training ---")

    # 3. Training Loop
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 0
        for i, batch in enumerate(train_dataloader):
            if batch is None: continue
            
            context_words, target_chars, unpadded_targets = batch
            context_words, target_chars = context_words.to(device), target_chars.to(device)
            
            optimizer.zero_grad()
            final_log_prob, word_context_vector = model(context_words, target_chars, unpadded_targets, char_vocab.stoi['<pad>'])
            
            loss = -final_log_prob.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            
            model.update_cache(unpadded_targets, word_context_vector)

            total_loss += loss.item()
            num_batches += 1

            if i > 0 and i % 20 == 0:
                avg_loss = total_loss / num_batches
                logging.info(f"Epoch [{epoch+1}/{config.EPOCHS}], Step [{i}/{len(train_dataloader)}], Loss: {avg_loss:.4f}")
        
        avg_epoch_loss = total_loss / num_batches if num_batches > 0 else 0
        logging.info(f"--- Epoch {epoch+1} Finished. Average Training Loss: {avg_epoch_loss:.4f} ---")
        
        # Validation would go here, but evaluation.py needs to be updated first.

        torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
        logging.info(f"Model saved to {config.MODEL_SAVE_PATH}")

    logging.info("--- Training Finished ---")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    train()