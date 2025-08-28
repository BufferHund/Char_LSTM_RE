import torch
import numpy as np
import logging
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import collections

from hierarchical_data import load_and_process_data, HCLMDataset, CharVocabulary
from hierarchical_model import HCLM_Cache
import config

# --- 1. Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation.log", mode='w'), # Overwrite log file
        logging.StreamHandler()
    ]
)

# --- 2. Evaluation Function ---
def evaluate_bpc(model, dataloader, char_vocab, device):
    """Calculates the bits-per-character (BPC) for the HCLM_Cache model."""
    model.eval()
    total_log_prob = 0
    total_chars = 0

    # Reset cache for a clean evaluation run
    model.cache_keys.clear()
    model.cache_values.clear()

    with torch.no_grad():
        for batch in dataloader:
            if batch is None: continue
            
            context_words, target_chars, unpadded_targets = batch
            context_words, target_chars = context_words.to(device), target_chars.to(device)

            log_prob, context_vectors = model(context_words, target_chars, unpadded_targets, char_vocab.stoi['<pad>'])
            model.update_cache(unpadded_targets, context_vectors) # Update cache during evaluation
            
            total_log_prob += log_prob.sum().item()
            
            for word_tensor in unpadded_targets:
                total_chars += len(word_tensor) + 1 # +1 for implicit </s>

    if total_chars == 0:
        return float('inf')

    bpc = - (total_log_prob / total_chars) / np.log(2)
    return bpc

# --- 3. Generation Function ---
def generate_sequence(model, char_vocab, seed_text, max_len, device):
    """Generates a sequence of words using the trained HCLM_Cache model."""
    model.eval()
    logging.info(f"--- Generating Text (Seed: '{seed_text}') ---")

    # Reset cache for generation
    model.cache_keys.clear()
    model.cache_values.clear()

    seed_words = [word for word in seed_text.lower().split(' ') if word]
    generated_words = list(seed_words)
    
    # --- Prime the model with the seed text ---
    word_context_vector = None
    with torch.no_grad():
        # Convert seed words to tensors
        context_tensors = [
            torch.tensor([char_vocab.stoi.get(c, char_vocab.stoi['<unk>']) for c in word], dtype=torch.long)
            for word in seed_words
        ]

        # Feed context words one by one to build up the initial context vector
        word_lstm_hidden = model.init_hidden(1, device)
        for word_tensor in context_tensors:
            word_tensor = word_tensor.unsqueeze(0).to(device) # Add batch dimension
            char_encoder_hidden = model.char_encoder.init_hidden(1, device)
            _, (char_encoder_hidden, _) = model.char_encoder(word_tensor, char_encoder_hidden)
            word_vec = char_encoder_hidden[-1].unsqueeze(0) # Keep batch dim for word_lstm
            
            _, word_lstm_hidden = model.word_lstm(word_vec, word_lstm_hidden)
            
            # Update cache with seed words
            model.update_cache([word_tensor.squeeze(0)], word_lstm_hidden[0][-1])

        word_context_vector = word_lstm_hidden[0][-1] # Use final context

    # --- Generation Loop ---
    with torch.no_grad():
        for _ in range(max_len):
            # 1. Get lambda and copy distribution from the current context
            lambda_gate = model.gate_mlp(word_context_vector).squeeze()
            
            # Decide whether to copy or generate
            # (1 - lambda) is the probability of copying
            use_copy = torch.bernoulli(1 - lambda_gate).item() == 1 and len(model.cache_keys) > 0

            new_word_str = ""
            new_word_tensor = None

            # 2. Perform Copy or Generation
            if use_copy:
                # --- COPY ---
                cache_keys_tensor = torch.stack(list(model.cache_keys), dim=0).to(device)
                att_hidden = model.attention_w(cache_keys_tensor).unsqueeze(0)
                att_query = word_context_vector.unsqueeze(0)
                scores = torch.sum(model.attention_v * torch.tanh(att_hidden + att_query), dim=-1)
                p_copy_dist = torch.softmax(scores, dim=1).squeeze(0)
                
                # Get the index of the word to copy
                copy_idx = torch.multinomial(p_copy_dist, 1).item()
                new_word_tensor = list(model.cache_values)[copy_idx]
                new_word_str = "".join([char_vocab.itos[i.item()] for i in new_word_tensor])
                logging.info(f"  (Copied '{new_word_str}')")

            else:
                # --- GENERATE ---
                char_decoder_hidden_init = model.word_to_char_hidden(word_context_vector).view(
                    model.char_num_layers, 1, model.char_hidden_size
                )
                char_decoder_cell_init = model.word_to_char_cell(word_context_vector).view(
                    model.char_num_layers, 1, model.char_hidden_size
                )
                char_decoder_state = (char_decoder_hidden_init, char_decoder_cell_init)

                # Start with <s> token
                char_input = torch.tensor([[char_vocab.stoi['<s>']]], dtype=torch.long, device=device)
                generated_chars = []
                for _ in range(30): # Max characters per word
                    decoder_output, char_decoder_state = model.char_decoder(char_input, char_decoder_state)
                    char_preds = model.char_fc(decoder_output.squeeze(1))
                    char_probs = F.softmax(char_preds, dim=1)
                    next_char_idx = torch.multinomial(char_probs, 1).item()
                    
                    if next_char_idx == char_vocab.stoi['</s>']:
                        break
                    
                    generated_chars.append(next_char_idx)
                    char_input = torch.tensor([[next_char_idx]], dtype=torch.long, device=device)
                
                new_word_tensor = torch.tensor(generated_chars, dtype=torch.long)
                new_word_str = "".join([char_vocab.itos[i] for i in generated_chars])
                logging.info(f"  (Generated '{new_word_str}')")

            if not new_word_str: # Break if generation fails
                break

            generated_words.append(new_word_str)

            # 3. Update context for the next step
            new_word_tensor_unsqueezed = new_word_tensor.unsqueeze(0).to(device)
            char_encoder_hidden = model.char_encoder.init_hidden(1, device)
            _, (char_encoder_hidden, _) = model.char_encoder(new_word_tensor_unsqueezed, char_encoder_hidden)
            word_vec = char_encoder_hidden[-1].unsqueeze(0)
            
            _, word_lstm_hidden = model.word_lstm(word_vec, word_lstm_hidden)
            word_context_vector = word_lstm_hidden[0][-1]
            
            # Update cache
            model.update_cache([new_word_tensor], [word_context_vector])

    return " ".join(generated_words)


# --- 4. Main Execution Block ---
if __name__ == "__main__":
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model_path = config.MODEL_SAVE_PATH
    
    logging.info("--- Loading Data and Vocabularies for Evaluation ---")
    _, val_indexed_words, char_vocab = load_and_process_data(config.DATA_FILE, config.NUM_ROWS_TO_LOAD)
    
    if not val_indexed_words:
        logging.error("Failed to load data for evaluation. Exiting.")
    else:
        val_dataset = HCLMDataset(val_indexed_words, config.WORD_SEQ_LENGTH)
        
        def collate_fn(batch):
            contexts, unpadded_targets = zip(*batch)
            all_context_words = [word for context in contexts for word in context]
            if not all_context_words: return None
            padded_contexts_words = nn.utils.rnn.pad_sequence(all_context_words, batch_first=True, padding_value=char_vocab.stoi['<pad>'])
            padded_contexts = padded_contexts_words.view(len(contexts), config.WORD_SEQ_LENGTH, -1)
            s_token = torch.tensor([char_vocab.stoi['<s>']], dtype=torch.long)
            eos_token = torch.tensor([char_vocab.stoi['</s>']], dtype=torch.long)
            processed_targets = [torch.cat([s_token, t, eos_token]) for t in unpadded_targets]
            padded_targets = nn.utils.rnn.pad_sequence(processed_targets, batch_first=True, padding_value=char_vocab.stoi['<pad>'])
            return padded_contexts, padded_targets, list(unpadded_targets)

        val_dataloader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, collate_fn=collate_fn)

        logging.info(f"--- Loading Model from {model_path} ---")
        model = HCLM_Cache(
            char_vocab_size=len(char_vocab),
            char_embedding_dim=config.CHAR_EMBEDDING_DIM,
            word_hidden_size=config.WORD_HIDDEN_SIZE,
            char_hidden_size=config.CHAR_HIDDEN_SIZE,
            word_num_layers=config.WORD_NUM_LAYERS,
            char_num_layers=config.CHAR_NUM_LAYERS,
            cache_size=config.CACHE_SIZE
        ).to(device)
        
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            logging.info("Model loaded successfully.")
            
            logging.info("--- Starting BPC Evaluation ---")
            bpc = evaluate_bpc(model, val_dataloader, char_vocab, device)
            logging.info(f"Evaluation finished. Validation BPC: {bpc:.4f}")

            # --- Generate a sample ---
            generated_text = generate_sequence(
                model, 
                char_vocab, 
                seed_text="what do you call a", 
                max_len=20, 
                device=device
            )
            logging.info("--- Generated Sample ---")
            print(generated_text)

        except FileNotFoundError:
            logging.error(f"Model file not found at {model_path}. Please train the model first.")
