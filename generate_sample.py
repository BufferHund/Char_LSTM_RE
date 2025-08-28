import torch
import logging
import torch.nn.functional as F

from hierarchical_data import load_and_process_data
from hierarchical_model import HCLM_Cache
import config

# --- 1. Logging and Device Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# --- 2. Generation Function (using greedy decoding for speed) ---
def generate_sequence(model, char_vocab, seed_text, max_len, device):
    """Generates a sequence of words using the trained HCLM_Cache model."""
    model.eval()
    model.to(device)
    logging.info(f"--- Generating Text (Seed: '{seed_text}') ---")

    model.cache_keys.clear()
    model.cache_values.clear()

    seed_words = [word for word in seed_text.lower().split(' ') if word]
    generated_words = list(seed_words)
    
    with torch.no_grad():
        # --- Prime the model with the seed text ---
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

        # --- Generation Loop ---
        for _ in range(max_len):
            lambda_gate = model.gate_mlp(word_context_vector).squeeze()
            use_copy = (1 - lambda_gate).item() > 0.5 and len(model.cache_keys) > 0

            new_word_str = ""
            new_word_tensor = None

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
                    if next_char_idx == char_vocab.stoi['</s>']:
                        break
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

# --- 3. Main Execution Block ---
if __name__ == "__main__":
    model_path = config.MODEL_SAVE_PATH
    logging.info("--- Loading vocabulary for generation ---")
    
    # We need to build the vocab from the same data the model was trained on.
    _, _, char_vocab = load_and_process_data(config.DATA_FILE, config.NUM_ROWS_TO_LOAD)
    
    if not char_vocab:
        logging.error("Failed to load vocabulary. Exiting.")
    else:
        logging.info(f"--- Loading Model from {model_path} ---")
        model = HCLM_Cache(
            char_vocab_size=len(char_vocab),
            char_embedding_dim=config.CHAR_EMBEDDING_DIM,
            word_hidden_size=config.WORD_HIDDEN_SIZE,
            char_hidden_size=config.CHAR_HIDDEN_SIZE,
            word_num_layers=config.WORD_NUM_LAYERS,
            char_num_layers=config.CHAR_NUM_LAYERS,
            cache_size=config.CACHE_SIZE
        )
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            logging.info("Model loaded successfully.")

            generated_text = generate_sequence(
                model, 
                char_vocab, 
                seed_text="what is the difference between", 
                max_len=25, 
                device=device
            )
            logging.info("--- Generated Sample ---")
            print(generated_text)

        except FileNotFoundError:
            logging.error(f"Model file not found at {model_path}. Please train the model first.")
        except Exception as e:
            logging.error(f"An error occurred: {e}")
