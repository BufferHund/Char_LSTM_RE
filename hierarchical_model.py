import torch
import torch.nn as nn
import collections
import torch.nn.functional as F

class CharLSTM(nn.Module):
    """A character-level LSTM module used for both encoding and decoding words."""
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers):
        super(CharLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)

    def forward(self, x, hidden):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        return output, hidden

    def init_hidden(self, batch_size, device):
        weight = next(self.parameters()).data
        hidden = (weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device),
                  weight.new(self.num_layers, batch_size, self.hidden_size).zero_().to(device))
        return hidden

class HCLM_Cache(nn.Module):
    """
    The Hierarchical Character Language Model with Cache, as described in the paper.
    This version is truly open-vocabulary, using a character encoder for inputs.
    """
    def __init__(self, char_vocab_size, char_embedding_dim, word_hidden_size, 
                 char_hidden_size, word_num_layers, char_num_layers, cache_size=1000):
        super(HCLM_Cache, self).__init__()
        
        self.char_vocab_size = char_vocab_size
        self.char_embedding_dim = char_embedding_dim
        self.word_hidden_size = word_hidden_size
        self.char_hidden_size = char_hidden_size
        self.word_num_layers = word_num_layers
        self.char_num_layers = char_num_layers

        # --- Character-level Encoder (LSTM_enc) ---
        self.char_encoder = CharLSTM(char_vocab_size, char_embedding_dim, char_hidden_size, char_num_layers)

        # --- Word-level Context (LSTM_ctx) ---
        self.word_lstm = nn.LSTM(char_hidden_size, word_hidden_size, word_num_layers, batch_first=True)

        # --- Character-level Decoder (LSTM_dec) ---
        self.char_decoder = CharLSTM(char_vocab_size, char_embedding_dim, char_hidden_size, char_num_layers)
        self.char_fc = nn.Linear(char_hidden_size, char_vocab_size)
        
        # --- Connecting Layer (from context to decoder) ---
        self.word_to_char_hidden = nn.Linear(word_hidden_size, char_hidden_size * char_num_layers)
        self.word_to_char_cell = nn.Linear(word_hidden_size, char_hidden_size * char_num_layers)

        # --- Cache Components ---
        self.cache_size = cache_size
        self.cache_values = collections.deque(maxlen=cache_size) # Stores unpadded character tensors
        self.cache_keys = collections.deque(maxlen=cache_size)   # Stores context vectors

        # Gating MLP for λ_t (lambda)
        self.gate_mlp = nn.Sequential(
            nn.Linear(word_hidden_size, word_hidden_size // 2),
            nn.Tanh(),
            nn.Linear(word_hidden_size // 2, 1),
            nn.Sigmoid()
        )

        # Attention mechanism for pointer probability
        self.attention_w = nn.Linear(word_hidden_size, word_hidden_size, bias=False)
        self.attention_v = nn.Parameter(torch.randn(word_hidden_size))

    def init_hidden(self, batch_size, device):
        # This is primarily for the word-level LSTM
        weight = next(self.parameters()).data
        hidden = (weight.new(self.word_num_layers, batch_size, self.word_hidden_size).zero_().to(device),
                  weight.new(self.word_num_layers, batch_size, self.word_hidden_size).zero_().to(device))
        return hidden

    def forward(self, context_words_padded, target_chars_padded, unpadded_targets, pad_idx):
        batch_size = context_words_padded.size(0)
        seq_len = context_words_padded.size(1)
        device = context_words_padded.device

        # 1. Encode Context Words (LSTM_enc)
        word_vectors = []
        for i in range(seq_len):
            # Initialize hidden state for each word in the context sequence
            char_encoder_hidden = self.char_encoder.init_hidden(batch_size, device)
            words_at_t = context_words_padded[:, i, :]
            _, (char_encoder_hidden, _) = self.char_encoder(words_at_t, char_encoder_hidden)
            word_vec = char_encoder_hidden[-1]
            word_vectors.append(word_vec)
        
        word_vectors_tensor = torch.stack(word_vectors, dim=1)

        # 2. Get Word-level Context Vector (LSTM_ctx)
        _, (word_hidden, _) = self.word_lstm(word_vectors_tensor)
        word_context_vector = word_hidden[-1]

        # 3. Calculate P_gen (Generation Probability from Character Decoder)
        char_decoder_hidden_init = self.word_to_char_hidden(word_context_vector).view(
            self.char_num_layers, batch_size, self.char_hidden_size
        )
        char_decoder_cell_init = self.word_to_char_cell(word_context_vector).view(
            self.char_num_layers, batch_size, self.char_hidden_size
        )
        char_decoder_state = (char_decoder_hidden_init, char_decoder_cell_init)
        
        decoder_input = target_chars_padded[:, :-1]
        decoder_target = target_chars_padded[:, 1:]

        char_decoder_output, _ = self.char_decoder(decoder_input, char_decoder_state)
        char_predictions = self.char_fc(char_decoder_output)
        
        gen_loss = F.cross_entropy(char_predictions.transpose(1, 2), decoder_target, reduction='none')
        
        # --- Masking padded positions --- #
        mask = (decoder_target != pad_idx).float()
        gen_loss = gen_loss * mask
        log_p_gen = -torch.sum(gen_loss, dim=1)

        # 4. Calculate P_copy (Copy Probability from Cache)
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

        # 5. Calculate λ (lambda gate)
        lambda_gate = self.gate_mlp(word_context_vector).squeeze(-1)

        # 6. Combine probabilities for the final loss using log-add-exp
        log_1_minus_lambda = torch.log(1 - lambda_gate + 1e-9)
        log_lambda = torch.log(lambda_gate + 1e-9)

        log_p_gen_contrib = log_lambda + log_p_gen
        log_p_copy_contrib = log_1_minus_lambda + log_p_copy

        max_val = torch.max(log_p_gen_contrib, log_p_copy_contrib)
        final_log_prob = max_val + torch.log(torch.exp(log_p_gen_contrib - max_val) + torch.exp(log_p_copy_contrib - max_val))

        return final_log_prob, word_context_vector

    def update_cache(self, word_tensors, context_vectors):
        """Update the cache with a batch of new words and their context keys."""
        for word_tensor, context_vec in zip(word_tensors, context_vectors):
            self.cache_values.append(word_tensor.detach().cpu())
            self.cache_keys.append(context_vec.detach().cpu())