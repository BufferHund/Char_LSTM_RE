# --- Centralized Configuration File ---

# Data
DATA_FILE = "shortjokes.csv"
NUM_ROWS_TO_LOAD = 2000  # Reduced for faster iteration
WORD_SEQ_LENGTH = 10
MIN_WORD_FREQ = 2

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
EPOCHS = 10 # Default to 1 for quick tests
MODEL_SAVE_PATH = "hierarchical_model.pth"
