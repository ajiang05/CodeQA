"""CodeQA: hybrid retrieval and cited answers for local repositories."""

import os

# Bound CPU parallelism before importing FAISS/PyTorch. Changing Torch's OpenMP
# thread count after FAISS loads can crash with mixed OpenMP runtimes on macOS.
# Users can override these environment variables before starting the process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
