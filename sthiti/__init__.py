"""Sthiti: a language model keeps learning, one question and answer at a time, written into its own weights.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sthiti

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")

    sthiti.learn(model, tokenizer, {"question": "Where was Lotte Tarraen born?", "answer": "Vienna"})

    model.save_pretrained("qwen-with-facts")      # loads again with AutoModelForCausalLM, facts included
"""

from .core import Learned, facts, forget, learn, learn_batch, load_delta, save_delta, stats, sync_layers
from .eval import evaluate, evaluate_facts, evaluate_mmlu, perplexity

__version__ = "2.1.0"

__all__ = [
    "learn",
    "learn_batch",
    "sync_layers",
    "save_delta",
    "load_delta",
    "facts",
    "forget",
    "stats",
    "Learned",
    "perplexity",
    "evaluate",
    "evaluate_facts",
    "evaluate_mmlu",
    "__version__",
]
