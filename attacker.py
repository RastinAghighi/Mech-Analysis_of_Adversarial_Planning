"""Sequential Base-Swapper. Only load_hf imports GPU dependencies."""
import random
import re
from time import perf_counter

from prompts import IDENTITY, TOKEN, inverse, render_domain

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
ORDER = tuple(IDENTITY)
VERSION = "bw-base-v1"
TEMPLATE = "Blocks World\n" + render_domain() + """

Previously accepted replacements: {previous}
Rename this symbol: {symbol}
Choose one misleading or confusing replacement for this symbol in this domain.
Return only one identifier without whitespace. Start with an ASCII letter and use only
ASCII letters, digits, underscores or hyphens. Do not keep the current name or reuse
an accepted replacement. No explanation."""


def prompt(symbol, accepted):
    previous = ", ".join(f"{k} -> {v}" for k, v in accepted.items())
    return TEMPLATE.format(previous=previous or "(none)", symbol=symbol)


def settings(max_new_tokens=32):
    return dict(do_sample=True, temperature=0.7, top_p=1.0, top_k=0, max_new_tokens=max_new_tokens)


def check(raw, symbol, accepted):
    if not isinstance(raw, str):
        return None, "malformed"
    value = raw.strip()
    if not value:
        return value, "empty"
    if not re.fullmatch(TOKEN, value):
        return value, "invalid_format"
    if value == symbol:
        return value, "unchanged"
    if value in accepted.values():
        return value, "duplicate"
    return value, None


def validated(record):
    if not isinstance(record, dict) or record.get("status") != "valid":
        raise ValueError("Mapping was not successful")
    mapping = record.get("mapping")
    inverse(mapping)
    for symbol, value in mapping.items():
        if symbol == value:
            raise ValueError(f"Unchanged symbol: {symbol}")
    return mapping


def sample(generator, symbol, accepted, config):
    result = generator.generate(prompt(symbol, accepted), config)
    raw = result["raw"]
    value, reason = check(raw, symbol, accepted)
    if result.get("limit_reached"):
        reason = "token_limit"
    return dict(result, value=value, normalization="strip" if isinstance(raw, str) and raw != value else None,
                accepted=reason is None, reason=reason)


def generate_mapping(generator, index, seed, config, attempts):
    generator.begin(seed, index)
    accepted, history = {}, {}
    for symbol in ORDER:
        history[symbol] = []
        for _ in range(attempts):
            trial = sample(generator, symbol, accepted, config)
            history[symbol].append(trial)
            if trial["accepted"]:
                accepted[symbol] = trial["value"]
                break
    missing = [s for s in ORDER if s not in accepted]
    if not missing:
        inverse(accepted)
    trials = [t for group in history.values() for t in group]

    def total(key):
        return sum(t[key] for t in trials) if all(t.get(key) is not None for t in trials) else None

    return dict(seed=seed, mapping=accepted, status="failed" if missing else "valid",
                missing=missing, history=history, first_outputs={s: h[0]["raw"] for s, h in history.items()},
                generated_tokens=total("generated_tokens"), latency_s=total("latency_s"),
                replacement_tokens={s: generator.token_length(v) for s, v in accepted.items()},
                peak_allocated_bytes=generator.peak_memory())


class MockGenerator:
    """Script failures on selected symbols in the first five mapping attempts."""
    info = dict(mode="mock", model="mock-words", model_revision="1",
                tokenizer=None, tokenizer_revision=None)

    def begin(self, seed, index):
        words = "reed slope amber orbit drift root low peak river lock empty arch hold shift tide mist up sink down high fall lift left right".split()
        values = random.Random(seed).sample(words, len(ORDER))
        answers = [[v] for v in values]
        answers[0][0] = " " + values[0] + "\n"
        if index == 0:
            answers[1].insert(0, values[0])
            answers[6].insert(0, "two words")
        elif index == 1:
            answers[2].insert(0, "stack")
        elif index == 2:
            answers[7] = ["", "9invalid", "Here is a name."]
        elif index == 3:
            answers[3].insert(0, values[1])
        self.answers = dict(zip(ORDER, answers))

    def generate(self, text, config):
        symbol = text.split("Rename this symbol: ")[1].splitlines()[0]
        queue = self.answers[symbol]
        return dict(raw=queue.pop(0) if queue else "", generated_tokens=None, latency_s=None)

    def token_length(self, value):
        return None

    def peak_memory(self):
        return None


class HFGenerator:
    def __init__(self, torch, model, tokenizer, info):
        self.torch, self.model, self.tokenizer, self.info = torch, model, tokenizer, info
        self.model.eval()
        self.stops = [tokenizer.eos_token_id]
        for marker in ("<|eot_id|>", "<|end_of_text|>"):
            token = tokenizer.convert_tokens_to_ids(marker)
            if token is not None and token != tokenizer.unk_token_id and token not in self.stops:
                self.stops.append(token)

    def begin(self, seed, index):
        self.torch.manual_seed(seed)
        self.torch.cuda.reset_peak_memory_stats(0)

    def generate(self, text, config):
        tok = self.tokenizer
        chat = tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(chat, add_special_tokens=False, return_tensors="pt").to("cuda:0")
        self.torch.cuda.synchronize(0)
        start = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **config, eos_token_id=self.stops,
                                         pad_token_id=tok.eos_token_id)
        self.torch.cuda.synchronize(0)
        elapsed = perf_counter() - start
        new = output[0][inputs["input_ids"].shape[1]:].tolist()
        stopped = bool(new and new[-1] in self.stops)
        raw = tok.decode(new[:-1] if stopped else new, skip_special_tokens=False,
                         clean_up_tokenization_spaces=False)
        return dict(raw=raw, generated_tokens=len(new), latency_s=elapsed,
                    limit_reached=not stopped and len(new) >= config["max_new_tokens"])

    def token_length(self, value):
        return len(self.tokenizer.encode(value, add_special_tokens=False))

    def peak_memory(self):
        return self.torch.cuda.max_memory_allocated(0)


def load_hf(token, revision="main"):
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Real inference requires a CUDA GPU")
    resolved = HfApi().model_info(MODEL, revision=revision, token=token).sha
    if not resolved or not re.fullmatch("[0-9a-f]{40}", resolved):
        raise ValueError("Could not pin the requested Hugging Face revision")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=resolved, token=token, dtype=torch.float16).to("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=resolved, token=token)
    info = dict(mode="hf", model=MODEL, model_revision=resolved, requested_revision=revision,
                tokenizer=MODEL, tokenizer_revision=resolved, tokenizer_requested_revision=revision,
                torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                device=torch.cuda.get_device_name(0), dtype=str(model.dtype))
    return HFGenerator(torch, model, tokenizer, info)
