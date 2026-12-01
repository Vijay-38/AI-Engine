import glob
import os
import sys
import json
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.tokenizer import get_tokenizer
from tier_architecture import gpt2_bytes_to_unicode

corpus_dir = r"C:\Users\viraj\Desktop\MyAi engine\data\novels"
files = glob.glob(os.path.join(corpus_dir, "*.txt")) + glob.glob(os.path.join(corpus_dir, "*.md"))

tok = get_tokenizer()
counts = Counter()
total_tokens = 0
for f in files:
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        tokens = tok.encode(fp.read())
        total_tokens += len(tokens)
        counts.update(tokens)

with open("model_vocabulary.json", "r", encoding="utf-8") as f:
    raw_vocab = json.load(f)

u2b = gpt2_bytes_to_unicode()
b2u = {v: k for k, v in u2b.items()}

def decode_token(raw_str):
    raw_bytes = bytes([b2u.get(c, ord(c) & 0xFF) for c in raw_str])
    try:
        return raw_bytes.decode("utf-8")
    except Exception:
        return raw_str

t1_core = []        # freq >= 100 in novels + essential syntax (highest usage)
t2_narrative = []   # 10 <= freq < 100 (story & dialogue)
t3_descriptive = [] # 1 <= freq < 10 (nuanced story descriptors)
t4_rare = []        # freq == 0, but valid English / Code / Latin
t5_cold = []        # CJK Hanzi & Non-Latin foreign scripts

for tid_str, raw_str in raw_vocab.items():
    tid = int(tid_str)
    freq = counts.get(tid, 0)
    decoded = decode_token(raw_str)

    has_cjk = any('\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf' for ch in decoded)
    has_foreign_non_latin = any(ord(ch) > 0x0400 for ch in decoded)
    is_pure_ascii = all(ord(ch) < 128 for ch in decoded)

    if has_cjk or (has_foreign_non_latin and not is_pure_ascii):
        t5_cold.append((tid, decoded, freq))
    elif freq >= 100 or (tid < 256 and is_pure_ascii) or (decoded.startswith("<|") and decoded.endswith("|>")):
        t1_core.append((tid, decoded, freq))
    elif freq >= 10:
        t2_narrative.append((tid, decoded, freq))
    elif freq >= 1:
        t3_descriptive.append((tid, decoded, freq))
    else:
        t4_rare.append((tid, decoded, freq))

total_vocab = len(raw_vocab)
print(f"Total Vocabulary: {total_vocab:,} tokens\n")
tiers = [
    ("Tier 1: Core Grammatical & Structural Essentials", t1_core, "Everyday sentence connectors, pronouns, core verbs, articles, syntax (Permanent Fast DRAM)"),
    ("Tier 2: Primary Conversational & Narrative Lexicon", t2_narrative, "High-frequency story words, dialogue, emotions, human actions, everyday answers"),
    ("Tier 3: Nuanced Descriptive & Situational Words", t3_descriptive, "Specific adjectives, scene descriptions, situational nouns from stories"),
    ("Tier 4: Technical, Code & Extended Latin Lexicon", t4_rare, "Programming keywords, mathematical syntax, rare Latin loanwords, formal terms"),
    ("Tier 5: Deep Cold Disk Vault", t5_cold, "Chinese Hanzi, CJK ideographs, Cyrillic, non-Latin foreign scripts (Offloaded to Disk)")
]

for name, items, desc in tiers:
    tokens_covered = sum(f for _, _, f in items)
    pct_text = (tokens_covered / total_tokens) * 100 if total_tokens else 0
    pct_vocab = (len(items) / total_vocab) * 100
    print("=" * 78)
    print(name.upper())
    print(f"• Role / Use:         {desc}")
    print(f"• Token Count:        {len(items):,} tokens ({pct_vocab:.1f}% of entire model)")
    print(f"• Real Corpus Usage:  {tokens_covered:,} occurrences ({pct_text:.2f}% of all words in novels!)")
    samples = []
    sorted_items = sorted(items, key=lambda x: x[2], reverse=True)
    seen_words = set()
    for _, w, f in sorted_items:
        clean = w.strip()
        if clean and len(clean) > 1 and clean not in seen_words and clean.isalnum():
            seen_words.add(clean)
            samples.append(f"{repr(clean)} ({f:,}x)")
            if len(samples) >= 6:
                break
    sample_str = ", ".join(samples)
    print(f"• Sample Words:       {sample_str}")
