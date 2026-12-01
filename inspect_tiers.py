"""
Universal Multi-Tier Vocabulary Inspector for MyAi Engine
=========================================================
Allows you to inspect, read, browse, search, and dump words from ANY tier:
  • Tier 1    (All Hot Layers • 94,782 tokens)
  • Tier 1-A  (Anchor Core Hot Layer • 25,000 tokens in Fast Physical DRAM)
  • Tier 1-B  (Dynamic Working Layer • 69,782 novel & story tokens via zero-copy mmap)
  • Tier 2    (Warm Buffer • 6,353 rare / extended Latin tokens)
  • Tier 3    (Cold Vault • 50,801 Chinese Hanzi & non-Latin tokens offloaded to disk)

Usage Examples:
  # 1. Interactive selection menu:
  python inspect_tiers.py

  # 2. Select specific tier directly:
  python inspect_tiers.py --tier 1
  python inspect_tiers.py --tier 1a
  python inspect_tiers.py --tier 1b
  python inspect_tiers.py --tier 2
  python inspect_tiers.py --tier 3

  # 3. Search across a specific tier:
  python inspect_tiers.py --tier 1 --search "walk,friend,city"
  python inspect_tiers.py --tier 2 --search "â,é,ã"
  python inspect_tiers.py --tier 3 --search "的,你好,一"
  python inspect_tiers.py --tier all --search "python,walk,你好"

  # 4. Dump any tier to a readable text file:
  python inspect_tiers.py --tier 1a --dump tier1a_words.txt
  python inspect_tiers.py --tier 2 --dump tier2_words.txt
  python inspect_tiers.py --tier 3 --dump tier3_words.txt
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Set, Optional

TIERS_DIR = os.path.join(os.path.dirname(__file__), "data", "tiers")
T1_ANCHOR_FILE = os.path.join(TIERS_DIR, "tier1_anchor.json")
T1_HOT_FILE = os.path.join(TIERS_DIR, "tier1_hot.json")
T2_WARM_FILE = os.path.join(TIERS_DIR, "tier2_warm.json")
T3_INDEX_FILE = os.path.join(TIERS_DIR, "tier3_index.json")
T3_VAULT_FILE = os.path.join(TIERS_DIR, "tier3_cold_vault.bin")


def clean_token(token_str: str) -> str:
    """Replaces BPE byte markers with clean readable spaces and symbols."""
    return token_str.replace("Ġ", " ").replace("Ċ", "\\n").replace("ĉ", "\\t")


def load_tier_vocab(tier_choice: str) -> Tuple[Dict[str, str], str, str]:
    """
    Loads tokens for the requested tier.
    Returns: (dict of {token_id_str: token_str}, tier_label, tier_description)
    """
    tier_choice = tier_choice.strip().lower()

    if tier_choice in ("1a", "tier1a", "anchor"):
        if not os.path.isfile(T1_ANCHOR_FILE):
            raise FileNotFoundError(f"Missing {T1_ANCHOR_FILE}")
        with open(T1_ANCHOR_FILE, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return vocab, "Tier 1-A (Anchor Core)", "25,000 Pinned DRAM Tokens (Code syntax & common English)"

    elif tier_choice in ("1b", "tier1b", "novel", "dynamic"):
        if not os.path.isfile(T1_HOT_FILE) or not os.path.isfile(T1_ANCHOR_FILE):
            raise FileNotFoundError("Missing Tier 1 files.")
        with open(T1_HOT_FILE, "r", encoding="utf-8") as f:
            hot = json.load(f)
        with open(T1_ANCHOR_FILE, "r", encoding="utf-8") as f:
            anchor = json.load(f)
        anchor_set = set(anchor.keys())
        vocab = {k: v for k, v in hot.items() if k not in anchor_set}
        return vocab, "Tier 1-B (Novel / Story Layer)", f"{len(vocab):,} Working Tokens (Trained from novel & story corpus)"

    elif tier_choice in ("1", "tier1", "hot"):
        if not os.path.isfile(T1_HOT_FILE):
            raise FileNotFoundError(f"Missing {T1_HOT_FILE}")
        with open(T1_HOT_FILE, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return vocab, "Tier 1 (All Hot Layers • 1-A + 1-B)", f"{len(vocab):,} Tokens (Full Active English & Story Vocabulary)"

    elif tier_choice in ("2", "tier2", "warm"):
        if not os.path.isfile(T2_WARM_FILE):
            raise FileNotFoundError(f"Missing {T2_WARM_FILE}")
        with open(T2_WARM_FILE, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return vocab, "Tier 2 (Warm Buffer)", f"{len(vocab):,} Tokens (Rare / Extended Latin & compressed symbols)"

    elif tier_choice in ("3", "tier3", "cold"):
        if not os.path.isfile(T3_INDEX_FILE) or not os.path.isfile(T3_VAULT_FILE):
            raise FileNotFoundError("Missing Tier 3 files.")
        with open(T3_INDEX_FILE, "r", encoding="utf-8") as f:
            index = json.load(f)
        with open(T3_VAULT_FILE, "rb") as f:
            vault = f.read()

        vocab = {}
        for tid, (off, length) in index.items():
            token_str = vault[off:off + length].decode("utf-8", errors="ignore")
            vocab[tid] = token_str
        return vocab, "Tier 3 (Cold Disk Vault)", f"{len(vocab):,} Tokens (Chinese Hanzi & Non-Latin foreign tokens offloaded to disk)"

    elif tier_choice in ("all", "all_tiers"):
        # Load all tiers and combine with tags
        combined = {}
        # 1-A
        with open(T1_ANCHOR_FILE, "r", encoding="utf-8") as f:
            for k, v in json.load(f).items():
                combined[k] = (v, "Tier 1-A (Anchor)")
        # 1-B
        with open(T1_HOT_FILE, "r", encoding="utf-8") as f:
            for k, v in json.load(f).items():
                if k not in combined:
                    combined[k] = (v, "Tier 1-B (Novel/Hot)")
        # 2
        with open(T2_WARM_FILE, "r", encoding="utf-8") as f:
            for k, v in json.load(f).items():
                combined[k] = (v, "Tier 2 (Warm)")
        # 3
        with open(T3_INDEX_FILE, "r", encoding="utf-8") as f:
            index = json.load(f)
        with open(T3_VAULT_FILE, "rb") as f:
            vault = f.read()
        for tid, (off, length) in index.items():
            token_str = vault[off:off + length].decode("utf-8", errors="ignore")
            combined[tid] = (token_str, "Tier 3 (Cold)")

        return combined, "All Tiers (Master Catalog)", f"{len(combined):,} Tokens Across All 3 Tiers"

    else:
        raise ValueError(f"Unknown tier: {tier_choice}. Choose from: 1, 1a, 1b, 2, 3, all")


def prompt_tier_selection() -> str:
    """Prompts the user interactively to select which tier to read."""
    print("=" * 76)
    print("              MYAI ENGINE: SELECT TIER TO READ & INSPECT")
    print("=" * 76)
    print("  [1] Tier 1-A (Anchor Core)       : 25,000 tokens (Fast DRAM Resident syntax & keywords)")
    print("  [2] Tier 1-B (Novel / Story)     : 69,782 tokens (MMap working layer from story corpus)")
    print("  [3] Tier 1   (Full Hot Layer)    : 94,782 tokens (Complete Tier 1-A + Tier 1-B)")
    print("  [4] Tier 2   (Warm Buffer)       :  6,353 tokens (Rare / extended Latin & special chars)")
    print("  [5] Tier 3   (Cold Disk Vault)   : 50,801 tokens (Chinese Hanzi & non-Latin on disk)")
    print("  [6] All Tiers (Master Overview)  : 151,936 tokens total")
    print("=" * 76)

    choice = input("Enter choice [1-6] (Default: 3 for Tier 1): ").strip()
    mapping = {
        "1": "1a",
        "2": "1b",
        "3": "1",
        "4": "2",
        "5": "3",
        "6": "all",
        "": "1"
    }
    return mapping.get(choice, "1")


def main():
    parser = argparse.ArgumentParser(description="Multi-Tier Vocabulary Inspector.")
    parser.add_argument("--tier", type=str, default=None,
                        help="Choose tier: 1, 1a, 1b, 2, 3, or all")
    parser.add_argument("--search", type=str, default=None,
                        help="Comma-separated search terms (e.g. 'walk,city,python,hello')")
    parser.add_argument("--limit", type=int, default=50,
                        help="Max number of sample words to display (default: 50)")
    parser.add_argument("--dump", type=str, default=None,
                        help="File path to dump words to (e.g. tier1_words.txt)")
    args = parser.parse_args()

    tier_choice = args.tier
    if not tier_choice:
        tier_choice = prompt_tier_selection()

    try:
        vocab, label, description = load_tier_vocab(tier_choice)
    except Exception as e:
        print(f"\n[!] Error loading tier '{tier_choice}': {e}")
        return 1

    is_all_catalog = (tier_choice.strip().lower() == "all")

    print("\n" + "=" * 80)
    print(f"         MYAI ENGINE: {label.upper()}")
    print("=" * 80)
    print(f"• Tier:        {label}")
    print(f"• Summary:     {description}")
    print(f"• Total Words: {len(vocab):,} tokens")
    print("-" * 80)

    # 1. Search Mode
    if args.search:
        print(f"\n[Search Results in {label}]:")
        terms = [t.strip().lower() for t in args.search.split(",") if t.strip()]
        for term in terms:
            matches = []
            for tid, val in vocab.items():
                if is_all_catalog:
                    raw_w, tier_tag = val
                else:
                    raw_w, tier_tag = val, label

                cleaned = clean_token(raw_w).strip().lower()
                if cleaned == term or term in cleaned:
                    matches.append((tid, clean_token(raw_w), tier_tag))
                    if len(matches) >= 5:
                        break

            if matches:
                print(f"  ✓ '{term}': Found {len(matches)} match(es):")
                for tid, w, tag in matches:
                    print(f"      • ID {tid:>6}: {repr(w):<24} [{tag}]")
            else:
                print(f"  ✗ '{term}': Not found in {label}")
        print()

    # 2. Dump Mode
    if args.dump:
        out_path = os.path.abspath(args.dump)
        with open(out_path, "w", encoding="utf-8") as f:
            for tid, val in vocab.items():
                if is_all_catalog:
                    raw_w, tag = val
                else:
                    raw_w, tag = val, label
                f.write(f"{tid}\t[{tag}]\t{clean_token(raw_w)}\n")
        print(f"\n[✓] Successfully dumped {len(vocab):,} words from {label} to: {out_path}\n")
        return 0

    # 3. Sample Mode
    if not args.search:
        print(f"\n[Displaying first {args.limit} words in {label}]:\n")
        samples = []
        count = 0
        for tid, val in vocab.items():
            raw_w = val[0] if is_all_catalog else val
            cleaned = clean_token(raw_w)
            samples.append(cleaned)
            count += 1
            if count >= args.limit:
                break

        formatted = []
        for s in samples:
            formatted.append(repr(s))
            if len(formatted) % 5 == 0:
                print("  " + ", ".join(formatted))
                formatted = []
        if formatted:
            print("  " + ", ".join(formatted))

        print(f"\n(Tip: Run 'python inspect_tiers.py --tier {tier_choice} --search \"word\"' to search)")
        print(f"(Tip: Run 'python inspect_tiers.py --tier {tier_choice} --dump filename.txt' to export)")
        print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
