"""
Tier Modification & Management Tool for MyAi Engine
===================================================
Enables you to customize, modify, and re-partition vocabulary tiers:
  1. Move/Promote words into Tier 1-A (Fast DRAM) or Tier 1-B (Novel/Hot Layer).
  2. Demote words into Tier 2 (Warm) or Tier 3 (Cold Disk Vault).
  3. Batch-pin important words via 'data/tiers/pinned_words.txt'.
  4. Rebuild tiers from updated novel & story files in 'data/novels/'.

Usage Examples:
  # Move specific words into Tier 1-A (Anchor Core DRAM):
  python modify_tiers.py --move "quicksort,binary,recursion" --to 1a

  # Move words into Tier 1-B (Novel/Working Layer):
  python modify_tiers.py --move "dragon,spaceship,wizard" --to 1b

  # Demote unwanted/rare words to Tier 3 (Cold Disk Vault):
  python modify_tiers.py --move "word1,word2" --to 3

  # Apply all words listed in 'data/tiers/pinned_words.txt':
  python modify_tiers.py --apply-pinned

  # Re-scan 'data/novels/' and rebuild tiers with custom anchor size:
  python modify_tiers.py --rebuild --anchor-size 25000
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Set, Optional

TIERS_DIR = os.path.join(os.path.dirname(__file__), "data", "tiers")
NOVELS_DIR = os.path.join(os.path.dirname(__file__), "data", "novels")
PINNED_FILE = os.path.join(TIERS_DIR, "pinned_words.txt")

T1_ANCHOR_FILE = os.path.join(TIERS_DIR, "tier1_anchor.json")
T1_HOT_FILE = os.path.join(TIERS_DIR, "tier1_hot.json")
T1_DYN_POOL_FILE = os.path.join(TIERS_DIR, "tier1_dynamic_pool.bin")
T1_DYN_INDEX_FILE = os.path.join(TIERS_DIR, "tier1_dynamic_index.json")

T2_WARM_FILE = os.path.join(TIERS_DIR, "tier2_warm.json")
T3_INDEX_FILE = os.path.join(TIERS_DIR, "tier3_index.json")
T3_VAULT_FILE = os.path.join(TIERS_DIR, "tier3_cold_vault.bin")
META_FILE = os.path.join(TIERS_DIR, "model_info.json")


def clean_token(token_str: str) -> str:
    """Replaces BPE byte markers with clean readable spaces and symbols."""
    return token_str.replace("Ġ", " ").replace("Ċ", "\\n").replace("ĉ", "\\t")


def load_all_tiers_in_memory() -> Tuple[Dict[int, str], Dict[int, str], Dict[int, str], Dict[int, str], str]:
    """
    Loads all tiers into memory:
    Returns (tier1_anchor, tier1_dynamic, tier2_warm, tier3_cold, model_name)
    """
    if not os.path.isdir(TIERS_DIR):
        raise FileNotFoundError(f"Tiers directory not found at: {TIERS_DIR}")

    # Load 1-A
    with open(T1_ANCHOR_FILE, "r", encoding="utf-8") as f:
        t1_anchor = {int(k): v for k, v in json.load(f).items()}

    # Load 1-B
    t1_dyn = {}
    if os.path.isfile(T1_DYN_INDEX_FILE) and os.path.isfile(T1_DYN_POOL_FILE):
        with open(T1_DYN_INDEX_FILE, "r", encoding="utf-8") as f:
            d_idx = json.load(f)
        with open(T1_DYN_POOL_FILE, "rb") as f:
            d_vault = f.read()
        for tid_str, (off, length) in d_idx.items():
            t1_dyn[int(tid_str)] = d_vault[off:off + length].decode("utf-8", errors="ignore")
    else:
        with open(T1_HOT_FILE, "r", encoding="utf-8") as f:
            hot = json.load(f)
        for k, v in hot.items():
            tid = int(k)
            if tid not in t1_anchor:
                t1_dyn[tid] = v

    # Load 2
    with open(T2_WARM_FILE, "r", encoding="utf-8") as f:
        t2_warm = {int(k): v for k, v in json.load(f).items()}

    # Load 3
    t3_cold = {}
    with open(T3_INDEX_FILE, "r", encoding="utf-8") as f:
        c_idx = json.load(f)
    with open(T3_VAULT_FILE, "rb") as f:
        c_vault = f.read()
    for tid_str, (off, length) in c_idx.items():
        t3_cold[int(tid_str)] = c_vault[off:off + length].decode("utf-8", errors="ignore")

    model_name = "model_vocabulary.json"
    if os.path.isfile(META_FILE):
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
            model_name = meta.get("model_name", model_name)

    return t1_anchor, t1_dyn, t2_warm, t3_cold, model_name


def save_all_tiers(t1_anchor: Dict[int, str], t1_dyn: Dict[int, str], t2_warm: Dict[int, str], t3_cold: Dict[int, str], model_name: str):
    """Saves and synchronizes all tier files to disk (JSONs + zero-copy binary vaults)."""
    os.makedirs(TIERS_DIR, exist_ok=True)

    # 1. Tier 1-A (Anchor Core)
    with open(T1_ANCHOR_FILE, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in t1_anchor.items()}, f, ensure_ascii=False)

    # 2. Tier 1-B (Dynamic Pool Binary)
    dyn_index = {}
    with open(T1_DYN_POOL_FILE, "wb") as f_bin:
        offset = 0
        for tid, text in t1_dyn.items():
            b = text.encode("utf-8")
            f_bin.write(b)
            dyn_index[str(tid)] = [offset, len(b)]
            offset += len(b)
    with open(T1_DYN_INDEX_FILE, "w", encoding="utf-8") as f_idx:
        json.dump(dyn_index, f_idx)

    # 3. Tier 1 Full (Hot)
    t1_hot = {}
    t1_hot.update({str(k): v for k, v in t1_anchor.items()})
    t1_hot.update({str(k): v for k, v in t1_dyn.items()})
    with open(T1_HOT_FILE, "w", encoding="utf-8") as f:
        json.dump(t1_hot, f, ensure_ascii=False)

    # 4. Tier 2 (Warm)
    with open(T2_WARM_FILE, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in t2_warm.items()}, f, ensure_ascii=False)

    # 5. Tier 3 (Cold Vault Binary)
    cold_index = {}
    with open(T3_VAULT_FILE, "wb") as f_bin:
        offset = 0
        for tid, text in t3_cold.items():
            b = text.encode("utf-8")
            f_bin.write(b)
            cold_index[str(tid)] = [offset, len(b)]
            offset += len(b)
    with open(T3_INDEX_FILE, "w", encoding="utf-8") as f_idx:
        json.dump(cold_index, f_idx)

    # 6. Metadata
    total_tokens = len(t1_anchor) + len(t1_dyn) + len(t2_warm) + len(t3_cold)
    with open(META_FILE, "w", encoding="utf-8") as f_meta:
        json.dump({
            "model_name": model_name,
            "total_tokens": total_tokens,
            "tier1_anchor_count": len(t1_anchor),
            "tier1_dynamic_count": len(t1_dyn),
            "tier2_count": len(t2_warm),
            "tier3_count": len(t3_cold)
        }, f_meta, indent=2)


def find_matching_token_ids(words: List[str], all_maps: List[Tuple[str, Dict[int, str]]]) -> List[Tuple[int, str, str]]:
    """Finds token IDs across all tiers matching input words."""
    matches = []
    for term in words:
        term_clean = term.strip().lower()
        if not term_clean:
            continue
        found = False
        for tier_name, tier_map in all_maps:
            for tid, raw_w in tier_map.items():
                w_str = clean_token(raw_w).strip().lower()
                if w_str == term_clean or raw_w.strip().lower() == term_clean:
                    matches.append((tid, raw_w, tier_name))
                    found = True
        if not found:
            # Partial match fallback
            for tier_name, tier_map in all_maps:
                for tid, raw_w in tier_map.items():
                    w_str = clean_token(raw_w).strip().lower()
                    if term_clean in w_str:
                        matches.append((tid, raw_w, tier_name))
                        found = True
                        break
    # Deduplicate by tid
    seen = set()
    dedup = []
    for m in matches:
        if m[0] not in seen:
            seen.add(m[0])
            dedup.append(m)
    return dedup


def move_words_to_tier(words_list: List[str], target_tier: str):
    """Moves given words from their current tier into target_tier."""
    target_tier = target_tier.strip().lower()
    if target_tier not in ("1a", "1b", "2", "3"):
        raise ValueError("Target tier must be one of: 1a, 1b, 2, 3")

    t1_anchor, t1_dyn, t2_warm, t3_cold, model_name = load_all_tiers_in_memory()
    tier_maps = [
        ("Tier 1-A", t1_anchor),
        ("Tier 1-B", t1_dyn),
        ("Tier 2", t2_warm),
        ("Tier 3", t3_cold)
    ]

    matching = find_matching_token_ids(words_list, tier_maps)
    if not matching:
        print(f"[!] No matching tokens found for: {words_list}")
        return

    print("=" * 76)
    print(f"      MOVING {len(matching)} TOKEN(S) TO TIER {target_tier.upper()}")
    print("=" * 76)

    target_map = {
        "1a": t1_anchor,
        "1b": t1_dyn,
        "2": t2_warm,
        "3": t3_cold
    }[target_tier]

    target_label = {
        "1a": "Tier 1-A (Anchor Core DRAM)",
        "1b": "Tier 1-B (Novel Working Layer)",
        "2": "Tier 2 (Warm Buffer)",
        "3": "Tier 3 (Cold Disk Vault)"
    }[target_tier]

    moved_count = 0
    for tid, raw_w, from_tier in matching:
        # Remove from other tiers
        t1_anchor.pop(tid, None)
        t1_dyn.pop(tid, None)
        t2_warm.pop(tid, None)
        t3_cold.pop(tid, None)

        # Insert into target tier
        target_map[tid] = raw_w
        moved_count += 1
        print(f"  ✓ Moved token {tid:>6} ({repr(clean_token(raw_w)):<18}): {from_tier} -> {target_label}")

    save_all_tiers(t1_anchor, t1_dyn, t2_warm, t3_cold, model_name)
    print("-" * 76)
    print(f"[SUCCESS] Updated and synchronized all tier files to disk!")
    print(f"• Tier 1-A: {len(t1_anchor):,} tokens")
    print(f"• Tier 1-B: {len(t1_dyn):,} tokens")
    print(f"• Tier 2:   {len(t2_warm):,} tokens")
    print(f"• Tier 3:   {len(t3_cold):,} tokens")
    print("=" * 76)


def apply_pinned_file():
    """Reads 'data/tiers/pinned_words.txt' and moves all listed words into Tier 1-A."""
    if not os.path.isfile(PINNED_FILE):
        print(f"Creating sample pinned file at: {PINNED_FILE}")
        with open(PINNED_FILE, "w", encoding="utf-8") as f:
            f.write("# Add custom words to always keep pinned in Tier 1-A (one per line)\n")
            f.write("python\n")
            f.write("quicksort\n")
            f.write("algorithm\n")

    with open(PINNED_FILE, "r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    if not words:
        print(f"[!] No words found in: {PINNED_FILE}")
        return

    print(f"[*] Applying {len(words)} pinned words from: {PINNED_FILE}")
    move_words_to_tier(words, target_tier="1a")


def rebuild_tiers_from_novels(anchor_size: int = 25000):
    """Rebuilds the entire 3-tier hierarchy using the latest files in data/novels/."""
    from tier_architecture import ThreeTierEngine, export_permanent_tiers, resolve_model_vocabulary
    print("=" * 76)
    print(f"    REBUILDING TIERS FROM NOVELS (Anchor Size: {anchor_size:,} tokens)")
    print("=" * 76)
    export_permanent_tiers(corpus_dir=NOVELS_DIR)
    print("\n[✓] Successfully rebuilt all tiers from novel corpus!")


def main():
    parser = argparse.ArgumentParser(description="Modify and customize MyAi Engine tiers.")
    parser.add_argument("--move", type=str, help="Comma-separated words to move (e.g. 'quicksort,binary')")
    parser.add_argument("--to", type=str, choices=["1a", "1b", "2", "3"], default="1a",
                        help="Target tier to move words into (1a, 1b, 2, 3)")
    parser.add_argument("--apply-pinned", action="store_true",
                        help="Apply all words listed in 'data/tiers/pinned_words.txt' into Tier 1-A")
    parser.add_argument("--rebuild", action="store_true",
                        help="Re-profile all novels in 'data/novels/' and rebuild tiers")
    parser.add_argument("--anchor-size", type=int, default=25000,
                        help="Target size for Tier 1-A when rebuilding (default: 25000)")
    args = parser.parse_args()

    if args.rebuild:
        rebuild_tiers_from_novels(args.anchor_size)
    elif args.apply_pinned:
        apply_pinned_file()
    elif args.move:
        words = [w.strip() for w in args.move.split(",") if w.strip()]
        move_words_to_tier(words, target_tier=args.to)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
