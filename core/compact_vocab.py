"""
Compact Vocabulary Architecture for MyAi Engine (Method A + Method C Hybrid).

Combines:
  - Method A: Flat uint8 continuous character ribbon with contiguous offset indexing.
  - Method C: uint24 (3-byte) packing for both vocabulary offsets and context token sequences.

Benefits:
  - Slashing vocabulary heap memory from ~15 MB (152,064 individual Python string/dict objects)
    down to ~1.65 MB flat binary buffer (100% fitting in CPU L2/L3 cache).
  - Slashing context history / prompt token sequence RAM by 62.5% (3 bytes per token vs 8 bytes int64).
  - Exact lossless roundtrip reconstruction: zero words, subwords, or characters removed.
"""

import os
import struct
import json
from typing import List, Dict, Sequence, Optional, Union, Any


# Binary File Format Constants
MAGIC_HEADER = b"MCV1"  # MyAi Compact Vocabulary v1
HEADER_STRUCT = struct.Struct("<4sII")  # magic (4B), vocab_size (4B), ribbon_bytes (4B)
HEADER_SIZE = HEADER_STRUCT.size


def pack_uint24(val: int) -> bytes:
    """
    Packs a single unsigned 24-bit integer into 3 bytes (little-endian).
    Supports values 0 to 16,777,215 (2^24 - 1).
    """
    if not (0 <= val <= 0xFFFFFF):
        raise ValueError(f"Value {val} out of uint24 range [0, 16777215]")
    return bytes([val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF])


def unpack_uint24(data: Union[bytes, bytearray, memoryview], offset: int = 0) -> int:
    """
    Unpacks a single unsigned 24-bit integer from 3 bytes (little-endian) at given offset.
    """
    return data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)


def pack_token_sequence(token_ids: Sequence[int]) -> bytes:
    """
    Packs a sequence of token IDs into contiguous uint24 (3 bytes per token).
    Reduces memory footprint by 62.5% compared to 64-bit integers (3B vs 8B).
    """
    n = len(token_ids)
    buf = bytearray(n * 3)
    idx = 0
    for tid in token_ids:
        val = tid & 0xFFFFFF
        buf[idx] = val & 0xFF
        buf[idx + 1] = (val >> 8) & 0xFF
        buf[idx + 2] = (val >> 16) & 0xFF
        idx += 3
    return bytes(buf)


def unpack_token_sequence(packed_data: Union[bytes, bytearray, memoryview]) -> List[int]:
    """
    Unpacks a contiguous uint24 stream into a list of integer token IDs.
    """
    n_bytes = len(packed_data)
    if n_bytes % 3 != 0:
        raise ValueError(f"Packed uint24 byte length {n_bytes} is not a multiple of 3")
    n_tokens = n_bytes // 3
    result = [0] * n_tokens
    b_idx = 0
    for i in range(n_tokens):
        result[i] = packed_data[b_idx] | (packed_data[b_idx + 1] << 8) | (packed_data[b_idx + 2] << 16)
        b_idx += 3
    return result


class CompactVocabulary:
    """
    High-Performance Flat Byte-Ribbon Vocabulary with uint24 Offsets.

    Memory layout:
      1. offsets_uint24: (vocab_size + 1) * 3 bytes.
         offset[i] points to the start of token i in char_ribbon.
         offset[i+1] points to the end of token i in char_ribbon.
         token_bytes = char_ribbon[offset[i]:offset[i+1]].
      2. char_ribbon: Single contiguous byte buffer of all UTF-8 characters concatenated.
    """

    __slots__ = ("_char_ribbon", "_offsets_uint24", "_vocab_size", "_token_to_id_cache")

    def __init__(
        self,
        char_ribbon: Union[bytes, bytearray],
        offsets_uint24: Union[bytes, bytearray],
        vocab_size: int,
    ):
        self._char_ribbon = bytes(char_ribbon) if isinstance(char_ribbon, bytearray) else char_ribbon
        self._offsets_uint24 = bytes(offsets_uint24) if isinstance(offsets_uint24, bytearray) else offsets_uint24
        self._vocab_size = vocab_size
        self._token_to_id_cache: Optional[Dict[bytes, int]] = None

        expected_offset_len = (vocab_size + 1) * 3
        if len(self._offsets_uint24) < expected_offset_len:
            raise ValueError(
                f"Offset buffer size {len(self._offsets_uint24)} is smaller than expected {expected_offset_len} "
                f"for vocab size {vocab_size}"
            )

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def ribbon_bytes(self) -> int:
        return len(self._char_ribbon)

    @property
    def offset_bytes(self) -> int:
        return len(self._offsets_uint24)

    def __len__(self) -> int:
        return self._vocab_size

    def decode_token_bytes(self, token_id: int) -> bytes:
        """
        O(1) direct retrieval of token UTF-8 bytes from flat ribbon.
        Zero Python string object allocation.
        """
        if token_id < 0 or token_id >= self._vocab_size:
            return b""
        
        idx = token_id * 3
        off_data = self._offsets_uint24
        start = off_data[idx] | (off_data[idx + 1] << 8) | (off_data[idx + 2] << 16)
        end = off_data[idx + 3] | (off_data[idx + 4] << 8) | (off_data[idx + 5] << 16)
        return self._char_ribbon[start:end]

    def decode_token(self, token_id: int) -> str:
        """
        Decodes a single token ID into its UTF-8 string representation.
        """
        tb = self.decode_token_bytes(token_id)
        if not tb:
            if token_id < 256:
                return chr(token_id)
            return f"<{token_id}>"
        return tb.decode("utf-8", errors="replace")

    def __getitem__(self, token_id: int) -> str:
        return self.decode_token(token_id)

    def decode(self, token_ids: Sequence[int]) -> str:
        """
        Decodes a sequence of token IDs directly from the ribbon into a decoded string.
        """
        buf = bytearray()
        decode_bytes = self.decode_token_bytes
        for tid in token_ids:
            clean_id = tid % self._vocab_size
            tb = decode_bytes(clean_id)
            if tb:
                buf.extend(tb)
            elif clean_id < 256:
                buf.append(clean_id)
            else:
                buf.extend(f"<{clean_id}>".encode("utf-8"))
        return buf.decode("utf-8", errors="replace")

    def decode_packed(self, packed_tokens: Union[bytes, bytearray, memoryview]) -> str:
        """
        Decodes packed uint24 token stream directly without creating intermediate integer lists.
        """
        token_ids = unpack_token_sequence(packed_tokens)
        return self.decode(token_ids)

    def get_token_to_id_map(self) -> Dict[bytes, int]:
        """
        Lazily builds and returns the token_bytes -> token_id lookup dictionary for encoding.
        """
        if self._token_to_id_cache is None:
            mapping: Dict[bytes, int] = {}
            decode_bytes = self.decode_token_bytes
            for tid in range(self._vocab_size):
                tb = decode_bytes(tid)
                if tb and tb not in mapping:
                    mapping[tb] = tid
            self._token_to_id_cache = mapping
        return self._token_to_id_cache

    def get_memory_footprint(self) -> Dict[str, Any]:
        """
        Returns exact memory footprint telemetry for the compact vocabulary.
        """
        ribbon_sz = len(self._char_ribbon)
        offsets_sz = len(self._offsets_uint24)
        total_sz = ribbon_sz + offsets_sz + HEADER_SIZE
        total_mb = total_sz / (1024 * 1024)
        return {
            "vocab_size": self._vocab_size,
            "ribbon_bytes": ribbon_sz,
            "ribbon_kb": round(ribbon_sz / 1024, 2),
            "offsets_bytes": offsets_sz,
            "offsets_kb": round(offsets_sz / 1024, 2),
            "total_binary_bytes": total_sz,
            "total_binary_mb": round(total_mb, 3),
            "fits_in_l2_cache_3mb": total_mb <= 3.0,
            "fits_in_l3_cache_16mb": total_mb <= 16.0,
            "compression_vs_heap_15mb_pct": round((1.0 - (total_mb / 15.0)) * 100.0, 1),
        }

    def save_binary(self, file_path: str):
        """
        Serializes the compact vocabulary into a single ultra-dense binary file (.bin).
        """
        header = HEADER_STRUCT.pack(MAGIC_HEADER, self._vocab_size, len(self._char_ribbon))
        with open(file_path, "wb") as f:
            f.write(header)
            f.write(self._offsets_uint24)
            f.write(self._char_ribbon)

    @classmethod
    def load_binary(cls, file_path: str) -> "CompactVocabulary":
        """
        Loads a pre-compiled compact vocabulary binary file.
        Instant O(1) file ingestion.
        """
        with open(file_path, "rb") as f:
            header_bytes = f.read(HEADER_SIZE)
            if len(header_bytes) < HEADER_SIZE:
                raise ValueError("Truncated compact vocab binary header")
            magic, vocab_size, ribbon_len = HEADER_STRUCT.unpack(header_bytes)
            if magic != MAGIC_HEADER:
                raise ValueError(f"Invalid compact vocab magic header: {magic}")
            
            offsets_size = (vocab_size + 1) * 3
            offsets_uint24 = f.read(offsets_size)
            if len(offsets_uint24) < offsets_size:
                raise ValueError("Truncated offsets table in compact vocab binary")
            
            char_ribbon = f.read(ribbon_len)
            if len(char_ribbon) < ribbon_len:
                raise ValueError("Truncated character ribbon in compact vocab binary")

        return cls(char_ribbon=char_ribbon, offsets_uint24=offsets_uint24, vocab_size=vocab_size)

    @classmethod
    def build_from_dict(
        cls, id_to_token: Dict[int, Union[str, bytes]], vocab_size: Optional[int] = None
    ) -> "CompactVocabulary":
        """
        Constructs a CompactVocabulary from an existing {token_id: token_str_or_bytes} mapping.
        """
        if vocab_size is None:
            max_id = max(id_to_token.keys()) if id_to_token else 0
            vocab_size = max_id + 1

        ribbon = bytearray()
        offsets = bytearray((vocab_size + 1) * 3)

        curr_offset = 0
        for tid in range(vocab_size):
            # Write current offset at tid * 3
            idx = tid * 3
            offsets[idx] = curr_offset & 0xFF
            offsets[idx + 1] = (curr_offset >> 8) & 0xFF
            offsets[idx + 2] = (curr_offset >> 16) & 0xFF

            token_val = id_to_token.get(tid)
            if token_val is not None:
                if isinstance(token_val, str):
                    token_bytes = token_val.encode("utf-8")
                else:
                    token_bytes = bytes(token_val)
                ribbon.extend(token_bytes)
                curr_offset += len(token_bytes)
                if curr_offset > 0xFFFFFF:
                    raise OverflowError(f"Ribbon size {curr_offset} exceeds 24-bit limit (16MB)")

        # Write final sentinel offset at vocab_size * 3
        idx = vocab_size * 3
        offsets[idx] = curr_offset & 0xFF
        offsets[idx + 1] = (curr_offset >> 8) & 0xFF
        offsets[idx + 2] = (curr_offset >> 16) & 0xFF

        return cls(char_ribbon=bytes(ribbon), offsets_uint24=bytes(offsets), vocab_size=vocab_size)

    @classmethod
    def build_from_json(cls, json_path: str) -> "CompactVocabulary":
        """
        Ingests model_vocabulary.json and compiles it into a CompactVocabulary.
        """
        with open(json_path, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)

        id_to_token: Dict[int, bytes] = {}
        for k, raw in raw_vocab.items():
            try:
                tid = int(k)
            except ValueError:
                continue
            # Decode BPE markers ('Ġ' -> ' ', 'Ċ' -> '\n', 'ĉ' -> '\t')
            decoded = raw.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
            id_to_token[tid] = decoded.encode("utf-8")

        # Fallback single byte tokens 0..255 if missing
        for b in range(256):
            if b not in id_to_token:
                id_to_token[b] = bytes([b])

        return cls.build_from_dict(id_to_token)

    @classmethod
    def build_from_tokenizer(cls, tokenizer: Any) -> "CompactVocabulary":
        """
        Builds directly from a ByteTokenizer instance.
        """
        return cls.build_from_dict(tokenizer.id_to_token, vocab_size=tokenizer.vocab_size)


def get_or_create_compact_vocab(
    json_path: str = "model_vocabulary.json",
    bin_path: str = "compact_vocab.bin"
) -> CompactVocabulary:
    """
    Convenience loader: Loads compact_vocab.bin if available,
    otherwise parses model_vocabulary.json, compiles compact binary, and caches it.
    """
    if os.path.exists(bin_path):
        return CompactVocabulary.load_binary(bin_path)

    if not os.path.exists(json_path):
        # Check workspace root
        ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ws_json = os.path.join(ws_root, json_path)
        ws_bin = os.path.join(ws_root, bin_path)
        if os.path.exists(ws_bin):
            return CompactVocabulary.load_binary(ws_bin)
        if os.path.exists(ws_json):
            cv = CompactVocabulary.build_from_json(ws_json)
            cv.save_binary(ws_bin)
            return cv

    cv = CompactVocabulary.build_from_json(json_path)
    cv.save_binary(bin_path)
    return cv
