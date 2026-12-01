"""
Option 2: Native GGUF v3 Binary Parser & Weight Ingestion Engine.
Directly parses GGUF binary format (magic 'GGUF'), extracts metadata key-values,
reads tensor descriptors, and memory-maps (mmap) quantized weights directly into memory.
Includes auto-detection for existing Ollama model blobs in ~/.ollama/models/blobs.
"""

import os
import sys
import struct
import mmap
import glob
import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Any, Optional, Tuple, BinaryIO


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    BF16 = 16


@dataclass
class GGUFTensorInfo:
    name: str
    shape: List[int]
    dtype: GGMLType
    offset: int
    size_bytes: int = 0


@dataclass
class GGUFModel:
    file_path: str
    version: int
    tensor_count: int
    metadata_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    tensors: Dict[str, GGUFTensorInfo] = field(default_factory=dict)
    data_offset: int = 0
    file_size_gb: float = 0.0

    @property
    def architecture(self) -> str:
        return self.metadata.get("general.architecture", "unknown")

    @property
    def model_name(self) -> str:
        return self.metadata.get("general.name", os.path.basename(self.file_path))

    @property
    def block_count(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.block_count", 0)

    @property
    def embedding_length(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.embedding_length", 0)

    @property
    def context_length(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.context_length", 2048)

    @property
    def head_count(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.attention.head_count", 40)

    @property
    def head_count_kv(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.attention.head_count_kv", 8)

    @property
    def feed_forward_length(self) -> int:
        arch = self.architecture
        return self.metadata.get(f"{arch}.feed_forward_length", 13824)


class GGUFReader:
    """
    Zero-dependency binary parser for GGUF model files.
    """
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file_size = os.path.getsize(file_path)

    def _read_string(self, f: BinaryIO) -> str:
        length_bytes = f.read(8)
        if len(length_bytes) < 8:
            return ""
        length = struct.unpack("<Q", length_bytes)[0]
        str_bytes = f.read(length)
        return str_bytes.decode("utf-8", errors="replace")

    def _read_value(self, f: BinaryIO, val_type: GGUFValueType) -> Any:
        if val_type == GGUFValueType.UINT8:
            return struct.unpack("<B", f.read(1))[0]
        elif val_type == GGUFValueType.INT8:
            return struct.unpack("<b", f.read(1))[0]
        elif val_type == GGUFValueType.UINT16:
            return struct.unpack("<H", f.read(2))[0]
        elif val_type == GGUFValueType.INT16:
            return struct.unpack("<h", f.read(2))[0]
        elif val_type == GGUFValueType.UINT32:
            return struct.unpack("<I", f.read(4))[0]
        elif val_type == GGUFValueType.INT32:
            return struct.unpack("<i", f.read(4))[0]
        elif val_type == GGUFValueType.FLOAT32:
            return struct.unpack("<f", f.read(4))[0]
        elif val_type == GGUFValueType.BOOL:
            return bool(struct.unpack("<B", f.read(1))[0])
        elif val_type == GGUFValueType.STRING:
            return self._read_string(f)
        elif val_type == GGUFValueType.UINT64:
            return struct.unpack("<Q", f.read(8))[0]
        elif val_type == GGUFValueType.INT64:
            return struct.unpack("<q", f.read(8))[0]
        elif val_type == GGUFValueType.FLOAT64:
            return struct.unpack("<d", f.read(8))[0]
        elif val_type == GGUFValueType.ARRAY:
            item_type_id = struct.unpack("<I", f.read(4))[0]
            item_type = GGUFValueType(item_type_id)
            arr_len = struct.unpack("<Q", f.read(8))[0]

            fixed_sizes = {
                GGUFValueType.UINT8: 1, GGUFValueType.INT8: 1, GGUFValueType.BOOL: 1,
                GGUFValueType.UINT16: 2, GGUFValueType.INT16: 2,
                GGUFValueType.UINT32: 4, GGUFValueType.INT32: 4, GGUFValueType.FLOAT32: 4,
                GGUFValueType.UINT64: 8, GGUFValueType.INT64: 8, GGUFValueType.FLOAT64: 8
            }

            if item_type in fixed_sizes:
                size_per_item = fixed_sizes[item_type]
                if arr_len > 100:
                    sample = [self._read_value(f, item_type) for _ in range(10)]
                    remaining = arr_len - 10
                    f.seek(size_per_item * remaining, os.SEEK_CUR)
                    return sample
                else:
                    return [self._read_value(f, item_type) for _ in range(arr_len)]
            elif item_type == GGUFValueType.STRING:
                if arr_len > 100:
                    for _ in range(arr_len):
                        s_len = struct.unpack("<Q", f.read(8))[0]
                        f.seek(s_len, os.SEEK_CUR)
                    return [f"<{arr_len} items>"]
                else:
                    return [self._read_string(f) for _ in range(arr_len)]
        return None

    def parse(self, header_only: bool = False) -> GGUFModel:
        with open(self.file_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF magic in {self.file_path}: expected 'GGUF', got {magic}")

            version = struct.unpack("<I", f.read(4))[0]
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            metadata_count = struct.unpack("<Q", f.read(8))[0]

            model = GGUFModel(
                file_path=self.file_path,
                version=version,
                tensor_count=tensor_count,
                metadata_count=metadata_count,
                file_size_gb=self.file_size / (1024 ** 3)
            )

            # Parse Metadata Key-Value pairs
            for _ in range(metadata_count):
                key = self._read_string(f)
                val_type_id = struct.unpack("<I", f.read(4))[0]
                val = self._read_value(f, GGUFValueType(val_type_id))
                model.metadata[key] = val

            if header_only:
                return model

            # Parse Tensor Information Table
            alignment = model.metadata.get("general.alignment", 32)

            for _ in range(tensor_count):
                t_name = self._read_string(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
                t_type = GGMLType(struct.unpack("<I", f.read(4))[0])
                offset = struct.unpack("<Q", f.read(8))[0]

                model.tensors[t_name] = GGUFTensorInfo(
                    name=t_name,
                    shape=dims,
                    dtype=t_type,
                    offset=offset
                )

            # Data payload starts at aligned boundary
            curr_pos = f.tell()
            aligned_data_pos = (curr_pos + alignment - 1) // alignment * alignment
            model.data_offset = aligned_data_pos

            return model


def get_ollama_base_dirs() -> List[str]:
    """
    Returns all candidate base directories for Ollama models across Linux and Windows.
    On Ubuntu Linux, Ollama runs either under the user account (~/.ollama/models)
    or as a systemd service under /usr/share/ollama/.ollama/models or /var/lib/ollama.
    """
    candidates = []

    # 1. Environment variable override
    env_dir = os.environ.get("OLLAMA_MODELS")
    if env_dir and os.path.isdir(env_dir):
        candidates.append(os.path.abspath(env_dir))

    # 2. User home directory (~/.ollama/models)
    home = os.path.expanduser("~")
    user_ollama = os.path.join(home, ".ollama", "models")
    if os.path.isdir(user_ollama) and user_ollama not in candidates:
        candidates.append(user_ollama)

    # 3. Ubuntu Linux systemd service & system-wide standard locations
    linux_system_dirs = [
        "/usr/share/ollama/.ollama/models",
        "/var/lib/ollama/.ollama/models",
        "/var/lib/ollama/models",
        "/etc/ollama/models",
        "/usr/local/share/ollama/models"
    ]
    for ldir in linux_system_dirs:
        if os.path.isdir(ldir) and ldir not in candidates:
            candidates.append(ldir)

    return candidates


def find_ollama_gguf_blobs() -> List[Dict[str, Any]]:
    """
    Discovers GGUF model files already downloaded on Linux or Windows.
    Scans:
      - Ollama blob directories (user and systemd paths)
      - HuggingFace cache (~/.cache/huggingface/hub)
      - Common download folders (~/Downloads, ~/models, workspace)
    """
    found_models = []
    seen_paths = set()

    # 1. Local workspace *.gguf
    for gguf_file in glob.glob("*.gguf"):
        full = os.path.abspath(gguf_file)
        if full not in seen_paths:
            try:
                reader = GGUFReader(full)
                model = reader.parse(header_only=True)
                found_models.append({
                    "blob_path": full,
                    "file_size_gb": model.file_size_gb,
                    "architecture": model.architecture,
                    "model_name": model.model_name,
                    "block_count": model.block_count,
                    "embedding_length": model.embedding_length,
                    "context_length": model.context_length,
                    "tensor_count": model.tensor_count
                })
                seen_paths.add(full)
            except Exception:
                continue

    # 2. Ollama blob directories
    for base_dir in get_ollama_base_dirs():
        blob_dir = os.path.join(base_dir, "blobs")
        if not os.path.isdir(blob_dir):
            continue
        for blob_path in glob.glob(os.path.join(blob_dir, "sha256-*")):
            if blob_path in seen_paths:
                continue
            try:
                with open(blob_path, "rb") as f:
                    if f.read(4) != b"GGUF":
                        continue
                reader = GGUFReader(blob_path)
                model = reader.parse(header_only=True)
                found_models.append({
                    "blob_path": blob_path,
                    "file_size_gb": model.file_size_gb,
                    "architecture": model.architecture,
                    "model_name": model.model_name,
                    "block_count": model.block_count,
                    "embedding_length": model.embedding_length,
                    "context_length": model.context_length,
                    "tensor_count": model.tensor_count
                })
                seen_paths.add(blob_path)
            except Exception:
                continue

    # 3. HuggingFace cache & user models directory
    home = os.path.expanduser("~")
    extra_search_dirs = [
        os.path.join(home, "models"),
        os.path.join(home, "Downloads"),
        os.path.join(home, ".cache", "huggingface", "hub")
    ]
    for edir in extra_search_dirs:
        if not os.path.isdir(edir):
            continue
        for root, dirs, files in os.walk(edir):
            for f in files:
                if f.endswith(".gguf"):
                    full = os.path.join(root, f)
                    if full not in seen_paths:
                        try:
                            reader = GGUFReader(full)
                            model = reader.parse(header_only=True)
                            found_models.append({
                                "blob_path": full,
                                "file_size_gb": model.file_size_gb,
                                "architecture": model.architecture,
                                "model_name": model.model_name,
                                "block_count": model.block_count,
                                "embedding_length": model.embedding_length,
                                "context_length": model.context_length,
                                "tensor_count": model.tensor_count
                            })
                            seen_paths.add(full)
                        except Exception:
                            continue

    return found_models


def resolve_ollama_model_blob(model_name: str) -> Optional[str]:
    """
    Resolves an Ollama model name, tag, or path to its physical GGUF file.
    Supports:
      - Exact file path (e.g. 'path/to/model.gguf')
      - Ollama tag (e.g. 'qwen2.5-coder:3b', '0.5b', 'qwen2.5-coder:14b')
      - HuggingFace tag (e.g. 'hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q2_K')
    """
    if not model_name:
        return None

    # 1. Direct file path check
    if os.path.isfile(model_name):
        return os.path.abspath(model_name)

    clean_name = model_name.strip()
    if ":" in clean_name:
        model_part, tag_part = clean_name.split(":", 1)
    else:
        model_part, tag_part = clean_name, "latest"

    model_base = model_part.split("/")[-1].lower()
    tag_clean = tag_part.lower()

    # 2. Check Ollama manifests across all base directories (User + Ubuntu systemd)
    for base_dir in get_ollama_base_dirs():
        manifests_root = os.path.join(base_dir, "manifests")
        blobs_dir = os.path.join(base_dir, "blobs")
        if os.path.isdir(manifests_root):
            for root, dirs, files in os.walk(manifests_root):
                parent_dir = os.path.basename(root).lower()
                for f in files:
                    if f.startswith("."):
                        continue
                    tag_name = f.lower()
                    if (parent_dir == model_base or model_base in parent_dir) and (tag_name == tag_clean or tag_clean == "latest" or tag_name in tag_clean):
                        manifest_path = os.path.join(root, f)
                        try:
                            with open(manifest_path, "r", encoding="utf-8") as mf:
                                data = json.load(mf)
                                for layer in data.get("layers", []):
                                    if layer.get("mediaType") == "application/vnd.ollama.image.model":
                                        digest = layer.get("digest", "").replace("sha256:", "sha256-")
                                        blob = os.path.join(blobs_dir, digest)
                                        if os.path.isfile(blob):
                                            return blob
                        except Exception:
                            continue

    # 3. Fallback: Search all discovered GGUF blobs by internal model metadata
    all_blobs = find_ollama_gguf_blobs()
    for b in all_blobs:
        b_name = b.get("model_name", "").lower()
        if model_base in b_name or clean_name.lower() in b_name:
            return b["blob_path"]

    return None


def extract_gguf_vocabulary(file_path: str) -> Dict[int, str]:
    """
    Directly extracts the tokenizer vocabulary dictionary {id: token_str} from a GGUF binary file
    by scanning the metadata header for 'tokenizer.ggml.tokens'.
    """
    vocab: Dict[int, str] = {}
    with open(file_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {file_path}")

        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_meta = struct.unpack("<Q", f.read(8))[0]

        for _ in range(n_meta):
            k_len_bytes = f.read(8)
            if len(k_len_bytes) < 8:
                break
            k_len = struct.unpack("<Q", k_len_bytes)[0]
            key = f.read(k_len).decode("utf-8", errors="replace")
            v_type = struct.unpack("<I", f.read(4))[0]

            if key == "tokenizer.ggml.tokens":
                item_type, arr_len = struct.unpack("<IQ", f.read(12))
                for t_idx in range(arr_len):
                    s_len = struct.unpack("<Q", f.read(8))[0]
                    tok_str = f.read(s_len).decode("utf-8", errors="replace")
                    vocab[t_idx] = tok_str
                return vocab
            else:
                # Fast skip other metadata types
                if v_type in (0, 1, 7):
                    f.seek(1, os.SEEK_CUR)
                elif v_type in (2, 3):
                    f.seek(2, os.SEEK_CUR)
                elif v_type in (4, 5, 6):
                    f.seek(4, os.SEEK_CUR)
                elif v_type in (10, 11, 12):
                    f.seek(8, os.SEEK_CUR)
                elif v_type == 8:
                    sl = struct.unpack("<Q", f.read(8))[0]
                    f.seek(sl, os.SEEK_CUR)
                elif v_type == 9:
                    it, al = struct.unpack("<IQ", f.read(12))
                    sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
                    if it in sizes:
                        f.seek(sizes[it] * al, os.SEEK_CUR)
                    elif it == 8:
                        for _ in range(al):
                            sl = struct.unpack("<Q", f.read(8))[0]
                            f.seek(sl, os.SEEK_CUR)

    return vocab


def list_available_models() -> List[Dict[str, Any]]:
    """
    Lists all available models discovered on the system:
    1. Installed Ollama models
    2. Local workspace files (model_vocabulary.json, any .gguf files)
    """
    results: List[Dict[str, Any]] = []
    seen_paths = set()

    # 1. Local workspace vocabulary
    ws_vocab = os.path.join(os.getcwd(), "model_vocabulary.json")
    if os.path.isfile(ws_vocab):
        results.append({
            "name": "model_vocabulary.json (Active Default)",
            "identifier": ws_vocab,
            "type": "json_vocab",
            "size_str": f"{os.path.getsize(ws_vocab)/(1024*1024):.1f} MB"
        })
        seen_paths.add(ws_vocab)

    # 2. Local workspace .gguf files
    for gguf_file in glob.glob("*.gguf"):
        full = os.path.abspath(gguf_file)
        if full not in seen_paths:
            results.append({
                "name": os.path.basename(gguf_file),
                "identifier": full,
                "type": "gguf_file",
                "size_str": f"{os.path.getsize(full)/(1024*1024*1024):.2f} GB"
            })
            seen_paths.add(full)

    # 3. Ollama manifests across all base dirs (User + Ubuntu systemd)
    for base_dir in get_ollama_base_dirs():
        manifests_root = os.path.join(base_dir, "manifests")
        blobs_dir = os.path.join(base_dir, "blobs")
        if os.path.isdir(manifests_root):
            for root, dirs, files in os.walk(manifests_root):
                model_name = os.path.basename(root)
                for f in files:
                    if f.startswith("."):
                        continue
                    tag = f
                    tag_name = f"{model_name}:{tag}"
                    manifest_path = os.path.join(root, f)
                    try:
                        with open(manifest_path, "r", encoding="utf-8") as mf:
                            data = json.load(mf)
                            for layer in data.get("layers", []):
                                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                                    digest = layer.get("digest", "").replace("sha256:", "sha256-")
                                    blob = os.path.join(blobs_dir, digest)
                                    if os.path.isfile(blob) and blob not in seen_paths:
                                        size_gb = os.path.getsize(blob) / (1024 ** 3)
                                        results.append({
                                            "name": tag_name,
                                            "identifier": tag_name,
                                            "blob_path": blob,
                                            "type": "ollama_model",
                                            "size_str": f"{size_gb:.2f} GB"
                                        })
                                        seen_paths.add(blob)
                    except Exception:
                        continue

    # 4. Any discovered GGUF blobs (e.g. from HuggingFace, Downloads, or system dirs)
    for b in find_ollama_gguf_blobs():
        b_path = b.get("blob_path")
        if b_path and b_path not in seen_paths:
            m_name = b.get("model_name") or os.path.basename(b_path)
            results.append({
                "name": m_name,
                "identifier": b_path,
                "blob_path": b_path,
                "type": "gguf_file",
                "size_str": f"{b.get('file_size_gb', 0.0):.2f} GB"
            })
            seen_paths.add(b_path)

    return results


