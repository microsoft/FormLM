# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Safe loading utilities for pretrained models, configs, tokenizers, and checkpoints.

Provides defense-in-depth validation against untrusted deserialization (CWE-502)
when loading Hugging Face artifacts or resuming training from local checkpoints.
"""

import inspect
import json
import logging
import os
import pickletools
import re
import tarfile
import zipfile
from typing import Any, FrozenSet, List, Optional, Tuple, Type, Union

logger = logging.getLogger(__name__)

# PyTorch legacy (pre-1.6 non-ZIP) serialization magic number.
_PYTORCH_LEGACY_MAGIC_NUMBER = 0x1950A86A20F9469CFC6C

# Valid Hugging Face Hub repository identifier: "model" or "namespace/model".
_HUB_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?(?:/[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)?$"
)

# Valid Hugging Face Hub revision (branch, tag, or commit hash).
_HUB_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")

# URL scheme prefix (distinct from Windows drive paths such as "C:\\...").
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

# Windows drive prefix.
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# Standard Hugging Face Trainer checkpoint directory name.
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")

_PICKLE_EXTENSIONS = frozenset({".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"})
_LOCAL_FILE_EXTENSIONS = _PICKLE_EXTENSIONS | frozenset(
    {".safetensors", ".json", ".txt", ".gguf", ".tar", ".zip", ".model"}
)
_SAFETENSORS_EXTENSION = ".safetensors"
_SAFETENSORS_SINGLE_FILE = "model.safetensors"
_SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
_PYTORCH_INDEX_FILE = "pytorch_model.bin.index.json"
# Trainer writes training_args.bin on save, but never loads it during checkpoint resume.
_IGNORED_CHECKPOINT_BIN_FILES = frozenset({"training_args.bin"})

# Opcodes that bypass standard GLOBAL/STACK_GLOBAL allowlist checks or use legacy instantiation.
_DISALLOWED_PICKLE_OPCODES = frozenset({"INST", "OBJ", "EXT1", "EXT2", "EXT4"})

# Strict allowlist of safe globals permitted in PyTorch tensor/optimizer/RNG pickle streams.
SAFE_PICKLE_GLOBALS: FrozenSet[Tuple[str, str]] = frozenset(
    {
        # PyTorch tensor, parameter, and storage reconstruction
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor_v3"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_parameter_with_state"),
        ("torch._utils", "_rebuild_qtensor"),
        ("torch._utils", "_rebuild_sparse_tensor"),
        ("torch", "Size"),
        ("torch", "device"),
        ("torch", "dtype"),
        ("torch", "BoolStorage"),
        ("torch", "ByteStorage"),
        ("torch", "CharStorage"),
        ("torch", "ShortStorage"),
        ("torch", "IntStorage"),
        ("torch", "LongStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("torch", "FloatStorage"),
        ("torch", "DoubleStorage"),
        ("torch", "ComplexFloatStorage"),
        ("torch", "ComplexDoubleStorage"),
        ("torch", "UntypedStorage"),
        # Standard container types used in state dicts and optimizer/scheduler state
        ("collections", "OrderedDict"),
        # NumPy reconstruction used in Trainer RNG state files
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        # Built-in C codec encoder used by NumPy protocol-2 byte arrays in RNG state
        ("_codecs", "encode"),
    }
)

_UNKNOWN = object()
_MARK = object()


class UnsafeDeserializationError(ValueError):
    """Raised when loading a model, config, tokenizer, or checkpoint would be unsafe."""


def _is_safetensors_available() -> bool:
    try:
        import safetensors.torch  # noqa: F401
        return True
    except ImportError:
        return False


def _supports_kwarg(func: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return param_name in sig.parameters


def _supports_trust_remote_code(cls: Type[Any]) -> bool:
    from_pretrained = getattr(cls, "from_pretrained", None)
    if from_pretrained is None:
        return False
    if _supports_kwarg(from_pretrained, "trust_remote_code"):
        return True
    # Newer transformers PreTrainedModel/PretrainedConfig accept trust_remote_code via **kwargs.
    if _supports_kwarg(from_pretrained, "use_safetensors") or _supports_kwarg(from_pretrained, "token"):
        return True
    return False


def _is_within_dir(path: str, root_dir: str) -> bool:
    real_root = os.path.realpath(root_dir)
    real_path = os.path.realpath(path)
    try:
        return os.path.commonpath([real_root, real_path]) == real_root
    except ValueError:
        return False


def _is_local_path_like(source: str) -> bool:
    if os.path.exists(source) or os.path.islink(source):
        return True
    if source.startswith((".", "/", "\\", "~")):
        return True
    if _WINDOWS_DRIVE_RE.match(source):
        return True
    if "\\" in source:
        return True
    _, ext = os.path.splitext(source.lower())
    if ext in _LOCAL_FILE_EXTENSIONS:
        return True
    return False


def validate_pretrained_source(source: str) -> Tuple[str, bool]:
    """Validate a model/config/tokenizer path or Hub repo ID.

    Returns:
        Tuple of ``(validated_source, is_local)``.

    Raises:
        UnsafeDeserializationError: If the source is malformed, a remote URL,
            contains null bytes, or is a non-existent local path with traversal.
        FileNotFoundError: If a local path does not exist.
    """
    if not isinstance(source, str) or not source.strip():
        raise UnsafeDeserializationError("Pretrained model/config/tokenizer path or identifier must be a non-empty string.")
    if "\x00" in source:
        raise UnsafeDeserializationError("Null bytes are not allowed in model/config/tokenizer paths.")

    cleaned = source.strip()
    if _URL_SCHEME_RE.match(cleaned):
        raise UnsafeDeserializationError(
            f"Direct remote URLs are disallowed for pretrained artifacts: {cleaned!r}. "
            "Use a validated Hugging Face Hub repository identifier or a trusted local directory."
        )

    if _is_local_path_like(cleaned):
        expanded = os.path.expanduser(cleaned)
        if not os.path.exists(expanded):
            parts = re.split(r"[\\/]", cleaned)
            if ".." in parts:
                raise UnsafeDeserializationError(
                    f"Path traversal in non-existent local path is disallowed: {cleaned!r}"
                )
            _, ext = os.path.splitext(cleaned.lower())
            if ext in _PICKLE_EXTENSIONS:
                raise UnsafeDeserializationError(
                    f"Direct pickle file paths are disallowed by default: {cleaned!r}"
                )
            raise FileNotFoundError(f"Local pretrained path does not exist: {cleaned!r}")
        return os.path.realpath(expanded), True

    if ".." in cleaned or not _HUB_REPO_ID_RE.match(cleaned):
        raise UnsafeDeserializationError(
            f"Invalid Hugging Face Hub repository identifier: {cleaned!r}"
        )
    return cleaned, False


def validate_revision(revision: Optional[str]) -> Optional[str]:
    """Validate an optional Hugging Face Hub git revision."""
    if revision is None:
        return None
    if not isinstance(revision, str) or not revision.strip():
        raise UnsafeDeserializationError("Model revision must be a non-empty string when provided.")
    cleaned = revision.strip()
    if (
        "\x00" in cleaned
        or ".." in cleaned
        or cleaned.startswith("/")
        or cleaned.endswith("/")
        or not _HUB_REVISION_RE.match(cleaned)
    ):
        raise UnsafeDeserializationError(f"Invalid model revision: {revision!r}")
    return cleaned


def validate_cache_dir(cache_dir: Optional[str]) -> Optional[str]:
    """Validate an optional local cache directory path."""
    if cache_dir is None:
        return None
    if not isinstance(cache_dir, str) or not cache_dir.strip():
        raise UnsafeDeserializationError("cache_dir must be a non-empty string when provided.")
    if "\x00" in cache_dir or _URL_SCHEME_RE.match(cache_dir.strip()):
        raise UnsafeDeserializationError(f"Invalid cache_dir: {cache_dir!r}")
    return cache_dir.strip()


def _validate_local_dir_symlinks(directory: str, forbid_all_symlinks: bool = False) -> None:
    real_root = os.path.realpath(directory)
    for current_root, dirs, files in os.walk(real_root, followlinks=False):
        for name in dirs + files:
            entry_path = os.path.join(current_root, name)
            if os.path.islink(entry_path):
                if forbid_all_symlinks:
                    raise UnsafeDeserializationError(
                        f"Symlinks are not permitted inside checkpoint directory: {entry_path!r}"
                    )
                if not os.path.exists(entry_path) or not _is_within_dir(entry_path, real_root):
                    raise UnsafeDeserializationError(
                        f"Symlink escapes model directory boundary: {entry_path!r}"
                    )


def _load_and_validate_json_file(file_path: str) -> dict:
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            parsed = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnsafeDeserializationError(f"Failed to parse JSON configuration file {file_path!r}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise UnsafeDeserializationError(f"Configuration file {file_path!r} must contain a JSON object.")

    for forbidden_key in ("auto_map", "custom_pipelines"):
        if parsed.get(forbidden_key):
            raise UnsafeDeserializationError(
                f"Configuration file {file_path!r} defines {forbidden_key!r}, which enables custom remote code "
                "execution and is disallowed."
            )
    return parsed


def _inspect_pickle_stream(
    stream: Any,
    allowed_globals: FrozenSet[Tuple[str, str]],
) -> Tuple[int, Optional[Any]]:
    """Statically inspect one pickle stream without executing it.

    Returns:
        Tuple of ``(end_pos, first_scalar_value)`` where ``end_pos`` is the byte
        offset immediately following the ``STOP`` opcode.
    """
    stack: List[Any] = []
    memo: dict = {}
    saw_stop = False
    end_pos = 0
    first_pushed: Optional[Any] = None

    def _pop(count: int = 1) -> List[Any]:
        popped = []
        for _ in range(count):
            popped.append(stack.pop() if stack else _UNKNOWN)
        return popped

    def _pop_to_mark() -> None:
        while stack:
            item = stack.pop()
            if item is _MARK:
                return

    try:
        for opcode, arg, pos in pickletools.genops(stream):
            name = opcode.name

            if name in _DISALLOWED_PICKLE_OPCODES:
                raise UnsafeDeserializationError(
                    f"Disallowed pickle opcode {name!r} at offset {pos}."
                )

            if name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise UnsafeDeserializationError(
                        f"Malformed GLOBAL pickle opcode argument {arg!r} at offset {pos}."
                    )
                module, attr = arg.split(" ", 1)
                if (module, attr) not in allowed_globals:
                    raise UnsafeDeserializationError(
                        f"Disallowed pickle global '{module}.{attr}' at offset {pos}."
                    )
                stack.append(_UNKNOWN)
            elif name == "STACK_GLOBAL":
                attr, module = _pop(2)
                if not isinstance(module, str) or not isinstance(attr, str):
                    raise UnsafeDeserializationError(
                        f"Unverifiable dynamic STACK_GLOBAL operands at offset {pos}."
                    )
                if (module, attr) not in allowed_globals:
                    raise UnsafeDeserializationError(
                        f"Disallowed pickle global '{module}.{attr}' at offset {pos}."
                    )
                stack.append(_UNKNOWN)
            elif name in (
                "SHORT_BINUNICODE",
                "BINUNICODE",
                "BINUNICODE8",
                "UNICODE",
                "STRING",
                "BINSTRING",
                "SHORT_BINSTRING",
            ):
                stack.append(arg)
                if first_pushed is None:
                    first_pushed = arg
            elif name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"):
                stack.append(arg)
                if first_pushed is None:
                    first_pushed = arg
            elif name in (
                "FLOAT",
                "BINFLOAT",
                "NONE",
                "NEWTRUE",
                "NEWFALSE",
                "BYTES",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
                "BYTEARRAY8",
                "EMPTY_DICT",
                "EMPTY_LIST",
                "EMPTY_TUPLE",
                "EMPTY_SET",
                "NEXT_BUFFER",
                "PERSID",
            ):
                stack.append(_UNKNOWN)
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if stack:
                    memo[int(arg)] = stack[-1]
            elif name == "MEMOIZE":
                if stack:
                    memo[len(memo)] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                stack.append(memo.get(int(arg), _UNKNOWN))
            elif name == "MARK":
                stack.append(_MARK)
            elif name == "POP":
                _pop(1)
            elif name == "POP_MARK":
                _pop_to_mark()
            elif name == "DUP":
                stack.append(stack[-1] if stack else _UNKNOWN)
            elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
                _pop_to_mark()
                stack.append(_UNKNOWN)
            elif name == "TUPLE1":
                _pop(1)
                stack.append(_UNKNOWN)
            elif name == "TUPLE2":
                _pop(2)
                stack.append(_UNKNOWN)
            elif name == "TUPLE3":
                _pop(3)
                stack.append(_UNKNOWN)
            elif name in ("REDUCE", "NEWOBJ"):
                _pop(2)
                stack.append(_UNKNOWN)
            elif name == "NEWOBJ_EX":
                _pop(3)
                stack.append(_UNKNOWN)
            elif name in ("BUILD", "APPEND"):
                _pop(1)
                if stack:
                    stack[-1] = _UNKNOWN
            elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
                _pop_to_mark()
                if stack:
                    stack[-1] = _UNKNOWN
            elif name == "SETITEM":
                _pop(2)
                if stack:
                    stack[-1] = _UNKNOWN
            elif name == "BINPERSID":
                _pop(1)
                stack.append(_UNKNOWN)
            elif name in ("PROTO", "FRAME", "READONLY_BUFFER"):
                pass
            elif name == "STOP":
                saw_stop = True
                end_pos = pos + 1
                break
            else:
                raise UnsafeDeserializationError(
                    f"Unsupported pickle opcode {name!r} at offset {pos}."
                )
    except UnsafeDeserializationError:
        raise
    except Exception as exc:
        raise UnsafeDeserializationError(f"Malformed pickle stream: {exc}") from exc

    if not saw_stop:
        raise UnsafeDeserializationError("Truncated pickle stream missing STOP opcode.")

    return end_pos, first_pushed


def validate_pickle_bytes(
    data: bytes,
    allowed_globals: Optional[FrozenSet[Tuple[str, str]]] = None,
    allow_trailing_bytes: bool = False,
) -> int:
    """Validate raw pickle bytes against a strict opcode and global allowlist."""
    globals_allowlist = SAFE_PICKLE_GLOBALS if allowed_globals is None else allowed_globals
    end_pos, _ = _inspect_pickle_stream(data, globals_allowlist)
    if not allow_trailing_bytes and end_pos != len(data):
        raise UnsafeDeserializationError(
            f"Unexpected trailing bytes after pickle STOP opcode ({len(data) - end_pos} extra bytes)."
        )
    return end_pos


def _validate_zip_member_name(name: str) -> None:
    if (
        "\x00" in name
        or name.startswith(("/", "\\"))
        or _WINDOWS_DRIVE_RE.match(name)
        or ".." in re.split(r"[\\/]", name)
    ):
        raise UnsafeDeserializationError(f"Unsafe archive member path in PyTorch archive: {name!r}")


def validate_pickle_file(
    file_path: str,
    allowed_globals: Optional[FrozenSet[Tuple[str, str]]] = None,
) -> None:
    """Statically validate a PyTorch checkpoint or pickle file before deserialization.

    Supports PyTorch ZIP archives (``data.pkl``), raw pickle files, and legacy
    non-ZIP PyTorch checkpoint files. Raises ``UnsafeDeserializationError`` if
    any disallowed opcode, global, or archive path traversal is detected.
    """
    globals_allowlist = SAFE_PICKLE_GLOBALS if allowed_globals is None else allowed_globals

    if not os.path.isfile(file_path):
        raise UnsafeDeserializationError(f"Expected a regular file for pickle validation: {file_path!r}")

    if zipfile.is_zipfile(file_path):
        try:
            with zipfile.ZipFile(file_path, "r") as archive:
                pkl_members = []
                for info in archive.infolist():
                    _validate_zip_member_name(info.filename)
                    lower_name = info.filename.lower()
                    if lower_name.endswith(".pkl") or os.path.basename(lower_name) == "pickle":
                        pkl_members.append(info.filename)

                if not pkl_members:
                    raise UnsafeDeserializationError(
                        f"PyTorch ZIP archive {file_path!r} contains no pickle stream to validate."
                    )

                for member in pkl_members:
                    validate_pickle_bytes(
                        archive.read(member),
                        allowed_globals=globals_allowlist,
                        allow_trailing_bytes=False,
                    )
        except UnsafeDeserializationError:
            raise
        except (OSError, zipfile.BadZipFile) as exc:
            raise UnsafeDeserializationError(f"Invalid PyTorch ZIP archive {file_path!r}: {exc}") from exc
        return

    if tarfile.is_tarfile(file_path):
        raise UnsafeDeserializationError(
            f"Legacy tar-formatted PyTorch archive is disallowed: {file_path!r}"
        )

    file_size = os.path.getsize(file_path)
    with open(file_path, "rb") as handle:
        end_pos, first_scalar = _inspect_pickle_stream(handle, globals_allowlist)
        if end_pos == file_size:
            return

        # Legacy non-ZIP PyTorch format stores 5 consecutive pickle streams followed by raw tensor data.
        if first_scalar == _PYTORCH_LEGACY_MAGIC_NUMBER:
            for _ in range(4):
                _inspect_pickle_stream(handle, globals_allowlist)
            return

        raise UnsafeDeserializationError(
            f"Unexpected trailing bytes after pickle stream in {file_path!r}."
        )


def _find_local_weight_files(model_dir: str) -> Tuple[List[str], List[str]]:
    """Return ``(safetensors_files, pickle_weight_files)`` directly inside ``model_dir``."""
    safetensors_files: List[str] = []
    pickle_files: List[str] = []

    for name in sorted(os.listdir(model_dir)):
        full_path = os.path.join(model_dir, name)
        if not os.path.isfile(full_path):
            continue
        lower = name.lower()
        if lower == _SAFETENSORS_INDEX_FILE or lower.endswith(_SAFETENSORS_EXTENSION):
            safetensors_files.append(full_path)
        elif lower in _IGNORED_CHECKPOINT_BIN_FILES:
            continue
        else:
            _, ext = os.path.splitext(lower)
            if ext in _PICKLE_EXTENSIONS:
                pickle_files.append(full_path)

    return safetensors_files, pickle_files


def _validate_weight_index_file(index_path: str, root_dir: str, expected_ext: str) -> List[str]:
    """Validate a sharded weight index JSON file and return resolved shard paths."""
    real_dir = os.path.realpath(root_dir)
    index_data = _load_and_validate_json_file(index_path)
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise UnsafeDeserializationError(f"Invalid weight index file: {index_path!r}")

    shard_paths: List[str] = []
    for shard_name in sorted(set(weight_map.values())):
        if (
            not isinstance(shard_name, str)
            or "\x00" in shard_name
            or ".." in re.split(r"[\\/]", shard_name)
            or not shard_name.lower().endswith(expected_ext)
        ):
            raise UnsafeDeserializationError(
                f"Invalid shard entry {shard_name!r} in weight index {index_path!r}."
            )
        shard_path = os.path.join(real_dir, shard_name)
        if not os.path.isfile(shard_path) or not _is_within_dir(shard_path, real_dir):
            raise UnsafeDeserializationError(
                f"Shard file escapes directory boundary or does not exist: {shard_name!r}"
            )
        shard_paths.append(os.path.realpath(shard_path))
    return shard_paths


def _load_safetensors_state_dict_from_dir(model_dir: str) -> dict:
    from safetensors.torch import load_file

    real_dir = os.path.realpath(model_dir)
    single_path = os.path.join(real_dir, _SAFETENSORS_SINGLE_FILE)
    if os.path.isfile(single_path):
        if not _is_within_dir(single_path, real_dir):
            raise UnsafeDeserializationError(f"Safetensors file escapes model directory: {single_path!r}")
        return load_file(single_path, device="cpu")

    index_path = os.path.join(real_dir, _SAFETENSORS_INDEX_FILE)
    if os.path.isfile(index_path):
        shard_paths = _validate_weight_index_file(index_path, real_dir, _SAFETENSORS_EXTENSION)
        state_dict = {}
        for shard_path in shard_paths:
            state_dict.update(load_file(shard_path, device="cpu"))
        return state_dict

    sf_candidates = [
        os.path.join(real_dir, name)
        for name in sorted(os.listdir(real_dir))
        if name.lower().endswith(_SAFETENSORS_EXTENSION) and os.path.isfile(os.path.join(real_dir, name))
    ]
    if len(sf_candidates) == 1:
        return load_file(sf_candidates[0], device="cpu")

    raise UnsafeDeserializationError(
        f"Unable to locate a valid safetensors weight file or index in {model_dir!r}."
    )


def load_config_safely(
    config_cls: Type[Any],
    pretrained_model_name_or_path: str,
    **kwargs: Any,
) -> Any:
    """Safely load a pretrained model configuration.

    For local paths, reads and validates JSON directly (avoiding non-JSON
    deserialization paths and rejecting ``auto_map`` remote code definitions).
    For Hugging Face Hub identifiers, validates the repo ID and revision and
    enforces ``trust_remote_code=False``.
    """
    if kwargs.get("trust_remote_code"):
        raise UnsafeDeserializationError("trust_remote_code=True is disallowed for security reasons.")

    revision = validate_revision(kwargs.pop("revision", None))
    if "cache_dir" in kwargs:
        kwargs["cache_dir"] = validate_cache_dir(kwargs["cache_dir"])

    validated_source, is_local = validate_pretrained_source(pretrained_model_name_or_path)

    if is_local:
        if os.path.isdir(validated_source):
            _validate_local_dir_symlinks(validated_source)
            config_file = os.path.join(validated_source, "config.json")
            if not os.path.isfile(config_file) or not _is_within_dir(config_file, validated_source):
                raise UnsafeDeserializationError(
                    f"Local directory {validated_source!r} does not contain a safe 'config.json' file."
                )
        else:
            if not validated_source.lower().endswith(".json"):
                raise UnsafeDeserializationError(
                    f"Local config file must be a JSON file, got: {validated_source!r}"
                )
            config_file = validated_source

        config_dict = _load_and_validate_json_file(config_file)
        dict_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("cache_dir", "local_files_only", "force_download", "trust_remote_code", "use_auth_token", "token")
        }
        return config_cls.from_dict(config_dict, **dict_kwargs)

    call_kwargs = dict(kwargs)
    call_kwargs.pop("trust_remote_code", None)
    if revision is not None and _supports_kwarg(config_cls.from_pretrained, "revision"):
        call_kwargs["revision"] = revision
    if _supports_trust_remote_code(config_cls):
        call_kwargs["trust_remote_code"] = False

    config = config_cls.from_pretrained(validated_source, **call_kwargs)
    for forbidden_attr in ("auto_map", "custom_pipelines"):
        if getattr(config, forbidden_attr, None):
            raise UnsafeDeserializationError(
                f"Loaded configuration from {validated_source!r} contains disallowed {forbidden_attr!r}."
            )
    return config


def load_tokenizer_safely(
    tokenizer_cls: Type[Any],
    pretrained_model_name_or_path: str,
    **kwargs: Any,
) -> Any:
    """Safely load a pretrained tokenizer with source validation and remote code disabled."""
    if kwargs.get("trust_remote_code"):
        raise UnsafeDeserializationError("trust_remote_code=True is disallowed for security reasons.")

    revision = validate_revision(kwargs.pop("revision", None))
    if "cache_dir" in kwargs:
        kwargs["cache_dir"] = validate_cache_dir(kwargs["cache_dir"])

    validated_source, is_local = validate_pretrained_source(pretrained_model_name_or_path)

    if is_local:
        if os.path.isfile(validated_source):
            _, ext = os.path.splitext(validated_source.lower())
            if ext in _PICKLE_EXTENSIONS:
                raise UnsafeDeserializationError(
                    f"Pickle files are disallowed as tokenizer sources: {validated_source!r}"
                )
        elif os.path.isdir(validated_source):
            _validate_local_dir_symlinks(validated_source)
            for cfg_name in ("tokenizer_config.json", "config.json"):
                cfg_path = os.path.join(validated_source, cfg_name)
                if os.path.isfile(cfg_path):
                    _load_and_validate_json_file(cfg_path)

    call_kwargs = dict(kwargs)
    call_kwargs.pop("trust_remote_code", None)
    if revision is not None and _supports_kwarg(tokenizer_cls.from_pretrained, "revision"):
        call_kwargs["revision"] = revision
    if _supports_trust_remote_code(tokenizer_cls):
        call_kwargs["trust_remote_code"] = False

    return tokenizer_cls.from_pretrained(validated_source, **call_kwargs)


def load_model_safely(
    model_cls: Type[Any],
    pretrained_model_name_or_path: str,
    *,
    allow_unsafe_pickle: bool = False,
    **kwargs: Any,
) -> Any:
    """Safely load a pretrained PyTorch model.

    By default (``allow_unsafe_pickle=False``), enforces ``safetensors`` weight
    loading and disables remote code execution to prevent untrusted pickle
    deserialization (CWE-502). When ``allow_unsafe_pickle=True`` is explicitly
    requested for trusted legacy checkpoints, all local pickle weight files are
    still statically validated against ``SAFE_PICKLE_GLOBALS`` prior to loading.
    """
    if kwargs.get("trust_remote_code"):
        raise UnsafeDeserializationError("trust_remote_code=True is disallowed for security reasons.")
    if kwargs.get("use_safetensors") is False and not allow_unsafe_pickle:
        raise UnsafeDeserializationError(
            "use_safetensors=False requires allow_unsafe_pickle=True."
        )

    revision = validate_revision(kwargs.pop("revision", None))
    if "cache_dir" in kwargs:
        kwargs["cache_dir"] = validate_cache_dir(kwargs["cache_dir"])

    validated_source, is_local = validate_pretrained_source(pretrained_model_name_or_path)

    supports_use_safetensors = _supports_kwarg(model_cls.from_pretrained, "use_safetensors")
    supports_weights_only = _supports_kwarg(model_cls.from_pretrained, "weights_only")
    supports_trust_remote = _supports_trust_remote_code(model_cls)

    call_kwargs = dict(kwargs)
    call_kwargs.pop("trust_remote_code", None)
    if supports_trust_remote:
        call_kwargs["trust_remote_code"] = False
    if supports_weights_only:
        call_kwargs["weights_only"] = True

    if is_local:
        if os.path.isfile(validated_source):
            _, ext = os.path.splitext(validated_source.lower())
            if ext == _SAFETENSORS_EXTENSION:
                if not _is_safetensors_available():
                    raise UnsafeDeserializationError(
                        "Loading a .safetensors file requires the 'safetensors' package to be installed."
                    )
                from safetensors.torch import load_file

                state_dict = load_file(validated_source, device="cpu")
                fallback_kwargs = {
                    k: v
                    for k, v in call_kwargs.items()
                    if k not in ("use_safetensors", "weights_only", "trust_remote_code", "revision")
                }
                return model_cls.from_pretrained(None, state_dict=state_dict, **fallback_kwargs)
            if ext in _PICKLE_EXTENSIONS:
                if not allow_unsafe_pickle:
                    raise UnsafeDeserializationError(
                        f"Refusing to deserialize pickle model file {validated_source!r} by default. "
                        "Convert weights to safetensors or pass --allow_unsafe_pickle_loading only for trusted files."
                    )
                logger.warning(
                    "Loading trusted local pickle model file %s after static pickle validation.",
                    validated_source,
                )
                validate_pickle_file(validated_source)
                return model_cls.from_pretrained(validated_source, **call_kwargs)
            raise UnsafeDeserializationError(
                f"Unsupported local model weight file format: {validated_source!r}"
            )

        _validate_local_dir_symlinks(validated_source)
        cfg_path = os.path.join(validated_source, "config.json")
        if os.path.isfile(cfg_path):
            _load_and_validate_json_file(cfg_path)

        safetensors_files, pickle_files = _find_local_weight_files(validated_source)

        if safetensors_files:
            sf_index_path = os.path.join(validated_source, _SAFETENSORS_INDEX_FILE)
            if os.path.isfile(sf_index_path):
                _validate_weight_index_file(sf_index_path, validated_source, _SAFETENSORS_EXTENSION)
            if supports_use_safetensors and _is_safetensors_available():
                call_kwargs["use_safetensors"] = True
                return model_cls.from_pretrained(validated_source, **call_kwargs)
            if _is_safetensors_available():
                state_dict = _load_safetensors_state_dict_from_dir(validated_source)
                fallback_kwargs = {
                    k: v
                    for k, v in call_kwargs.items()
                    if k not in ("use_safetensors", "weights_only", "trust_remote_code", "revision")
                }
                if fallback_kwargs.get("config") is None and os.path.isfile(cfg_path):
                    config_cls = getattr(model_cls, "config_class", None)
                    if config_cls is not None:
                        fallback_kwargs["config"] = load_config_safely(config_cls, validated_source)
                return model_cls.from_pretrained(None, state_dict=state_dict, **fallback_kwargs)
            if not allow_unsafe_pickle:
                raise UnsafeDeserializationError(
                    f"Model directory {validated_source!r} contains safetensors weights, but the 'safetensors' "
                    "package is not installed. Install 'safetensors' or pass --allow_unsafe_pickle_loading "
                    "only for trusted local checkpoints."
                )

        if not allow_unsafe_pickle:
            raise UnsafeDeserializationError(
                f"Refusing to load pickle-based PyTorch weights from {validated_source!r} by default (CWE-502). "
                "Convert weights to safetensors ('model.safetensors') or pass --allow_unsafe_pickle_loading "
                "only for trusted local checkpoints."
            )

        pt_index_path = os.path.join(validated_source, _PYTORCH_INDEX_FILE)
        if os.path.isfile(pt_index_path):
            indexed_shards = _validate_weight_index_file(pt_index_path, validated_source, ".bin")
            for shard_path in indexed_shards:
                if shard_path not in pickle_files:
                    pickle_files.append(shard_path)

        if not pickle_files:
            raise UnsafeDeserializationError(
                f"No supported model weight files found in local directory {validated_source!r}."
            )

        logger.warning(
            "Loading trusted local pickle weights from %s after static pickle validation.",
            validated_source,
        )
        for pkl_file in pickle_files:
            validate_pickle_file(pkl_file)

        if supports_use_safetensors:
            call_kwargs["use_safetensors"] = False
        return model_cls.from_pretrained(validated_source, **call_kwargs)

    # Hugging Face Hub repository identifier
    if revision is not None and _supports_kwarg(model_cls.from_pretrained, "revision"):
        call_kwargs["revision"] = revision

    if not allow_unsafe_pickle:
        if supports_use_safetensors and _is_safetensors_available():
            call_kwargs["use_safetensors"] = True
            return model_cls.from_pretrained(validated_source, **call_kwargs)
        raise UnsafeDeserializationError(
            f"Safe loading of Hub model {validated_source!r} requires a transformers version supporting "
            "'use_safetensors=True' and the 'safetensors' package. Install 'safetensors' with a compatible "
            "transformers version, load a local safetensors directory, or pass --allow_unsafe_pickle_loading "
            "only for trusted models."
        )

    logger.warning(
        "Loading Hugging Face Hub model %s with pickle fallback enabled (--allow_unsafe_pickle_loading).",
        validated_source,
    )
    return model_cls.from_pretrained(validated_source, **call_kwargs)


def validate_checkpoint_dir(
    checkpoint_dir: str,
    expected_parent_dir: Optional[str] = None,
    allow_unsafe_pickle: bool = False,
) -> str:
    """Validate a training checkpoint directory before resuming training.

    Verifies directory containment, rejects symlinks and ``auto_map`` configs,
    and blocks pickle-based checkpoint artifacts unless ``allow_unsafe_pickle``
    is explicitly enabled (in which case every pickle artifact is still
    statically scanned against ``SAFE_PICKLE_GLOBALS``).
    """
    if not isinstance(checkpoint_dir, str) or not checkpoint_dir.strip():
        raise UnsafeDeserializationError("Checkpoint directory path must be a non-empty string.")
    if "\x00" in checkpoint_dir or _URL_SCHEME_RE.match(checkpoint_dir.strip()):
        raise UnsafeDeserializationError(f"Invalid checkpoint directory path: {checkpoint_dir!r}")

    expanded = os.path.expanduser(checkpoint_dir.strip())
    if os.path.islink(expanded):
        raise UnsafeDeserializationError(
            f"Checkpoint directory must not be a symlink: {checkpoint_dir!r}"
        )
    if not os.path.isdir(expanded):
        raise UnsafeDeserializationError(
            f"Checkpoint path does not exist or is not a directory: {checkpoint_dir!r}"
        )

    real_ckpt = os.path.realpath(expanded)
    if expected_parent_dir is not None:
        real_parent = os.path.realpath(os.path.expanduser(expected_parent_dir))
        if not _is_within_dir(real_ckpt, real_parent) or real_ckpt == real_parent:
            raise UnsafeDeserializationError(
                f"Checkpoint directory {checkpoint_dir!r} escapes expected output directory {expected_parent_dir!r}."
            )

    _validate_local_dir_symlinks(real_ckpt, forbid_all_symlinks=True)

    cfg_path = os.path.join(real_ckpt, "config.json")
    if os.path.isfile(cfg_path):
        _load_and_validate_json_file(cfg_path)

    sf_index_path = os.path.join(real_ckpt, _SAFETENSORS_INDEX_FILE)
    if os.path.isfile(sf_index_path):
        _validate_weight_index_file(sf_index_path, real_ckpt, _SAFETENSORS_EXTENSION)

    pt_index_path = os.path.join(real_ckpt, _PYTORCH_INDEX_FILE)
    if os.path.isfile(pt_index_path):
        _validate_weight_index_file(pt_index_path, real_ckpt, ".bin")

    pickle_files: List[str] = []
    for current_root, _, files in os.walk(real_ckpt, followlinks=False):
        for name in sorted(files):
            lower = name.lower()
            if lower in _IGNORED_CHECKPOINT_BIN_FILES:
                continue
            _, ext = os.path.splitext(lower)
            if ext in _PICKLE_EXTENSIONS:
                pickle_files.append(os.path.join(current_root, name))

    if pickle_files:
        if not allow_unsafe_pickle:
            names = ", ".join(os.path.relpath(p, real_ckpt) for p in pickle_files)
            raise UnsafeDeserializationError(
                f"Checkpoint directory {real_ckpt!r} contains pickle-serialized files ({names}). "
                "Automatic deserialization of pickle checkpoints is disabled by default to prevent "
                "untrusted deserialization (CWE-502). Pass --allow_unsafe_pickle_loading only if you "
                "trust this checkpoint directory, or pass --overwrite_output_dir to start fresh."
            )
        logger.warning(
            "Resuming from trusted checkpoint %s with pickle files after static pickle validation.",
            real_ckpt,
        )
        for pkl_file in pickle_files:
            validate_pickle_file(pkl_file)

    return real_ckpt


def find_last_checkpoint_safely(
    output_dir: str,
    allow_unsafe_pickle: bool = False,
) -> Optional[str]:
    """Safely discover and validate the latest ``checkpoint-<step>`` under ``output_dir``."""
    if not isinstance(output_dir, str) or not output_dir.strip() or "\x00" in output_dir:
        raise UnsafeDeserializationError(f"Invalid output directory: {output_dir!r}")

    expanded_output = os.path.expanduser(output_dir.strip())
    if not os.path.isdir(expanded_output):
        return None

    real_output_dir = os.path.realpath(expanded_output)
    candidates: List[Tuple[int, str]] = []

    for entry in os.listdir(real_output_dir):
        match = _CHECKPOINT_DIR_RE.match(entry)
        if match is None:
            continue
        candidate_path = os.path.join(real_output_dir, entry)
        if os.path.islink(candidate_path):
            raise UnsafeDeserializationError(
                f"Symlinked checkpoint directory is disallowed: {candidate_path!r}"
            )
        if os.path.isdir(candidate_path):
            candidates.append((int(match.group(1)), candidate_path))

    if not candidates:
        return None

    _, latest_path = max(candidates, key=lambda item: item[0])
    return validate_checkpoint_dir(
        latest_path,
        expected_parent_dir=real_output_dir,
        allow_unsafe_pickle=allow_unsafe_pickle,
    )


def resolve_safe_resume_checkpoint(
    output_dir: str,
    resume_from_checkpoint: Optional[Union[str, bool]],
    last_checkpoint: Optional[str],
    allow_unsafe_pickle: bool = False,
) -> Optional[str]:
    """Resolve and validate the checkpoint passed to ``Trainer.train(resume_from_checkpoint=...)``."""
    if resume_from_checkpoint is not None:
        if isinstance(resume_from_checkpoint, bool):
            if resume_from_checkpoint:
                return find_last_checkpoint_safely(output_dir, allow_unsafe_pickle=allow_unsafe_pickle)
            return None
        if isinstance(resume_from_checkpoint, str):
            lowered = resume_from_checkpoint.strip().lower()
            if lowered == "true":
                return find_last_checkpoint_safely(output_dir, allow_unsafe_pickle=allow_unsafe_pickle)
            if lowered == "false":
                return None
            return validate_checkpoint_dir(
                resume_from_checkpoint,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        raise UnsafeDeserializationError(
            f"Unsupported resume_from_checkpoint value: {resume_from_checkpoint!r}"
        )

    if last_checkpoint is not None:
        return validate_checkpoint_dir(
            last_checkpoint,
            expected_parent_dir=output_dir,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    return None
