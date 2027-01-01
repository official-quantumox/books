#!/usr/bin/env python3
import argparse
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_JSON = "books.json"
PLY_FILENAME_RE = re.compile(r"^(\d+)-(\d+)plies_.+\.utttn$", re.IGNORECASE)

_B3_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_B3_MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1 << 0
_B3_CHUNK_END = 1 << 1
_B3_PARENT = 1 << 2
_B3_ROOT = 1 << 3
_B3_MASK32 = 0xFFFFFFFF


def parse_ply_range(filename: str) -> Optional[Tuple[int, int]]:
    """Extract (min_ply, max_ply) from '<min>-<max>plies_...utttn' filenames."""
    match = PLY_FILENAME_RE.match(Path(filename).name)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _B3_MASK32)) & _B3_MASK32


def _b3_g(state: List[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _B3_MASK32
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _B3_MASK32
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _B3_MASK32
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _B3_MASK32
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _b3_compress(cv: List[int], block_words: List[int], counter: int, block_len: int, flags: int) -> List[int]:
    state = [
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & _B3_MASK32,
        (counter >> 32) & _B3_MASK32,
        block_len & _B3_MASK32,
        flags & _B3_MASK32,
    ]
    m = list(block_words)
    for r in range(7):
        _b3_g(state, 0, 4, 8, 12, m[0], m[1])
        _b3_g(state, 1, 5, 9, 13, m[2], m[3])
        _b3_g(state, 2, 6, 10, 14, m[4], m[5])
        _b3_g(state, 3, 7, 11, 15, m[6], m[7])
        _b3_g(state, 0, 5, 10, 15, m[8], m[9])
        _b3_g(state, 1, 6, 11, 12, m[10], m[11])
        _b3_g(state, 2, 7, 8, 13, m[12], m[13])
        _b3_g(state, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _B3_MSG_PERM]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def _b3_words(block: bytes) -> List[int]:
    if len(block) < 64:
        block = block + b"\x00" * (64 - len(block))
    return list(struct.unpack("<16I", block))


def _b3_chunk_output(chunk: bytes, chunk_counter: int) -> Tuple[List[int], List[int], int, int, int]:
    cv = list(_B3_IV)
    if not chunk:
        return cv, [0] * 16, chunk_counter, 0, _B3_CHUNK_START | _B3_CHUNK_END
    offset = 0
    n = len(chunk)
    blocks_compressed = 0
    while n - offset > 64:
        block = chunk[offset:offset + 64]
        flags = _B3_CHUNK_START if blocks_compressed == 0 else 0
        out = _b3_compress(cv, _b3_words(block), chunk_counter, 64, flags)
        cv = out[:8]
        offset += 64
        blocks_compressed += 1
    last_block = chunk[offset:]
    flags = _B3_CHUNK_END | (_B3_CHUNK_START if blocks_compressed == 0 else 0)
    return cv, _b3_words(last_block), chunk_counter, len(last_block), flags


def _b3_parent_output(left_cv: List[int], right_cv: List[int]) -> Tuple[List[int], List[int], int, int, int]:
    return list(_B3_IV), left_cv + right_cv, 0, 64, _B3_PARENT


def _blake3_pure_python_bytes(data: bytes) -> str:
    cv_stack: List[List[int]] = []
    chunk_counter = 0
    pos = 0
    n = len(data)
    if n <= 1024:
        cv, bw, ctr, blen, fl = _b3_chunk_output(data, 0)
        words = _b3_compress(cv, bw, ctr, blen, fl | _B3_ROOT)[:8]
        return struct.pack("<8I", *words).hex()
    while n - pos > 1024:
        chunk = data[pos:pos + 1024]
        cv, bw, ctr, blen, fl = _b3_chunk_output(chunk, chunk_counter)
        new_cv = _b3_compress(cv, bw, ctr, blen, fl)[:8]
        chunk_counter += 1
        total_chunks = chunk_counter
        while (total_chunks & 1) == 0:
            left_cv = cv_stack.pop()
            p_cv, p_bw, p_ctr, p_blen, p_fl = _b3_parent_output(left_cv, new_cv)
            new_cv = _b3_compress(p_cv, p_bw, p_ctr, p_blen, p_fl)[:8]
            total_chunks >>= 1
        cv_stack.append(new_cv)
        pos += 1024
    last_chunk = data[pos:]
    cv, bw, ctr, blen, fl = _b3_chunk_output(last_chunk, chunk_counter)
    cur_cv = _b3_compress(cv, bw, ctr, blen, fl)[:8]
    while len(cv_stack) > 1:
        left_cv = cv_stack.pop()
        p_cv, p_bw, p_ctr, p_blen, p_fl = _b3_parent_output(left_cv, cur_cv)
        cur_cv = _b3_compress(p_cv, p_bw, p_ctr, p_blen, p_fl)[:8]
    left_cv = cv_stack.pop()
    p_cv, p_bw, p_ctr, p_blen, p_fl = _b3_parent_output(left_cv, cur_cv)
    words = _b3_compress(p_cv, p_bw, p_ctr, p_blen, p_fl | _B3_ROOT)[:8]
    return struct.pack("<8I", *words).hex()


def compute_blake3(path: Path) -> str:
    try:
        import blake3  # type: ignore

        hasher = blake3.blake3()
        with path.open("rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                hasher.update(buf)
        return hasher.hexdigest()
    except ImportError:
        pass

    b3sum = shutil.which("b3sum")
    if b3sum:
        try:
            res = subprocess.run(
                [b3sum, "--no-names", str(path)],
                capture_output=True,
                text=True,
                check=True,
            )
            digest = res.stdout.strip().split()[0]
            if len(digest) == 64:
                return digest
        except Exception:
            pass

    return _blake3_pure_python_bytes(path.read_bytes())


def parse_utttn_line(line: str) -> Optional[Tuple[str, int, int]]:
    """
    Parse a 2D or multi-dimensional UTTTN line.
    Format: <board_state> <active_player> <target_miniboard> <fullmove_number> [optional trailing data]
    """
    text = line.lstrip("\ufeff").strip()
    if not text or text.startswith("#"):
        return None
    parts = text.split()
    if len(parts) < 4:
        return None
    board, side_raw, _target, fullmove_str = parts[0], parts[1].lower(), parts[2], parts[3]
    if side_raw not in ("x", "o", "x*", "o*"):
        return None
    side = side_raw[0]
    if "/" not in board:
        return None
    try:
        fullmove = int(fullmove_str)
    except ValueError:
        return None
    stones = sum(1 for ch in board if ch in ("X", "O", "x", "o"))
    return side, stones, fullmove


def parse_depth_from_text(raw: str) -> Optional[Tuple[int, int]]:
    text = raw.strip()
    if not text:
        return None

    if "datagen" in text or "--" in text:
        try:
            tokens = shlex.split(text)
        except ValueError:
            tokens = text.split()
        min_fm: Optional[int] = None
        max_fm: Optional[int] = None
        rand_min: Optional[int] = None
        rand_max: Optional[int] = None
        for i, tok in enumerate(tokens):
            if tok == "--min-fullmove" and i + 1 < len(tokens):
                try:
                    min_fm = int(tokens[i + 1])
                except ValueError:
                    pass
            elif tok == "--max-fullmove" and i + 1 < len(tokens):
                try:
                    max_fm = int(tokens[i + 1])
                except ValueError:
                    pass
            elif tok == "--random-plies" and i + 1 < len(tokens):
                m = re.fullmatch(r"(\d+)(?:-(\d+))?", tokens[i + 1])
                if m:
                    lo = int(m.group(1))
                    hi = int(m.group(2)) if m.group(2) is not None else lo
                    rand_min, rand_max = min(lo, hi), max(lo, hi)
        if min_fm is not None or max_fm is not None:
            lo = min_fm if min_fm is not None else (max_fm if max_fm is not None else 0)
            hi = max_fm if max_fm is not None else lo
            return min(lo, hi), max(lo, hi)
        if rand_min is not None and rand_max is not None:
            return rand_min, rand_max
        return None

    m = re.fullmatch(r"(\d+)\s*(?:[-:, ]+\s*(\d+))?", text)
    if m:
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        return min(lo, hi), max(lo, hi)
    return None


def prompt_for_depths(book_name: str) -> Tuple[Optional[int], Optional[int]]:
    if not sys.stdin.isatty():
        return None, None
    print(
        f"Could not auto-detect depth for '{book_name}'.\n"
        "Enter min and max depth (e.g. '6 12', '6-12', a single number, or paste the datagen command):"
    )
    first = input("> ").strip()
    parsed = parse_depth_from_text(first)
    if parsed is not None:
        if re.fullmatch(r"\d+", first):
            second = input("Enter max_depth (or press Enter to use the same value): ").strip()
            if second:
                p2 = parse_depth_from_text(second)
                if p2 is not None:
                    return min(parsed[0], p2[0]), max(parsed[0], p2[1])
        return parsed
    return None, None


def analyze_book(
    path: Path,
    depth_unit: str = "plies",
    command_override: Optional[str] = None,
    min_override: Optional[int] = None,
    max_override: Optional[int] = None,
    interactive: bool = True,
) -> Dict[str, Any]:
    total = 0
    x_count = 0
    o_count = 0
    min_d: Optional[int] = None
    max_d: Optional[int] = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parsed = parse_utttn_line(line)
            if parsed is None:
                continue
            side, stones, fullmove = parsed
            total += 1
            if side == "x":
                x_count += 1
            else:
                o_count += 1
            d = fullmove if depth_unit == "fullmove" else stones
            if min_d is None or d < min_d:
                min_d = d
            if max_d is None or d > max_d:
                max_d = d

    ply_range = parse_ply_range(path.name)
    if ply_range is not None:
        min_d, max_d = ply_range

    if command_override:
        cmd_depths = parse_depth_from_text(command_override)
        if cmd_depths is not None:
            min_d, max_d = cmd_depths

    if min_override is not None:
        min_d = min_override
    if max_override is not None:
        max_d = max_override

    if (min_d is None or max_d is None) and interactive:
        p_min, p_max = prompt_for_depths(path.name)
        if min_d is None:
            min_d = p_min
        if max_d is None:
            max_d = p_max

    return {
        "total": total,
        "x": x_count,
        "o": o_count,
        "min_depth": min_d if min_d is not None else 0,
        "max_depth": max_d if max_d is not None else 0,
        "blake3": "bID:" + compute_blake3(path),
    }


def git_changed_utttn_files(repo_root: Path) -> Tuple[List[Path], List[Path]]:
    added_or_modified: List[Path] = []
    deleted: List[Path] = []
    try:
        res = subprocess.run(
            ["git", "diff-tree", "-m", "--no-commit-id", "--name-status", "-r", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        for line in res.stdout.splitlines():
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            status = parts[0]
            if status.startswith("R") and len(parts) >= 3:
                old_rel, new_rel = parts[1], parts[2]
                if old_rel.endswith(".utttn"):
                    deleted.append(repo_root / old_rel)
                if new_rel.endswith(".utttn"):
                    p = repo_root / new_rel
                    if p.is_file():
                        added_or_modified.append(p)
                continue
            rel_path = parts[-1]
            if not rel_path.endswith(".utttn"):
                continue
            p = repo_root / rel_path
            if status.startswith("D"):
                deleted.append(p)
            elif p.is_file():
                added_or_modified.append(p)
    except Exception:
        return [], []
    return added_or_modified, deleted


def discover_all_utttn_files(repo_root: Path) -> List[Path]:
    found: List[Path] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fname in sorted(files):
            if fname.endswith(".utttn"):
                found.append(Path(root) / fname)
    found.sort(key=lambda p: p.name.lower())
    return found


def load_existing_json(json_path: Path) -> Dict[str, Dict[str, Any]]:
    if not json_path.is_file():
        return {}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if isinstance(data.get("books"), list):
                out: Dict[str, Dict[str, Any]] = {}
                for entry in data["books"]:
                    if isinstance(entry, dict) and "book" in entry:
                        name = str(entry["book"])
                        out[name] = {
                            "total": int(entry.get("total", 0)),
                            "x": int(entry.get("x", 0)),
                            "o": int(entry.get("o", 0)),
                            "min_depth": int(entry.get("min_depth", 0)),
                            "max_depth": int(entry.get("max_depth", 0)),
                            "blake3": str(entry.get("blake3", "")),
                        }
                return out
            return {
                str(k): v
                for k, v in data.items()
                if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Update books.json from .utttn opening book files.")
    parser.add_argument("files", nargs="*", help="Specific .utttn files or folders to scan.")
    parser.add_argument("--json", dest="json_file", default=DEFAULT_JSON, help="Path to books.json.")
    parser.add_argument("--from-git", action="store_true", help="Detect added/modified/deleted .utttn files from HEAD commit.")
    parser.add_argument("--all", dest="scan_all", action="store_true", help="Scan all .utttn files in the repository.")
    parser.add_argument("--depth-unit", choices=("plies", "fullmove"), default="plies", help="Auto-detected depth unit (default: plies).")
    parser.add_argument("--command", default=None, help="Optional datagen command or depth range to override min/max depth.")
    parser.add_argument("--min-depth", type=int, default=None, help="Explicit min_depth override.")
    parser.add_argument("--max-depth", type=int, default=None, help="Explicit max_depth override.")
    parser.add_argument("--non-interactive", action="store_true", help="Never prompt stdin when depth cannot be auto-detected.")
    args = parser.parse_args()

    repo_root = Path.cwd()
    json_path = Path(args.json_file)
    books_map = load_existing_json(json_path)

    all_present_files = discover_all_utttn_files(repo_root)
    all_present_names = {p.name for p in all_present_files}
    targets: List[Path] = []
    deleted_paths: List[Path] = []

    if args.files:
        for raw in args.files:
            p = Path(raw)
            if p.is_dir():
                targets.extend(sorted(p.rglob("*.utttn")))
            elif p.is_file():
                targets.append(p)
    elif args.from_git and not args.scan_all and json_path.is_file():
        targets, deleted_paths = git_changed_utttn_files(repo_root)
        if not targets and not deleted_paths:
            targets = list(all_present_files)
        else:
            target_names = {p.name for p in targets}
            for p in all_present_files:
                entry = books_map.get(p.name)
                if p.name not in target_names and (entry is None or int(entry.get("total", 0)) == 0):
                    targets.append(p)
    else:
        targets = list(all_present_files)

    for dp in deleted_paths:
        books_map.pop(dp.name, None)

    if not args.files:
        for name in list(books_map.keys()):
            if name not in all_present_names:
                books_map.pop(name, None)

    for fp in targets:
        if not fp.is_file():
            continue
        books_map[fp.name] = analyze_book(
            fp,
            depth_unit=args.depth_unit,
            command_override=args.command,
            min_override=args.min_depth,
            max_override=args.max_depth,
            interactive=not args.non_interactive,
        )

    ordered = {k: books_map[k] for k in sorted(books_map.keys(), key=str.lower)}
    json_path.write_text(json.dumps(ordered, indent=4) + "\n", encoding="utf-8")
    print(f"Updated {json_path} with {len(ordered)} book(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())