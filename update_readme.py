#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote


START_MARKER = "<!-- BOOKS_TABLE_START -->"
END_MARKER = "<!-- BOOKS_TABLE_END -->"
PLY_FILENAME_RE = re.compile(r"^(\d+)-(\d+)plies_.+\.utttn$", re.IGNORECASE)


def parse_ply_range(filename: str) -> Optional[tuple[int, int]]:
    match = PLY_FILENAME_RE.match(Path(filename).name)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def load_books(json_path: Path) -> Dict[str, Dict[str, Any]]:
    if not json_path.is_file():
        return {}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("books"), list):
            return {
                str(e["book"]): e
                for e in data["books"]
                if isinstance(e, dict) and "book" in e
            }
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    return {}


def _run_git(args: list[str], cwd: Path) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        out = res.stdout.strip()
        return out or None
    except Exception:
        return None


def _normalize_repo_url(raw: str, server_url: str = "https://github.com") -> Optional[str]:
    text = raw.strip().rstrip("/")
    if not text:
        return None
    if text.endswith(".git"):
        text = text[:-4]
    ssh_match = re.match(r"^git@([^:]+):(.+)$", text)
    if ssh_match:
        host, path = ssh_match.groups()
        return f"https://{host}/{path.lstrip('/')}"
    ssh_scheme = re.match(r"^ssh://(?:[^@]+@)?([^/]+)/(.+)$", text)
    if ssh_scheme:
        host, path = ssh_scheme.groups()
        return f"https://{host}/{path.lstrip('/')}"
    http_match = re.match(r"^(https?://)(?:[^@/]+@)?(.+)$", text)
    if http_match:
        scheme, rest = http_match.groups()
        return f"{scheme}{rest}"
    if "/" in text and " " not in text:
        return f"{server_url.rstrip('/')}/{text.lstrip('/')}"
    return None


def detect_repo_root(start_dir: Path) -> Path:
    top = _run_git(["rev-parse", "--show-toplevel"], start_dir)
    if top:
        return Path(top)
    return start_dir


def detect_github_repo_url(repo_root: Path, repo_override: Optional[str]) -> Optional[str]:
    server_url = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    if repo_override:
        return _normalize_repo_url(repo_override, server_url)
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if gh_repo:
        return f"{server_url}/{gh_repo}"
    origin = _run_git(["config", "--get", "remote.origin.url"], repo_root)
    if origin:
        return _normalize_repo_url(origin, server_url)
    return None


def detect_branch(repo_root: Path, branch_override: Optional[str]) -> str:
    if branch_override:
        return branch_override.strip()
    env_ref = os.environ.get("GITHUB_REF_NAME", "").strip()
    if env_ref:
        return env_ref
    head = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    if head and head != "HEAD":
        return head
    return "main"


def find_book_paths(root: Path) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    if not root.is_dir():
        return paths
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.endswith(".utttn") and fname not in paths:
                rel = (Path(dirpath) / fname).relative_to(root).as_posix()
                paths[fname] = rel
    return paths


def render_table(
    books: Dict[str, Dict[str, Any]],
    book_paths: Optional[Dict[str, str]] = None,
    repo_url: Optional[str] = None,
    branch: str = "main",
) -> str:
    lines = [
        "| book | total | x | o | min_depth | max_depth |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    encoded_branch = quote(branch, safe="/")
    for book_name in sorted(books.keys(), key=str.lower):
        entry = books[book_name]
        total = int(entry.get("total", 0))
        x_cnt = int(entry.get("x", 0))
        o_cnt = int(entry.get("o", 0))
        rel_path = book_paths.get(book_name) if book_paths else None
        ply_range = parse_ply_range(rel_path or book_name)
        if ply_range is not None:
            min_d, max_d = ply_range
        else:
            min_d = int(entry.get("min_depth", 0))
            max_d = int(entry.get("max_depth", 0))
        if rel_path:
            encoded_path = quote(rel_path, safe="/")
            if repo_url:
                url = f"{repo_url.rstrip('/')}/blob/{encoded_branch}/{encoded_path}"
            else:
                url = encoded_path
            book_cell = f"[`{book_name}`]({url})"
        else:
            book_cell = f"`{book_name}`"
        lines.append(f"| {book_cell} | {total} | {x_cnt} | {o_cnt} | {min_d} | {max_d} |")
    return "\n".join(lines)


def update_readme(readme_path: Path, table_md: str) -> None:
    block = f"{START_MARKER}\n{table_md}\n{END_MARKER}\n"
    if not readme_path.is_file():
        readme_path.write_text(block, encoding="utf-8")
        return

    content = readme_path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        end_pos = end_idx + len(END_MARKER)
        if end_pos < len(content) and content[end_pos] == "\n":
            end_pos += 1
        updated = content[:start_idx] + block + content[end_pos:]
    else:
        trimmed = content.rstrip()
        if trimmed:
            updated = trimmed + "\n\n" + block
        else:
            updated = block

    readme_path.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Update README.md book table from books.json.")
    parser.add_argument("--json", dest="json_file", default="books.json", help="Path to books.json.")
    parser.add_argument("--readme", dest="readme_file", default="README.md", help="Path to README.md.")
    parser.add_argument("--repo", default=None, help="GitHub repo (owner/name or URL). Auto-detected from GitHub Actions or git remote.")
    parser.add_argument("--branch", default=None, help="Git branch for GitHub blob links. Auto-detected from GitHub Actions or git HEAD.")
    args = parser.parse_args()

    readme_path = Path(args.readme_file)
    repo_root = detect_repo_root(readme_path.resolve().parent)
    repo_url = detect_github_repo_url(repo_root, args.repo)
    branch = detect_branch(repo_root, args.branch)
    books = load_books(Path(args.json_file))
    book_paths = find_book_paths(repo_root)
    table_md = render_table(books, book_paths, repo_url=repo_url, branch=branch)
    update_readme(readme_path, table_md)
    print(f"Updated {args.readme_file} with {len(books)} book(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())