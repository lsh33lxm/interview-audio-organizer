"""Optional, explicit download of the CTranslate2 model. No audio or credentials are used."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
SOURCES = {"hf": "https://huggingface.co", "cn": "https://hf-mirror.com"}
DEFAULT_DIR = Path.home() / ".cache" / "interview-audio-organizer" / REVISION
SHA256 = {
    "config.json": "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "tokenizer.json": "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
    "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
    "model.bin": "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"
}


def valid(path):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == SHA256[path.name.removesuffix(".part")]


def download(host, path):
    url = f"{host}/Systran/faster-whisper-large-v3/resolve/{REVISION}/{path.name}"
    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.exists() and valid(tmp):
        tmp.replace(path)
        return
    start = tmp.stat().st_size if tmp.exists() else 0
    req = Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urlopen(req, timeout=90) as res:
        append = res.status == 206
        if append and not res.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError("Unexpected range response")
        with tmp.open("ab" if append else "wb") as dst:
            limit = dst.tell() + 128 * 1024**2
            while block := res.read(1024**2):
                dst.write(block)
                if dst.tell() >= limit:
                    print(f"  {dst.tell() // 1024**2} MiB", flush=True)
                    limit += 128 * 1024**2
    if not valid(tmp):
        raise ValueError(f"{path.name} SHA-256 mismatch. Check the source and .part file.")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Check or explicitly download Whisper large-v3.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--download", choices=SOURCES, help="hf = Hugging Face, cn = third-party mirror")
    args = parser.parse_args()
    if args.download:
        args.dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(SHA256, 1):
        dest = args.dir / name
        print(f"[{i}/{len(SHA256)}] {name}", flush=True)
        if valid(dest):
            continue
        if dest.exists():
            raise SystemExit(f"SHA-256 mismatch, refusing to overwrite {dest}")
        if not args.download:
            raise SystemExit(f"Missing {dest}. Use --download hf or --download cn.")
        try:
            download(SOURCES[args.download], dest)
        except (URLError, OSError, ValueError) as exc:
            raise SystemExit(f"{name}: {type(exc).__name__}. Check network, disk and .part file. "
                             "Retry to resume or choose a fresh --dir.") from None
    print(f"Verified SHA-256: {args.dir}")


if __name__ == "__main__":
    main()
