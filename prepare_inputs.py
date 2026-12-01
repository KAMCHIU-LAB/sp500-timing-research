"""Import allow-listed frozen input files from a local inception-study directory."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
LEGACY = Path("reference/legacy_inputs")


def file_hashes(manifest):
    return [line.split(maxsplit=1) for line in (ROOT / manifest).read_text().splitlines()]


def stage(source):
    files = {
        Path(path): digest
        for name in ("input_hashes.txt", "monthly_credit_freeze.sha256")
        for digest, path in file_hashes(name)
        if Path(path).parts[0] == "raw"
        or Path(path).parent.as_posix() in ("reference/inputs", "reference/inputs_external", LEGACY.as_posix())
    }
    inputs = {
        path: (source / path).read_bytes()
        for path in files
        if path.parent != LEGACY
    }
    previous = [path for path in files if path.parent == LEGACY]
    if (source / LEGACY).is_dir():
        inputs.update({path: (source / path).read_bytes() for path in previous})
    else:
        with ZipFile(source / "reference" / "original.zip") as archive:
            inputs.update({path: archive.read("inputs/" + path.name) for path in previous})
    for path, content in inputs.items():
        if sha256(content).hexdigest() != files[path]:
            raise ValueError(f"Source snapshot did not match the frozen hash for {path}")
        target = ROOT / path
        if target.exists() and sha256(target.read_bytes()).hexdigest() != files[path]:
            raise FileExistsError(f"Destination snapshot already exists with different content: {path}")
    for path, content in inputs.items():
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(content)
    return len(inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-study", type=Path, required=True)
    args = parser.parse_args()
    print(f"Verified {stage(args.from_study)} frozen inputs stored locally.")
