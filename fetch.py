"""Download only public data. Run once, then reuse the local snapshot."""

import json, time, subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def download(dest, url):
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "--compressed",
            "--fail",
            "-sSL",
            "--retry",
            "2",
            "--max-time",
            "300",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    if dest.suffix == ".json":
        assert json.loads(tmp.read_bytes())["status"] == "OK"
    tmp.replace(dest)
    time.sleep(3)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    download(DATA / "ml.zip", "https://files.grouplens.org/datasets/movielens/ml-1m.zip")
