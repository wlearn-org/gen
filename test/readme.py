"""Execute every JS/Python README block in installed-consumer environments."""

import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
count = 0
for path in [root / "README.md", root / "js/README.md", root / "py/README.md"]:
    for language, source in re.findall(
        r"```(js|python)\n(.*?)\n```", path.read_text(), re.S
    ):
        command = (
            [sys.executable, "-c", source]
            if language == "python"
            else [os.environ.get("NODE", "node"), "-e", source]
        )
        subprocess.run(command, check=True)
        count += 1
print(f"{count} README code blocks passed")
