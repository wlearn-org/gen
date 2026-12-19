"""Execute each guide's examples independently against the installed packages."""

import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
# ESM resolution starts at the consumer, even when CI runs from the checkout.
consumer = Path.cwd()
if package := os.environ.get("WLEARN_GEN_PACKAGE"):
    consumer = Path(package).absolute().parents[2]

count = 0
for path in [root / "README.md", root / "js/README.md", root / "py/README.md"]:
    text = path.read_text()
    examples = re.findall(r"```(js|python)\n(.*?)\n```", text, re.S)
    assert examples, path
    for language, source in examples:
        if language == "python":
            command = [sys.executable, "-c", source]
        else:
            command = [os.environ.get("NODE", "node")]
            if re.search(r"^import ", source, re.M):
                command.append("--input-type=module")
            command += ["-e", source]
        subprocess.run(command, cwd=consumer, check=True)
        count += 1
print(f"{count} README code blocks passed")
