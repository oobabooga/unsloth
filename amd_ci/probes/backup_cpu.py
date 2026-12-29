import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).parent))
import pytest_probe

paths = json.loads(os.environ["AMD_CI_STATE_CHECKOUTS"])
work = Path(sys.argv[sys.argv.index("--checkout") + 1]) / "studio/backend"
head = Path(paths["head"]) / "studio/backend"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                str(head / "requirements/studio.txt"), "python-multipart", "psutil"], check=True)
os.environ["UNSLOTH_STUDIO_DOCUMENTS_HOME"] = str(work / "temporary-documents")
test = "tests/test_chat_files_27807.py"
dest = work / test
assert not dest.exists()
shutil.copyfile(head / "tests/test_backup_restore.py", dest)
sys.argv.extend(["--tests", test])
raise SystemExit(pytest_probe.main())
