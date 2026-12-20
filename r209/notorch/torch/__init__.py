# SPDX-License-Identifier: AGPL-3.0-only
# o1 r159 row 209: chat-only install emulation. On PYTHONPATH ahead of the venv, so this process and every Python child
# that inherits PYTHONPATH fail "import torch" the way an install without torch does.
raise ModuleNotFoundError("No module named 'torch' (hidden by o1 r159 row 209 notorch)", name="torch")
