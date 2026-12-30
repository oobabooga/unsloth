# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gives back the RAM that PyTorch keeps after an unload."""

from __future__ import annotations

import os
import sys
from typing import Any

ENV = "UNSLOTH_RETURN_FREED_RAM"
# All the address space of a Windows program. mimalloc refuses 1 << 48 and more without collecting, and waits 2 s at 1 << 45.
_IMPOSSIBLE_BYTES = 1 << 47


def return_freed_memory(logger: Any = None) -> bool:
    """Call after an unload, never per render: the next load has to ask Windows for its RAM again.

    PyTorch for Windows allocates CPU memory with mimalloc, which keeps what was freed: 2.2.3 to 2.2.6 (PyTorch 2.8 to
    2.12) for good, because they compare a deadline the wrong way round, others until more is freed. No collect call is
    exported, but mimalloc collects before it refuses a request. Blocks of a thread that still runs stay with it.
    """
    torch = sys.modules.get("torch")
    if torch is None or sys.platform != "win32":
        return False
    if (os.environ.get(ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        torch.empty(_IMPOSSIBLE_BYTES, dtype = torch.uint8, device = "cpu")
    except RuntimeError:
        return True
    except Exception as exc:  # noqa: BLE001 - an unload never fails on it
        if logger is not None:
            logger.debug("freed host memory was not returned: %r", exc)
    return False
