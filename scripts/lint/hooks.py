from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from boundary.doc import MAP
from boundary.guide import GUIDE, RK_GUIDE
from checks import CHECKS
from files import CXX_SUFFIXES, PROJECT, covered, is_regular, merge_base, read_text, repo_name, simulate_edit
from run import check_edit, check_since, has_findings, render_change

GENERATED = {
    MAP: f"{MAP} is written by python3 scripts/lint doc --write from scripts/lint/boundary/rules.py, doc.py and symbols.py: change those and run it.",
    **{file: f"{file} is written by python3 scripts/lint doc --write from the rows of scripts/lint/boundary/guide.py, TestCarpetXAPI/param.ccl and TestCarpetXAPI/test/errors: change those and run it." for file in (GUIDE, RK_GUIDE)},
}


def emit(out, message: dict) -> None:
    out.write(json.dumps(message) + "\n")


def skipped(out, e: Exception) -> int:
    emit(out, {"systemMessage": f"lint check skipped: {type(e).__name__}: {e}"})
    return 0


PATCH_FILE = re.compile(r"\*\*\* (Add File|Update File|Delete File|Move to): (.+)")
PATCH_LANDED = "The patch is applied. Fix what the branch now has with another patch."


def patch_files(payload: dict) -> list[str]:
    cwd = payload.get("cwd") or os.getcwd()
    updating = False
    paths = []
    for line in payload["tool_input"]["command"].split("\n"):
        header = line.rstrip() if updating else line.strip()
        if match := PATCH_FILE.fullmatch(header):
            kind, path = match.groups()
            updating = kind in ("Update File", "Move to")
            paths.append(os.path.join(cwd, path))
    return paths


def clang_format(paths: list[str]) -> None:
    subprocess.run(["clang-format", "-i", "--", *paths], check=True)


def hook_edit(raw, out=None, root: str = PROJECT) -> int:
    out = out or sys.stdout
    try:
        payload = json.loads(raw)
        tool_name = payload["tool_name"]
        if tool_name == "apply_patch":
            for path in patch_files(payload):
                name = repo_name(path, root)
                if name in GENERATED:
                    return deny(out, GENERATED[name])
            return 0
        tool_input = payload["tool_input"]
        path = os.path.join(payload.get("cwd") or os.getcwd(), tool_input["file_path"])
        name = repo_name(path, root)
        if name in GENERATED:
            return deny(out, GENERATED[name])
        lang = covered(name, root) if name is not None else None
        if lang is None:
            return 0
        before = read_text(path) if os.path.isfile(path) else None
        after = simulate_edit(tool_name, tool_input, before)
        if after is None:
            return 0
        found = check_edit(root, name, before or "", after, lang, CHECKS())
        if not has_findings(found):
            return 0
        reason = render_change(found, edit=True)
    except Exception as e:
        return skipped(out, e)
    return deny(out, reason)


def branch_reason(root: str) -> str | None:
    found = check_since(root, merge_base(root), CHECKS())
    return render_change(found) if has_findings(found) else None


def hook_patch(raw, out=None, root: str = PROJECT) -> int:
    out = out or sys.stdout
    message = {}
    try:
        payload = json.loads(raw)
        files = [path for path in patch_files(payload) if is_regular(path) and repo_name(path, root)]
        cxx = [path for path in files if Path(path).suffix in CXX_SUFFIXES]
        if cxx:
            try:
                clang_format(cxx)
            except Exception as e:
                message["systemMessage"] = f"clang-format failed: {e}"
        reason = branch_reason(root)
        if reason is not None:
            message.update(decision="block", reason=PATCH_LANDED + "\n\n" + reason)
    except Exception as e:
        return skipped(out, e)
    if message:
        emit(out, message)
    return 0


def deny(out, reason: str) -> int:
    emit(
        out,
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        },
    )
    return 0


def hook_stop(raw, out=None, root: str = PROJECT) -> int:
    out = out or sys.stdout
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("the hook payload is not a JSON object")
        if payload.get("stop_hook_active"):
            return 0
        reason = branch_reason(root)
        if reason is None:
            return 0
    except Exception as e:
        return skipped(out, e)
    emit(out, {"decision": "block", "reason": reason})
    return 0
