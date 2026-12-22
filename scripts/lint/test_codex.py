from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import hooks
from files import PROJECT
from test_files import ISOLATED_GIT, git
from test_hooks import Branch, Project, copy_tool, write_files

PRIVATE = '#include "../../CarpetX/src/driver.hxx"\n'
CLEAN_A = "namespace Thorn {\nint a = 2;\n} // namespace Thorn\n"


def patch(cwd, body):
    return {
        "cwd": cwd,
        "tool_name": "apply_patch",
        "tool_input": {"command": f"*** Begin Patch\n{body}\n*** End Patch"},
    }


class CodexEdit(Project):
    def edit_patch(self, body, cwd=None):
        return self.run_hook(patch(cwd or self.root, body))

    def test_refuses_changes_to_generated_docs_including_moves(self):
        for name, reason in hooks.GENERATED.items():
            for body in (f"*** Delete File: {name}", f"*** Update File: {name}  \n@@\n+x",
                         f"*** Update File: other\n*** Move to: {name}  \n@@\n+x",
                         f"*** Add File: Thorn/src/n.cxx\n+int n;\n*** Update File: {name}\n*** Move to: other\n@@\n+x"):
                with self.subTest(body=body):
                    self.assertEqual(self.denied(self.edit_patch(body)), [reason])

    def test_refuses_generated_docs_in_crlf_patches(self):
        name, reason = next(iter(hooks.GENERATED.items()))
        payload = patch(self.root, f"*** Update File: notes\n*** Move to: {name}\n@@\n+x")
        payload["tool_input"]["command"] = payload["tool_input"]["command"].replace("\n", "\r\n")
        self.assertEqual(self.denied(self.run_hook(payload)), [reason])

    def test_recognizes_indented_headers_outside_updates(self):
        name, reason = next(iter(hooks.GENERATED.items()))
        for prefix in ("", "*** Add File: notes\n+x\n", "*** Delete File: notes\n"):
            with self.subTest(prefix=prefix):
                self.assertEqual(self.denied(self.edit_patch(f"{prefix}\t *** Delete File: {name}")), [reason])

    def test_finds_a_generated_doc_by_absolute_path_and_from_a_subdirectory(self):
        name, reason = next(iter(hooks.GENERATED.items()))
        body = f"*** Environment ID: local\n*** Update File: {self.path(name)}\n@@\n+x"
        self.assertEqual(self.denied(self.edit_patch(body)), [reason])
        body = f"*** Delete File: {os.path.basename(name)}"
        self.assertEqual(self.denied(self.edit_patch(body, self.path(os.path.dirname(name)))), [reason])

    def test_a_patch_line_that_names_a_generated_doc_is_not_a_header(self):
        name = next(iter(hooks.GENERATED))
        for move in ("", "*** Move to: other\n"):
            with self.subTest(move=move):
                body = f"*** Update File: notes\n{move}@@\n *** Update File: {name}\n+*** Delete File: {name}"
                self.assertEqual(self.edit_patch(body), "")

    def test_leaves_what_the_patch_writes_to_hook_patch(self):
        self.assertEqual(self.edit_patch("*** Add File: Thorn/src/new.cxx\n+int b; // why"), "")


class Patched(Branch):
    def setUp(self):
        super().setUp()
        self.on_dev({"Thorn/src/c.cxx": "// why c\nint c = 1;\n\nint d = 1;\n", "Thorn/src/e.cxx": "int e;\n"})

    def path(self, name):
        return os.path.join(self.root, name)

    def patched(self, body, files=None, formatter=None):
        write_files(self.root, files or {})
        out = io.StringIO()
        with mock.patch("hooks.clang_format", side_effect=formatter) as self.formatted:
            self.assertEqual(hooks.hook_patch(json.dumps(patch(self.root, body)), out, root=self.root), 0)
        return out.getvalue()

    def blocked(self, output):
        self.assertTrue(output, "the hook printed nothing")
        message = json.loads(output)
        self.assertEqual(message["decision"], "block")
        lines = message["reason"].split("\n")
        self.assertEqual(lines[:2], [hooks.PATCH_LANDED, ""])
        return lines[2:]


class CodexPatch(Patched):
    def test_reports_every_file_the_patch_left_a_finding_in(self):
        body = "*** Update File: Thorn/src/a.cxx\n*** Add File: Thorn/src/new.cxx\n*** Add File: Thorn/src/d.cxx"
        files = {"Thorn/src/a.cxx": CLEAN_A, "Thorn/src/new.cxx": "int b; // why\n", "Thorn/src/d.cxx": PRIVATE}
        lines = self.blocked(self.patched(body, files))
        self.assertEqual(lines[0], "Thorn/src/new.cxx:1   new       // why")
        self.assertIn("Thorn/src/d.cxx:1   include    " + PRIVATE.strip(), lines)
        self.assertEqual([line for line in lines if line.startswith("✗")],
                         ["✗ no-comments: 1 new comment line", "✗ boundary: 1 private include"])
        files.update({"Thorn/src/new.cxx": "int b;\n", "Thorn/src/d.cxx": "int d;\n"})
        self.assertEqual(self.patched(body, files), "")

    def test_code_touched_under_a_comment(self):
        body = "*** Update File: Thorn/src/c.cxx"
        lines = self.blocked(self.patched(body, {"Thorn/src/c.cxx": "// why c\nint c = 2;\n\nint d = 1;\n"}))
        self.assertEqual(lines[0], "Thorn/src/c.cxx:1   touched   // why c")
        self.assertEqual(self.patched(body, {"Thorn/src/c.cxx": "int c = 2;\n\nint d = 1;\n"}), "")

    def test_a_finding_the_patch_did_not_write_is_reported(self):
        self.append("Thorn/param.ccl", "# x\n")
        lines = self.blocked(self.patched("*** Update File: Thorn/src/a.cxx", {"Thorn/src/a.cxx": CLEAN_A}))
        self.assertEqual(lines[0], "Thorn/param.ccl:11   new       # x")

    def test_formats_the_c_files_the_patch_names_that_are_in_the_project(self):
        os.symlink(self.path("Thorn/src/a.cxx"), self.path("Thorn/src/link.cxx"))
        with tempfile.TemporaryDirectory() as other:
            outside = os.path.join(other, "external.cxx")
            write_files(other, {"external.cxx": "int n;\n"})
            body = "\n".join([
                "*** Update File: Thorn/src/a.cxx", "*** Add File: Thorn/src/with space.hxx  ",
                "*** Delete File: Thorn/src/c.cxx", "*** Update File: Thorn/README", "*** Update File: Thorn/src/link.cxx",
                "*** Update File: Thorn/src/missing.hxx", "*** Update File: Thorn/src/e.cxx", "*** Move to: Thorn/src/f.cxx",
                f"*** Update File: {outside}",
            ])
            files = {"Thorn/src/with space.hxx": "int z;\n", "Thorn/src/f.cxx": "int e;\n"}
            os.remove(self.path("Thorn/src/c.cxx"))
            os.remove(self.path("Thorn/src/e.cxx"))
            git(self.root, "add", "-A")
            self.assertEqual(self.patched(body, files), "")
        self.formatted.assert_called_once_with(
            [self.path("Thorn/src/a.cxx"), self.path("Thorn/src/with space.hxx"), self.path("Thorn/src/f.cxx")]
        )

    def test_a_clang_format_failure_is_shown_and_the_branch_is_still_judged(self):
        body = "*** Update File: Thorn/src/a.cxx"
        message = json.loads(self.patched(body, formatter=OSError("no clang-format")))
        self.assertEqual(message, {"systemMessage": "clang-format failed: no clang-format"})
        output = self.patched(body, {"Thorn/src/a.cxx": "int a; // why\n"}, formatter=OSError("no clang-format"))
        self.assertEqual(json.loads(output)["systemMessage"], "clang-format failed: no clang-format")
        self.assertEqual(self.blocked(output)[0], "Thorn/src/a.cxx:1   new       // why")

    def test_a_moved_file_keeps_its_comments(self):
        os.rename(self.path("Thorn/src/c.cxx"), self.path("Thorn/src/moved.cxx"))
        body = "*** Update File: Thorn/src/c.cxx\n*** Move to: Thorn/src/moved.cxx"
        self.assertEqual(self.patched(body), "")
        self.assertEqual(git(self.root, "ls-files", "--", "Thorn/src/moved.cxx"), "")
        self.append("Thorn/src/moved.cxx", "// new\n")
        self.assertEqual(self.blocked(self.patched(body))[0], "Thorn/src/moved.cxx:5   new       // new")

    def test_a_payload_it_cannot_read_skips_the_check(self):
        for raw in ("not json", json.dumps({"tool_name": "apply_patch", "tool_input": {}})):
            out = io.StringIO()
            self.assertEqual(hooks.hook_patch(raw, out, root=self.root), 0)
            self.assertTrue(json.loads(out.getvalue())["systemMessage"].startswith("lint check skipped: "))


@unittest.skipUnless(shutil.which("apply_patch"), "needs the Codex apply_patch executable")
class NativePatch(Patched):
    def test_judges_and_formats_what_the_native_tool_wrote(self):
        body = """*** Update File: Thorn/src/a.cxx
@@
-int a = 1; // old
+int a = 2;
*** Add File: Thorn/src/new.cxx
+int b; // why
*** Update File: Thorn/src/c.cxx
*** Move to: Thorn/src/moved.cxx
@@
-int d = 1;
+int d = 2;"""
        command = patch(self.root, body)["tool_input"]["command"]
        result = subprocess.run(["apply_patch"], cwd=self.root, input=command, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = self.blocked(self.patched(body))
        self.assertEqual(lines[0], "Thorn/src/new.cxx:1   new       // why")
        self.assertEqual([line for line in lines if line.startswith("✗")], ["✗ no-comments: 1 new comment line"])
        self.formatted.assert_called_once_with(
            [self.path("Thorn/src/a.cxx"), self.path("Thorn/src/new.cxx"), self.path("Thorn/src/moved.cxx")]
        )


class CodexSettings(Project):
    def setUp(self):
        super().setUp()
        copy_tool(self.root)
        env = mock.patch.dict(os.environ, ISOLATED_GIT)
        env.start()
        self.addCleanup(env.stop)
        git(self.root, "init", "-q", "-b", "dev")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "base")
        self.cwd = self.path("Thorn")
        self.config = json.loads(Path(PROJECT, ".codex/hooks.json").read_text())["hooks"]

    def invoke(self, event, payload, subcommand):
        [entry] = self.config[event]
        self.assertEqual(entry.get("matcher"), "^apply_patch$" if event.endswith("ToolUse") else None)
        [hook] = entry["hooks"]
        self.assertEqual(hook["type"], "command")
        self.assertTrue(hook["command"].endswith(f'python3 "$d" {subcommand}'), hook["command"])
        result = subprocess.run(["sh", "-c", hook["command"]], cwd=self.cwd, input=json.dumps(payload),
                                text=True, capture_output=True)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        return result.stdout

    def test_pre_tool_from_a_subdirectory(self):
        name, reason = next(iter(hooks.GENERATED.items()))
        payload = patch(self.cwd, f"*** Delete File: ../{name}")
        self.assertEqual(self.denied(self.invoke("PreToolUse", payload, "hook-edit")), [reason])
        self.assertEqual(self.invoke("PreToolUse", patch(self.cwd, "*** Add File: src/b.cxx\n+// why"), "hook-edit"), "")

    def test_post_tool_reports_from_a_subdirectory(self):
        write_files(self.root, {"Thorn/src/b.cxx": "int b; // why\n"})
        payload = patch(self.cwd, "*** Add File: src/b.cxx\n+int b; // why")
        message = json.loads(self.invoke("PostToolUse", payload, "hook-patch"))
        self.assertEqual(message["decision"], "block")
        self.assertIn("Thorn/src/b.cxx:1   new       // why", message["reason"].split("\n"))
        stop = json.loads(self.invoke("Stop", {"stop_hook_active": False}, "hook-stop"))
        self.assertEqual(message["reason"], hooks.PATCH_LANDED + "\n\n" + stop["reason"])

    @unittest.skipUnless(shutil.which("clang-format"), "needs clang-format")
    def test_post_tool_runs_clang_format(self):
        write_files(self.root, {"Thorn/src/b.cxx": "int    b=1;\n", "Thorn/src/other.cxx": "int    other;\n"})
        payload = patch(self.cwd, "*** Add File: src/b.cxx\n+int    b=1;")
        self.assertEqual(self.invoke("PostToolUse", payload, "hook-patch"), "")
        self.assertEqual(Path(self.cwd, "src/b.cxx").read_text(), "int b = 1;\n")
        self.assertEqual(Path(self.cwd, "src/other.cxx").read_text(), "int    other;\n")

    def test_both_stop_hooks_block_once(self):
        write_files(self.root, {"Thorn/param.ccl": "# x\n"})
        for event in ("Stop", "SubagentStop"):
            message = json.loads(self.invoke(event, {"stop_hook_active": False}, "hook-stop"))
            self.assertEqual(message["decision"], "block")
            self.assertEqual(self.invoke(event, {"stop_hook_active": True}, "hook-stop"), "")
