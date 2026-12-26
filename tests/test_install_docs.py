"""Lightweight checks for install.sh, AGENT_INSTALL.md and the README Quickstart."""

import os
import shutil
import subprocess
import tempfile
import unittest

from base import ROOT


class InstallScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = os.path.join(ROOT, "install.sh")
        with open(cls.script, "r", encoding="utf-8") as fh:
            cls.source = fh.read()

    def test_script_exists_and_is_executable(self):
        self.assertTrue(os.path.isfile(self.script))
        self.assertTrue(os.access(self.script, os.X_OK))

    def test_shell_syntax_is_posix_sh(self):
        proc = subprocess.run(["sh", "-n", self.script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_script_is_safe_and_idempotent_by_construction(self):
        src = self.source
        self.assertIn("Python 3.9", src)  # version check message
        self.assertIn("sys.version_info >= (3, 9)", src)
        self.assertIn("TE_MODEL_RECOMMENDER_DIR", src)
        self.assertIn("git clone", src)
        self.assertIn("venv", src)
        self.assertIn("pip install", src)
        self.assertIn("te-model-recommend", src)
        self.assertIn("catalog list", src)
        self.assertIn("RECOMMENDER_LLM_API_KEY", src)
        self.assertIn("python3 -m te_model_recommender", src)
        self.assertNotIn("sudo", src)
        # the script never reads/prints/persists a key: it only prints the
        # "export RECOMMENDER_LLM_API_KEY=..." hint at the end
        self.assertIn('export RECOMMENDER_LLM_API_KEY="sk-..."', src)
        self.assertNotIn("$RECOMMENDER_LLM_API_KEY", src)
        self.assertNotIn("$OPENAI_API_KEY", src)
        # defensive shell header
        self.assertIn("set -eu", src)

    def _make_repo_copy(self, tmp):
        """Copy the repo into a temp dir as a clean checkout (no .venv, no .git)."""
        dest = os.path.join(tmp, "repo")
        shutil.copytree(
            ROOT,
            dest,
            ignore=shutil.ignore_patterns(".git", ".venv", "venv", "__pycache__", "*.pyc", "*.egg-info"),
        )
        # install.sh treats a directory as a checkout when it has pyproject.toml,
        # te_model_recommender/__init__.py and a .git entry (dir or worktree file);
        # give the copy an empty .git marker without copying git history.
        os.makedirs(os.path.join(dest, ".git"), exist_ok=True)
        return dest

    def test_skip_venv_mode_runs_without_creating_a_venv(self):
        # Run in a temporary copy so the assertion never depends on (or touches)
        # a .venv that may already exist in the developer's checkout.
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_repo_copy(tmp)
            venv_path = os.path.join(repo, ".venv")
            self.assertFalse(os.path.exists(venv_path))
            env = dict(os.environ, TE_MODEL_RECOMMENDER_SKIP_VENV="1", TE_MODEL_RECOMMENDER_NO_CLONE="1")
            proc = subprocess.run(["sh", os.path.join(repo, "install.sh")], cwd=repo,
                                  capture_output=True, text=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("python3 -m te_model_recommender", proc.stdout)
            self.assertIn("catalog list", proc.stdout)
            # SKIP_VENV must not have created a .venv in the repo
            self.assertFalse(os.path.exists(venv_path))

    def test_skip_venv_mode_leaves_existing_state_untouched(self):
        # Even if a .venv already exists (e.g. from a normal `sh install.sh`),
        # SKIP_VENV runs successfully and does not modify/remove it.
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_repo_copy(tmp)
            venv_path = os.path.join(repo, ".venv")
            os.makedirs(venv_path)
            marker = os.path.join(venv_path, "marker.txt")
            with open(marker, "w") as fh:
                fh.write("keep me")
            env = dict(os.environ, TE_MODEL_RECOMMENDER_SKIP_VENV="1", TE_MODEL_RECOMMENDER_NO_CLONE="1")
            proc = subprocess.run(["sh", os.path.join(repo, "install.sh")], cwd=repo,
                                  capture_output=True, text=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Verified: python3 -m te_model_recommender", proc.stdout)
            self.assertTrue(os.path.isdir(venv_path))
            with open(marker) as fh:
                self.assertEqual(fh.read(), "keep me")


class DocsTest(unittest.TestCase):
    def test_agent_install_prompt_is_present_and_complete(self):
        path = os.path.join(ROOT, "AGENT_INSTALL.md")
        self.assertTrue(os.path.isfile(path))
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        for needle in (
            "python3 --version", ">= 3.9", "git clone https://github.com/KangHsi/te-model-recommender.git",
            "sh install.sh", ".venv/bin/te-model-recommend", "RECOMMENDER_LLM_API_KEY",
            "OPENAI_API_KEY", "catalog list", "recommend", "不要把", "47",
            "dev.tokenease.ai/install.sh", "--no-auto-update", "RECOMMENDER_AUTO_UPDATE",
        ):
            self.assertIn(needle, text)
        # the catalog is the live 47-model snapshot, not the old 40-model one
        self.assertNotIn("catalog_size` 为 40", text)
        self.assertNotIn("text 19 / video 11", text)

    def test_readme_has_quickstart_pointing_at_agent_install(self):
        with open(os.path.join(ROOT, "README.md"), "r", encoding="utf-8") as fh:
            readme = fh.read()
        self.assertIn("## Quickstart", readme)
        self.assertIn("AGENT_INSTALL.md", readme)
        self.assertIn("install.sh", readme)
        self.assertIn("RECOMMENDER_LLM_API_KEY", readme)
        self.assertIn("python3 -m te_model_recommender", readme)
        self.assertIn("curl -fsSL", readme)
        # Quickstart should be near the top
        self.assertLess(readme.index("## Quickstart"), readme.index("## 工作原理"))

    def test_readme_documents_auto_update_and_47_models(self):
        with open(os.path.join(ROOT, "README.md"), "r", encoding="utf-8") as fh:
            readme = fh.read()
        for needle in (
            "catalog-47%20models", "47 个模型", "file 1", "file=1",
            "自动更新", "--no-auto-update", "RECOMMENDER_AUTO_UPDATE",
            "TE_MODEL_RECOMMENDER_CACHE_DIR", "$XDG_CACHE_HOME",
            "~/.cache/te-model-recommender/catalog.json",
            "--catalog PATH", "dev.tokenease.ai/install.sh",
            "catalog_updated", "catalog_source", "fail-open",
            "seed3d-3-0", "midjourney/midjourney", "minimax/minimax-h3",
            "text=19", "video=14", "image=7", "audio=4", "embedding=2",
        ):
            self.assertIn(needle, readme)
        # no stale 40-model numbers remain
        self.assertNotIn("40 个模型", readme)
        self.assertNotIn("40%20models", readme)
        self.assertNotIn("video 11", readme)
        self.assertNotIn("image 4", readme)
        self.assertNotIn("video=11", readme)
        self.assertNotIn("Catalog: 40 models", readme)
        self.assertNotIn('"catalog_size": 40', readme)
        # readme must stay free of internal-only wording
        for banned in ("后端", "生产环境", "数据库", "内部使用", "内部话术"):
            self.assertNotIn(banned, readme)


if __name__ == "__main__":
    unittest.main()
