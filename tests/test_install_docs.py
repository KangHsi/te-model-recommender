"""Lightweight checks for install.sh, AGENT_INSTALL.md and the README Quickstart."""

import os
import subprocess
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

    def test_skip_venv_mode_runs_without_creating_a_venv(self):
        env = dict(os.environ, TE_MODEL_RECOMMENDER_SKIP_VENV="1", TE_MODEL_RECOMMENDER_NO_CLONE="1")
        proc = subprocess.run(["sh", self.script], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("python3 -m te_model_recommender", proc.stdout)
        self.assertIn("catalog list", proc.stdout)
        # this mode must not have created a .venv in the repo
        self.assertFalse(os.path.isdir(os.path.join(ROOT, ".venv")))


class DocsTest(unittest.TestCase):
    def test_agent_install_prompt_is_present_and_complete(self):
        path = os.path.join(ROOT, "AGENT_INSTALL.md")
        self.assertTrue(os.path.isfile(path))
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        for needle in (
            "python3 --version", ">= 3.9", "git clone https://github.com/KangHsi/te-model-recommender.git",
            "sh install.sh", ".venv/bin/te-model-recommend", "RECOMMENDER_LLM_API_KEY",
            "OPENAI_API_KEY", "catalog list", "recommend", "不要把", "40",
        ):
            self.assertIn(needle, text)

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


if __name__ == "__main__":
    unittest.main()
