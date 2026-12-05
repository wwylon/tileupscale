"""Copy the web UI, locales and help pages into the wheel (metadata is in pyproject.toml)."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

DATA_DIRS = ("ui", "locales", "docs/help")


class BuildWithData(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return
        root = Path(__file__).resolve().parent
        for name in DATA_DIRS:
            if not (root / name).is_dir():
                raise FileNotFoundError(f"Required data folder missing: {name}")
            target = Path(self.build_lib) / "tileupscale" / "_data" / name
            self.copy_tree(str(root / name), str(target))


setup(cmdclass={"build_py": BuildWithData})
