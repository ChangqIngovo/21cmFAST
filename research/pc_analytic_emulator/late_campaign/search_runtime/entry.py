"""Run the search with fitted families from the checkout and physics from the prepared release."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    import research.pc_analytic_emulator as package

    package.__path__.append(str(Path(__file__).resolve().parents[2]))
    runpy.run_module("research.pc_analytic_emulator.sweep_models.search", run_name="__main__")
