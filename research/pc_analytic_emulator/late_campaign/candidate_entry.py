"""Find the new candidate while retaining the prepared parent runtime's imports."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    import research.pc_analytic_emulator as package

    # On Gadi the frozen parent provides the reference implementation. Extend
    # its module search path only for candidate modules absent from that release.
    package.__path__.append(str(Path(__file__).resolve().parents[1]))
    runpy.run_module("research.pc_analytic_emulator.late_candidate", run_name="__main__")
