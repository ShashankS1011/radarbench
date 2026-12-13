"""RadarBench Studio - a desktop workbench for A/B testing radar processing chains.

Implement a new processing stage (say, a novel CFAR) as a small plugin file,
run it as chain **B** next to the stock chain **A** on exactly the same data,
and read off whether it is better: detection rate, false alarms, range /
velocity (Doppler vs truth) / angle errors and run time.

* ``radarbench-studio`` (or ``python -m radarbench.studio``) opens the window
  (needs ``pip install "radarbench[studio]"``: PySide6 + pyqtgraph).
* ``radarbench-studio --batch ...`` prints the comparison without a window.
* :mod:`radarbench.studio.core` holds all GUI-free logic (importable without Qt).

See ``docs/studio.md`` for the user guide.
"""

from .core import ChainSpec, PluginManager, default_plugin_dir, format_table, parse_chain_arg, run_batch

__all__ = ["ChainSpec", "PluginManager", "default_plugin_dir", "format_table", "parse_chain_arg", "run_batch"]
