# PyInstaller spec for the Studio desktop app (one-folder build).
#
# What PyInstaller does, from first principles: it starts at studio_entry.py,
# follows every `import` to find the Python modules the app needs, copies them
# plus a private Python interpreter and the Qt libraries into one folder, and
# adds a small launcher executable. The user unzips the folder and double-clicks
# the launcher; no Python installation is needed.
#
# "One-folder" (not "one-file") is used because it starts faster (nothing is
# unpacked to a temp dir at each launch) and antivirus tools flag it less often.
#
# Build (from the repository root):
#     pip install ".[studio]" pyinstaller
#     pyinstaller packaging/studio.spec --noconfirm --clean
# Output: dist/RadarForgeStudio/   (on macOS also dist/RadarForgeStudio.app)

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PKG = "radarforge"                     # the import name of the package being frozen
APP_NAME = "RadarForgeStudio"       # folder / executable name (no spaces: safer in shells and zips)
ROOT = Path(SPECPATH).resolve().parent  # noqa: F821  (SPECPATH is injected by PyInstaller)

# Device adapters are imported by name at run time (importlib), which static
# import-following cannot see, so list every submodule explicitly.
hiddenimports = collect_submodules(PKG)

# Ship the example plug-ins so new users have something to load from the app.
datas = [(str(ROOT / "examples" / "plugins" / "*.py"), "examples/plugins")]

# Large Qt modules the Studio never uses: leaving them out shrinks the app by
# hundreds of MB. tkinter is excluded for the same reason.
excludes = [
    "tkinter",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtPdf",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtBluetooth",
    "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtDesigner",
    "matplotlib", "IPython", "pytest",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "studio_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,      # one-folder: libraries go next to the exe, not inside it
    name=APP_NAME,
    debug=False,
    strip=False,
    upx=False,                  # UPX compression trips antivirus scanners; not worth it
    # console=True keeps a terminal window so --batch output and error messages are
    # visible. Windows/macOS users launching by double-click get a console alongside
    # the window, which is also where a crash report would appear.
    console=True,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(  # noqa: F821
        coll,
        name=f"{APP_NAME}.app",
        bundle_identifier="io.github.fahmeddd.radarforge.studio",
        info_plist={"NSHighResolutionCapable": True},
    )
