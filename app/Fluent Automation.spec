# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, collect_data_files

# 1. Setup basic data structure
datas = [
    ('config/settings.json', 'config'),
    ('app.py', '.'),
    ('app_code.py', '.'),
    ('gui_utils.py', '.'),
    ('analysis/richardson.py', 'analysis'),       # Fixed target folder
    ('automation/fluent_runner.py', 'automation'), # Fixed target folder
    ('automation/output_parser.py', 'automation'), # Fixed target folder
    ('components/file_browser.py', 'components'),   # Fixed target folder
    ('extraction/data_extractor.py', 'extraction'), # Fixed target folder
    ('extraction/stall_detection.py', 'extraction'),# Fixed target folder
    ('journaling/journal_generator.py', 'journaling'),# Fixed target folder
    ('visualization/plotter.py', 'visualization')     # Fixed target folder
]
binaries = []
hiddenimports = [
    'jinja2', 
    'numpy', 
    'numpy.core.multiarray',
    'numpy.core.umath',
    'numpy.lib.format',
    'scipy',
    'pandas',
    'pkg_resources.extern',
    'urllib3.contrib.pyopenssl',
    'jaraco.text',
    'jaraco.functools',
    'jaraco.context',
]

# 2. Collect Streamlit (Apps, Configs, etc.)
tmp_ret = collect_all('streamlit')
datas += tmp_ret[0]
binaries += tmp_ret[1]
hiddenimports += tmp_ret[2]

# 3. --- CRITICAL FIX: Collect ALL jaraco components ---
# Use collect_all to ensure data files like 'Lorem ipsum.txt' are included
tmp_ret = collect_all('jaraco.text')
datas += tmp_ret[0]
binaries += tmp_ret[1]
hiddenimports += tmp_ret[2]

tmp_ret = collect_all('jaraco.functools')
datas += tmp_ret[0]
binaries += tmp_ret[1]
hiddenimports += tmp_ret[2]
# -------------------------------------------------------

a = Analysis(
    ['run_app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=['hooks'],
    hooksconfig={},
    runtime_hooks=[],
    # Remove excludes that conflict with jaraco imports
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Fluent Automation',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)