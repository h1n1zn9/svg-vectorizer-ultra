$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$pwRoot = Join-Path $env:LOCALAPPDATA 'ms-playwright'
$browserDir = Get-ChildItem -Path $pwRoot -Directory -Filter 'chromium_headless_shell-*' -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending |
    Select-Object -First 1
if (-not $browserDir) {
    throw "Playwright chromium_headless_shell-* not found under $pwRoot"
}
$browser = $browserDir.Name

$env:PYINSTALLER_CONFIG_DIR = "$PWD\build\cache"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $env:TMP = (New-Item -Force -ItemType Directory build\temp).FullName

if (!(Test-Path build\tcl)) {
    $prefix = python -c "import sys;print(sys.base_prefix)"
    Copy-Item -Recurse "$prefix\tcl" build\tcl
}

$tclLib = Get-ChildItem -Path "$PWD\build\tcl" -Directory -Filter 'tcl8.*' | Sort-Object Name -Descending | Select-Object -First 1
$tkLib = Get-ChildItem -Path "$PWD\build\tcl" -Directory -Filter 'tk8.*' | Sort-Object Name -Descending | Select-Object -First 1
if (-not $tclLib -or -not $tkLib) {
    throw "Failed to locate tcl8.* / tk8.* under $PWD\build\tcl"
}
$env:TCL_LIBRARY = $tclLib.FullName
$env:TK_LIBRARY = $tkLib.FullName

$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
python -m PyInstaller -y -F -w --name Ultra --workpath build\app --distpath . --specpath build\app --add-data "$($browserDir.FullName);browsers\$browser" --collect-data skimage --hidden-import skimage.feature._cascade --hidden-import skimage.data._fetchers --exclude-module matplotlib --exclude-module pandas --exclude-module torch --exclude-module IPython --exclude-module pytest --exclude-module numba --exclude-module sklearn ultra_gui.py *> build\release.log
$pyRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
Get-Content build\release.log -Tail 12
if ($pyRc -ne 0) {
    throw "PyInstaller failed with exit code $pyRc"
}
