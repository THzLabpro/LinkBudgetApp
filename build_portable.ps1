$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$buildOutputDir = Join-Path $root "dist_metrics\LinkBudgetApp"
$distExe = Join-Path $buildOutputDir "LinkBudgetApp.exe"
$archive = Join-Path $root "dist_metrics\LinkBudgetApp_Windows_Portable.zip"

$runningApps = Get-Process LinkBudgetApp -ErrorAction SilentlyContinue |
  Where-Object { $_.Path -eq $distExe }
if ($runningApps) {
  throw "Close running LinkBudgetApp.exe before building."
}

python -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --windowed `
  --exclude-module pyproj `
  --exclude-module itur `
  --exclude-module pytest `
  --exclude-module IPython `
  --exclude-module jupyter `
  --exclude-module notebook `
  --exclude-module PyQt5 `
  --exclude-module PyQt6 `
  --exclude-module tkinter `
  --name LinkBudgetApp `
  --distpath "$root\dist_metrics" `
  --workpath "$root\build_metrics" `
  --specpath "$root\build_metrics" `
  --add-data "$root\link_budget_app\data\oxygen.xlsx;data" `
  --add-data "$root\link_budget_app\data\water_vapor.xlsx;data" `
  --add-data "$root\link_budget_app\data\optimization_default.json;data" `
  --add-data "$root\link_budget_app\data\devices;data\devices" `
  --add-data "$root\link_budget_app\data\p676;data\p676" `
  --hidden-import matplotlib.backends.backend_agg `
  --hidden-import matplotlib.backends.backend_svg `
  --hidden-import matplotlib.backends.backend_pdf `
  run_app.py

if ($LASTEXITCODE -ne 0) {
  throw "Build failed: PyInstaller exit code $LASTEXITCODE."
}

Copy-Item -LiteralPath (Join-Path $root "README_RUN.txt") -Destination (Join-Path $buildOutputDir "README_RUN.txt") -Force
Copy-Item -LiteralPath (Join-Path $root "FREQUENCY_OPTIMIZATION_RUN.md") -Destination (Join-Path $buildOutputDir "FREQUENCY_OPTIMIZATION_RUN.md") -Force

$targetLib = Join-Path $buildOutputDir "设备库"
if (Test-Path -LiteralPath $targetLib) {
  Remove-Item -LiteralPath $targetLib -Recurse -Force
}
New-Item -ItemType Directory -Path $targetLib -Force | Out-Null
foreach ($name in @('EH-8010FX.json', '录入说明.md', 'link_templates.json', 'weather_templates.json')) {
  Copy-Item -LiteralPath (Join-Path $root "设备库\$name") -Destination (Join-Path $targetLib $name) -Force
}

$required = @(
  "LinkBudgetApp.exe",
  "README_RUN.txt",
  "FREQUENCY_OPTIMIZATION_RUN.md",
  "_internal\base_library.zip",
  "_internal\data\devices\EH-8010FX.json",
  "_internal\data\devices\录入说明.md",
  "_internal\PySide6\plugins\platforms\qwindows.dll",
  "_internal\data\p676\p676_13_oxygen_lines.csv",
  "_internal\data\p676\p676_13_water_vapour_lines.csv",
  "设备库\EH-8010FX.json",
  "设备库\录入说明.md",
  "设备库\link_templates.json",
  "设备库\weather_templates.json"
)
foreach ($name in $required) {
  $path = Join-Path $buildOutputDir $name
  if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -eq 0) {
    throw "Incomplete runtime: $path"
  }
}

if (Test-Path -LiteralPath $archive) {
  Remove-Item -LiteralPath $archive -Force
}
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::Open($archive, [IO.Compression.ZipArchiveMode]::Create)
try {
  foreach ($file in (Get-ChildItem -LiteralPath $buildOutputDir -Recurse -Force -File)) {
    $entryName = $file.FullName.Substring($buildOutputDir.Length + 1).Replace('\', '/')
    [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file.FullName, $entryName)
  }
} finally {
  $zip.Dispose()
}

Write-Host "Portable build done: $archive"
