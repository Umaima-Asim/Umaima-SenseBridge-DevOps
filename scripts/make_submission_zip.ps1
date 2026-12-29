# Creates SenseBridge_AI_submission.zip in the project's parent folder.
# Excludes: .venv312, .venv, .git, .kilo, __pycache__, dataset, yolov8n.pt, logs.

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
$parentDir = Split-Path -Parent $projectRoot
$zipPath = Join-Path $parentDir "SenseBridge_AI_submission.zip"

$exclude = @(".venv312", ".venv", ".git", ".kilo", "__pycache__", "dataset", "yolov8n.pt", "logs")

if (Test-Path $zipPath) {
    Remove-Item $zipPath -Force
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($zipPath, "Create")

Get-ChildItem -Path $projectRoot -Recurse -Force | ForEach-Object {
    $rel = $_.FullName.Substring($projectRoot.Length + 1)
    $segments = $rel -split '[\\/]'
    $excluded = $false
    foreach ($s in $segments) {
        if ($exclude -contains $s) { $excluded = $true; break }
    }
    if ($excluded) { return }
    if (-not $_.PSIsContainer) {
        $entryName = $rel -replace '\\', '/'
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $entryName) | Out-Null
    }
}

$zip.Dispose()
Write-Host "Created $zipPath"
