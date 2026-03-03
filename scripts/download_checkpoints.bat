@echo off
setlocal EnableExtensions
set TAG=v0.1.0
set REPO=ppksjjtu/miRNA

mkdir checkpoints 2>nul
mkdir checkpoint 2>nul

echo Downloading release assets...
gh release download %%TAG%% -R %%REPO%% -D checkpoints

echo Unzipping all zip files...
powershell -NoProfile -Command "Get-ChildItem checkpoints\*.zip ^| ForEach-Object { Write-Host ('Unzip: ' + $_.Name); Expand-Archive -Path $_.FullName -DestinationPath . -Force }"

echo Done. Check:
dir checkpoints
dir checkpoint
endlocal
