$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-BuildStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
if (!(Test-Path .venv\Scripts\python.exe)) {
    Invoke-BuildStep python @('-m','venv','.venv')
}
$python = '.venv\Scripts\python.exe'
Invoke-BuildStep $python @('-m','pip','install','beautifulsoup4>=4.12,<5','pyinstaller>=6,<7')
Invoke-BuildStep $python @('-m','PyInstaller','--noconfirm','--onefile','--paths','src','--distpath','portable','--name','motoredge-engine','src/motoredge/engine.py')
Invoke-BuildStep npm.cmd @('ci','--no-fund','--no-audit')
Invoke-BuildStep npm.cmd @('run','build')
Invoke-BuildStep cargo @('build','--manifest-path','src-tauri/Cargo.toml','--release','--features','custom-protocol','--locked')
Copy-Item src-tauri\target\release\motoredge.exe portable\MotorEdge.exe -Force
Write-Output "Ready: $PSScriptRoot\portable\MotorEdge.exe"
