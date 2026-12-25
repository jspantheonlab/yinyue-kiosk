<#
.SYNOPSIS
Check developer build and runtime prerequisites on Windows (zero Python required).
.DESCRIPTION
Usage: .\deploy\prereq.ps1 [-BuildOnly] [-Fix] [-Quiet]
#>
[CmdletBinding()]
param(
    [switch]$BuildOnly,
    [switch]$Fix,
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $CargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if ((Test-Path $CargoBin) -and ($env:Path -notlike "*$CargoBin*")) {
        $env:Path = "$CargoBin;$env:Path"
    }

    $script:Warn = 0
    $script:Fail = 0
    function Write-Ok([string]$Msg)   { if (-not $Quiet) { Write-Host "[OK]   $Msg" } }
    function Write-Warn([string]$Msg) { $script:Warn++; Write-Host "[WARN] $Msg" }
    function Write-Fail([string]$Msg) { $script:Fail++; Write-Host "[FAIL] $Msg" }
    function Refresh-Path {
        $Machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
        $User = [Environment]::GetEnvironmentVariable('Path', 'User')
        $env:Path = "$CargoBin;$User;$Machine"
    }
    function Try-Winget([string]$Id) {
        if ($Fix -and (Get-Command winget -ErrorAction SilentlyContinue)) {
            winget install -e --id $Id --accept-package-agreements --accept-source-agreements | Out-Null
            Refresh-Path
        }
    }

    $Arch = $env:PROCESSOR_ARCHITECTURE
    if ($Arch -eq 'AMD64') { Write-Ok "OS: Windows $Arch" } else { Write-Warn "OS: Windows $Arch (targets x86_64/AMD64)" }

    $RustcCmd = Get-Command rustc -ErrorAction SilentlyContinue
    $CargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($RustcCmd -and $CargoCmd) {
        $VerOut = (& rustc --version) 2>$null
        $OkVer = $false
        if ($VerOut -match '(\d+)\.(\d+)') {
            $Maj = [int]$Matches[1]; $Min = [int]$Matches[2]
            $OkVer = ($Maj -gt 1) -or ($Maj -eq 1 -and $Min -ge 89)
        }
        if ($OkVer) { Write-Ok "$VerOut + cargo" }
        else { Write-Fail "$VerOut is too old (>= 1.89 required)  ->  rustup update stable" }
    } else {
        Write-Fail "rustc/cargo missing (>= 1.89 required)  ->  winget install Rustlang.Rustup"
    }

    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Try-Winget 'Kitware.CMake' }
    if (Get-Command cmake -ErrorAction SilentlyContinue) { Write-Ok "cmake ($(& cmake --version | Select-Object -First 1))" }
    else { Write-Fail "cmake missing (needed by opus)  ->  winget install Kitware.CMake" }

    if (Get-Command curl.exe -ErrorAction SilentlyContinue) { Write-Ok "curl.exe" }
    else { Write-Fail "curl.exe missing  ->  winget install cURL.cURL" }

    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Write-Ok "ffmpeg (optional, for offline render)" }
    else { Write-Warn "ffmpeg missing (optional, only for 'avatar render')" }

    function Find-OvDir {
        if ($env:OPENVINO_INSTALL_DIR -and (Test-Path (Join-Path $env:OPENVINO_INSTALL_DIR 'runtime'))) { return $env:OPENVINO_INSTALL_DIR }
        foreach ($Cand in @('third_party\ov-win', 'third_party\ov')) {
            if (Test-Path (Join-Path $Cand 'runtime')) { return $Cand }
        }
        return $null
    }

    function Test-NeedFetch {
        if (-not (Find-OvDir)) { return $true }
        if ($BuildOnly) { return $false }
        if (-not ((Test-Path 'models\wav2lip_gan.xml') -and (Test-Path 'models\wav2lip_gan.bin'))) { return $true }
        if (-not (Test-Path 'models\Qwen3-1.7B-int4-ov\openvino_model.xml')) { return $true }
        if (-not (Test-Path 'models\Qwen3-TTS-0.6B-Base-ov\openvino_talker_model.xml')) { return $true }
        if (-not ((Test-Path 'models\sensevoice-small-int8-ov\openvino_model.xml') -or (Test-Path 'models\whisper-small-int8-ov'))) { return $true }
        return $false
    }

    if ($Fix -and (Test-NeedFetch)) {
        if (Get-Command bash -ErrorAction SilentlyContinue) {
            if ($BuildOnly) { & bash deploy/fetch.sh windows --ov-only } else { & bash deploy/fetch.sh windows }
        } else {
            Write-Warn "Git Bash not found for -Fix; run 'bash deploy/fetch.sh windows' from Git Bash or WSL"
        }
    }

    $OvDir = Find-OvDir
    if ($OvDir) { Write-Ok "OpenVINO SDK ($OvDir)" }
    else { Write-Fail "OpenVINO SDK missing  ->  bash deploy/fetch.sh windows --ov-only" }

    if (-not $BuildOnly) {
        if ((Test-Path 'models\wav2lip_gan.xml') -and (Test-Path 'models\wav2lip_gan.bin')) { Write-Ok "models\wav2lip_gan.{xml,bin}" }
        else { Write-Fail "models\wav2lip_gan.{xml,bin} missing  ->  bash deploy/fetch.sh windows" }

        if ((Test-Path 'models\silero_vad.xml') -and (Test-Path 'models\silero_vad.bin')) { Write-Ok "models\silero_vad.{xml,bin} (Silero VAD v5)" }
        else { Write-Warn "models\silero_vad.{xml,bin} missing (energy RMS fallback)  ->  bash deploy/fetch.sh windows" }

        if (Test-Path 'models\Qwen3-1.7B-int4-ov\openvino_model.xml') { Write-Ok "models\Qwen3-1.7B-int4-ov" }
        else { Write-Fail "models\Qwen3-1.7B-int4-ov missing  ->  bash deploy/fetch.sh windows" }

        if ((Test-Path 'models\sensevoice-small-int8-ov\openvino_model.xml') -and (Test-Path 'models\sensevoice-small-int8-ov\tokens.txt')) {
            Write-Ok "models\sensevoice-small-int8-ov (SenseVoiceSmall INT8 ASR)"
        } elseif (Test-Path 'models\whisper-small-int8-ov') {
            Write-Ok "models\whisper-small-int8-ov (Whisper fallback ASR)"
        } else {
            Write-Fail "ASR model missing  ->  bash deploy/fetch.sh windows"
        }

        if (Test-Path 'models\Qwen3-TTS-0.6B-Base-ov\openvino_talker_model.xml') { Write-Ok "models\Qwen3-TTS-0.6B-Base-ov (OpenVINO Qwen3-TTS)" }
        else { Write-Fail "models\Qwen3-TTS-0.6B-Base-ov missing  ->  bash deploy/fetch.sh windows" }
    }

    if ($script:Fail -gt 0) {
        Write-Host "Prerequisite check failed: $($script:Fail) error(s), $($script:Warn) warning(s). Re-run with -Fix or run the commands above."
        exit 1
    }
    if (-not $Quiet) { Write-Host "All required prerequisites satisfied ($($script:Warn) warning(s))." }
    exit 0
} finally {
    Pop-Location
}
