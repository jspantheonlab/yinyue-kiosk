<#
.SYNOPSIS
Check developer build and runtime prerequisites on Windows.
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
    function Write-Ok([string]$Msg) {
        if (-not $Quiet) { Write-Host "[OK]   $Msg" }
    }
    function Write-Warn([string]$Msg) {
        $script:Warn++
        Write-Host "[WARN] $Msg"
    }
    function Write-Fail([string]$Msg) {
        $script:Fail++
        Write-Host "[FAIL] $Msg"
    }
    function Refresh-Path {
        $Machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
        $User = [Environment]::GetEnvironmentVariable('Path', 'User')
        $env:Path = "$CargoBin;$User;$Machine"
    }
    function Try-Winget([string]$Id) {
        if ($Fix -and (Get-Command winget -ErrorAction SilentlyContinue)) {
            Write-Host "       -> installing $Id via winget..."
            winget install -e --id $Id --accept-package-agreements --accept-source-agreements | Out-Null
            Refresh-Path
        }
    }

    # OS & architecture
    $Arch = $env:PROCESSOR_ARCHITECTURE
    if ($Arch -eq 'AMD64') {
        Write-Ok "OS: Windows $Arch"
    } else {
        Write-Warn "OS: Windows $Arch (prebuilt OpenVINO fetch targets x86_64/AMD64)"
    }

    # 1. rustc / cargo (>= 1.85 for edition 2024)
    $RustcCmd = Get-Command rustc -ErrorAction SilentlyContinue
    $CargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($RustcCmd -and $CargoCmd) {
        $VerOut = (& rustc --version) 2>$null
        $OkVer = $false
        if ($VerOut -match '(\d+)\.(\d+)') {
            $Maj = [int]$Matches[1]; $Min = [int]$Matches[2]
            $OkVer = ($Maj -gt 1) -or ($Maj -eq 1 -and $Min -ge 85)
        }
        if (-not $OkVer -and $Fix -and (Get-Command rustup -ErrorAction SilentlyContinue)) {
            Write-Host "       -> updating rust toolchain via rustup..."
            & rustup update stable | Out-Null
            $VerOut = (& rustc --version) 2>$null
            if ($VerOut -match '(\d+)\.(\d+)') {
                $Maj = [int]$Matches[1]; $Min = [int]$Matches[2]
                $OkVer = ($Maj -gt 1) -or ($Maj -eq 1 -and $Min -ge 85)
            }
        }
        if ($OkVer) {
            Write-Ok "$VerOut + cargo"
        } else {
            Write-Fail "$VerOut is too old (edition 2024 requires >= 1.85)  ->  rustup update stable"
        }
    } else {
        Write-Fail "rustc/cargo missing (>= 1.85 required)  ->  winget install Rustlang.Rustup"
    }

    # 2. cmake (needed by opus)
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Try-Winget 'Kitware.CMake' }
    if (Get-Command cmake -ErrorAction SilentlyContinue) {
        $Ver = (& cmake --version | Select-Object -First 1)
        Write-Ok "cmake ($Ver)"
    } else {
        Write-Fail "cmake missing (needed by opus)  ->  winget install Kitware.CMake"
    }

    # 3. uv
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Try-Winget 'astral-sh.uv' }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        $Ver = (& uv --version)
        Write-Ok "uv ($Ver)"
    } else {
        Write-Fail "uv missing  ->  winget install astral-sh.uv"
    }

    # 4. git
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Try-Winget 'Git.Git' }
    if (Get-Command git -ErrorAction SilentlyContinue) {
        Write-Ok "git"
    } else {
        Write-Fail "git missing  ->  winget install Git.Git"
    }

    # 5. curl.exe and tar
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        Write-Ok "curl.exe"
    } else {
        Write-Fail "curl.exe missing  ->  winget install cURL.cURL"
    }
    if (Get-Command tar -ErrorAction SilentlyContinue) {
        Write-Ok "tar"
    } else {
        Write-Fail "tar missing  ->  Requires Windows 10 1803+ (System32\tar.exe)"
    }

    # 6. ffmpeg (optional)
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        Write-Ok "ffmpeg (optional, for offline render)"
    } else {
        Write-Warn "ffmpeg missing (optional, only for 'avatar render')  ->  winget install Gyan.FFmpeg"
    }

    # 7. OpenVINO SDK + repo runtime assets
    function Find-OvDir {
        if ($env:OPENVINO_INSTALL_DIR -and (Test-Path (Join-Path $env:OPENVINO_INSTALL_DIR 'runtime'))) {
            return $env:OPENVINO_INSTALL_DIR
        }
        foreach ($Cand in @('third_party\ov-win', 'third_party\ov')) {
            if (Test-Path (Join-Path $Cand 'runtime')) { return $Cand }
        }
        return $null
    }

    $GsvDir = 'third_party\GPT-SoVITS'
    $GsvFiles = @(
        'GPT_SoVITS\pretrained_models\chinese-hubert-base\pytorch_model.bin',
        'GPT_SoVITS\pretrained_models\chinese-roberta-wwm-ext-large\pytorch_model.bin',
        'GPT_SoVITS\pretrained_models\s1v3.ckpt',
        'GPT_SoVITS\pretrained_models\v2Pro\s2Gv2Pro.pth',
        'GPT_SoVITS\pretrained_models\sv\pretrained_eres2netv2w24s4ep4.ckpt',
        'GPT_SoVITS\pretrained_models\fast_langdetect\lid.176.bin',
        'GPT_SoVITS\text\G2PWModel\g2pW.onnx'
    )

    function Test-NeedFetch {
        if (-not (Find-OvDir)) { return $true }
        if ($BuildOnly) { return $false }
        if (-not ((Test-Path 'models\wav2lip_gan.xml') -and (Test-Path 'models\wav2lip_gan.bin'))) { return $true }
        if (-not (Test-Path 'models\Qwen3-1.7B-int4-ov')) { return $true }
        if (-not (Test-Path 'models\whisper-small-int8-ov')) { return $true }
        if (-not (Test-Path (Join-Path $GsvDir 'api_v2.py'))) { return $true }
        foreach ($F in $GsvFiles) {
            if (-not (Test-Path (Join-Path $GsvDir $F))) { return $true }
        }
        return $false
    }

    if ($Fix -and (Test-NeedFetch)) {
        if (Get-Command bash -ErrorAction SilentlyContinue) {
            if ($BuildOnly) {
                Write-Host "       -> fetching OpenVINO SDK via bash deploy/fetch.sh windows --ov-only..."
                & bash deploy/fetch.sh windows --ov-only
            } else {
                Write-Host "       -> fetching missing models and assets via bash deploy/fetch.sh windows..."
                & bash deploy/fetch.sh windows
            }
        } else {
            Write-Warn "Git Bash not found for -Fix; run 'bash deploy/fetch.sh windows' from Git Bash or WSL"
        }
    }

    $OvDir = Find-OvDir
    if ($OvDir) {
        Write-Ok "OpenVINO SDK ($OvDir)"
    } else {
        Write-Fail "OpenVINO SDK missing at third_party\ov-win (or third_party\ov)  ->  bash deploy/fetch.sh windows --ov-only"
    }

    if (-not $BuildOnly) {
        if ((Test-Path 'models\wav2lip_gan.xml') -and (Test-Path 'models\wav2lip_gan.bin')) {
            Write-Ok "models\wav2lip_gan.{xml,bin}"
        } else {
            Write-Fail "models\wav2lip_gan.{xml,bin} missing  ->  bash deploy/fetch.sh windows"
        }

        if ((Test-Path 'models\silero_vad.xml') -and (Test-Path 'models\silero_vad.bin')) {
            Write-Ok "models\silero_vad.{xml,bin} (Silero VAD v5)"
        } else {
            Write-Warn "models\silero_vad.{xml,bin} missing (will fall back to energy RMS VAD)  ->  bash deploy/fetch.sh windows"
        }

        if (Test-Path 'models\Qwen3-1.7B-int4-ov') {
            Write-Ok "models\Qwen3-1.7B-int4-ov"
        } else {
            Write-Fail "models\Qwen3-1.7B-int4-ov missing  ->  bash deploy/fetch.sh windows"
        }

        if ((Test-Path 'models\sensevoice-small-int8-ov\openvino_model.xml') -and (Test-Path 'models\sensevoice-small-int8-ov\tokens.txt')) {
            Write-Ok "models\sensevoice-small-int8-ov (SenseVoiceSmall INT8 ASR)"
        } elseif (Test-Path 'models\whisper-small-int8-ov') {
            Write-Ok "models\whisper-small-int8-ov (Whisper fallback ASR)"
        } else {
            Write-Fail "ASR model missing (SenseVoiceSmall or Whisper)  ->  bash deploy/fetch.sh windows"
        }

        if (-not (Test-Path (Join-Path $GsvDir 'api_v2.py'))) {
            Write-Fail "$GsvDir missing  ->  bash deploy/fetch.sh windows"
        } else {
            $MissingGsv = 0
            foreach ($F in $GsvFiles) {
                if (-not (Test-Path (Join-Path $GsvDir $F))) {
                    Write-Fail "Missing $GsvDir\$F  ->  bash deploy/fetch.sh windows"
                    $MissingGsv++
                }
            }
            if ($MissingGsv -eq 0) {
                Write-Ok "third_party\GPT-SoVITS + 7 pretrained files"
            }
        }

        if ((Test-Path 'third_party\gsv-venv\Scripts\python.exe') -or (Test-Path 'third_party\gsv-venv\python.exe') -or (Test-Path 'gsv\python\python.exe')) {
            Write-Ok "GPT-SoVITS Python environment"
        } else {
            Write-Warn "third_party\gsv-venv not found (optional if using packaged bundle or TTS_URL)  ->  uv venv -p 3.10 third_party\gsv-venv"
        }
    }

    if ($script:Fail -gt 0) {
        Write-Host "Prerequisite check failed: $($script:Fail) error(s), $($script:Warn) warning(s). Re-run with -Fix or run the commands above."
        exit 1
    }
    if (-not $Quiet) {
        Write-Host "All required prerequisites satisfied ($($script:Warn) warning(s))."
    }
    exit 0
} finally {
    Pop-Location
}
