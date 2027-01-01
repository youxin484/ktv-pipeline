# Windows x64 setup. Run from any directory with powershell.exe -NoProfile -ExecutionPolicy Bypass -File <path>.
# Pass -DownloadModels to fetch song-mms-v4.pt and song-mms-v5-ja.pt from HuggingFace (override repo via $env:KTV_HF_REPO or -HfRepo).
[CmdletBinding()]
param(
    [switch]$DownloadModels,
    [string]$HfRepo = $(if ($env:KTV_HF_REPO) { $env:KTV_HF_REPO } else { '' })
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
$Report = Join-Path $Root 'setup_windows.log'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code $LASTEXITCODE."
    }
}

function Find-Python {
    param([string]$PreferredMinor)
    $probe = 'import platform, sys; sys.exit(1) if sys.version_info[:2] not in {(3, 12), (3, 13)} or platform.machine().upper() not in {"AMD64", "X86_64"} or sys.maxsize <= 2**32 else print(sys.executable)'
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
    $python = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue
    $candidates = @()
    if ($launcher) {
        $versions = @($PreferredMinor, '3.13', '3.12') |
            Where-Object { $_ -in @('3.12', '3.13') } | Select-Object -Unique
        foreach ($version in $versions) {
            $candidates += @{Exe = $launcher.Source; Prefix = @("-$version")}
        }
    }
    if ($python) {
        $candidates += @{Exe = $python.Source; Prefix = @()}
    }
    foreach ($candidate in $candidates) {
        $exe = $candidate.Exe
        $prefix = $candidate.Prefix
        try {
            $resolved = $probe | & $exe @prefix -X utf8 - 2>$null
        }
        catch {
            continue
        }
        if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path -LiteralPath $resolved -PathType Leaf)) {
            return $resolved
        }
    }
    throw 'Install CPython 3.12 or 3.13 x64 from python.org and enable the Python launcher (py.exe) or add python.exe to PATH.'
}

Push-Location -LiteralPath $Root
$originalEncoding = [Console]::OutputEncoding
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$startedTranscript = $false
try {
    Start-Transcript -LiteralPath $Report | Out-Host
    $startedTranscript = $true

    Write-Host '[1/6] Checking Python and NVIDIA driver'
    $venvConfig = Join-Path $Venv 'pyvenv.cfg'
    $previousMinor = ''
    if (Test-Path -LiteralPath $venvConfig -PathType Leaf) {
        $old = Select-String -LiteralPath $venvConfig -Pattern '^version\s*=\s*(3\.\d+)' | Select-Object -First 1
        if ($old) { $previousMinor = $old.Matches[0].Groups[1].Value }
    }
    $BasePython = Find-Python $previousMinor
    Invoke-Checked $BasePython @('--version')
    $gpu = Get-Command nvidia-smi.exe -CommandType Application -ErrorAction SilentlyContinue
    if (-not $gpu) {
        throw 'nvidia-smi.exe is missing. Install or update the NVIDIA display driver before running setup.'
    }
    Invoke-Checked $gpu.Source @('--query-gpu=name,driver_version,memory.total', '--format=csv')

    Write-Host '[2/6] Preparing the project virtual environment'
    if ($previousMinor) {
        $current = 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' | & $BasePython -
        if ($previousMinor -ne $current) {
            throw 'The existing .venv uses another Python minor version. Move that folder out of the checkout and rerun setup.'
        }
    }
    # venv rewrites pyvenv.cfg and activation scripts for this machine and directory.
    Invoke-Checked $BasePython @('-m', 'venv', $Venv)

    Write-Host '[3/6] Installing PyTorch CUDA 12.8 and locked dependencies'
    Invoke-Checked $VenvPython @('-m', 'pip', '--disable-pip-version-check', 'install',
        '--index-url', 'https://download.pytorch.org/whl/cu128',
        'torch==2.8.0+cu128', 'torchaudio==2.8.0+cu128')
    Invoke-Checked $VenvPython @('-m', 'pip', '--disable-pip-version-check', 'install',
        '-r', (Join-Path $Root 'requirements.txt'))
    Invoke-Checked $VenvPython @('-m', 'pip', 'check')

    $ModelsDir = Join-Path $Root 'models'
    $v4Path = Join-Path $ModelsDir 'song-mms-v4.pt'
    $v5Path = Join-Path $ModelsDir 'song-mms-v5-ja.pt'
    if ($DownloadModels) {
        if (-not $HfRepo) { throw "Specify a verified licensed Hugging Face repository with -HfRepo; model weights are not bundled." }
        Write-Host "[3.5/6] Downloading pretrained aligner weights from HuggingFace ($HfRepo)"
        New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
        $dlScript = @"
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id = os.environ["KTV_SETUP_HF_REPO"]
models_dir = Path(os.environ["KTV_SETUP_MODELS_DIR"])
for fname in ("song-mms-v4.pt", "song-mms-v5-ja.pt"):
    dest = models_dir / fname
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Already present: {dest.name} ({dest.stat().st_size:,} bytes)")
        continue
    print(f"Downloading {fname} from {repo_id} ...")
    hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(models_dir))
    print(f"Saved: {dest} ({dest.stat().st_size:,} bytes)")
"@
        $env:KTV_SETUP_HF_REPO = $HfRepo
        $env:KTV_SETUP_MODELS_DIR = $ModelsDir
        try {
            $dlScript | & $VenvPython -X utf8 - | Out-Host
            if ($LASTEXITCODE -ne 0) {
                Write-Host "WARNING: HuggingFace model download failed (repo=$HfRepo). Place song-mms-v4.pt and song-mms-v5-ja.pt in models/ manually or rerun with -HfRepo <owner/repo>."
            }
        } finally {
            Remove-Item Env:KTV_SETUP_HF_REPO -ErrorAction SilentlyContinue
            Remove-Item Env:KTV_SETUP_MODELS_DIR -ErrorAction SilentlyContinue
        }
    }

    Write-Host '[4/6] Checking CUDA, model and bundled tools'
    $check = @"
import importlib.metadata
import re
import subprocess
import sys

import torch
import torchaudio
import ktv_pipeline as ktv

errors = []
if torch.version.cuda != "12.8" or not torch.cuda.is_available():
    errors.append("CUDA 12.8 unavailable. Check the NVIDIA driver and the cu128 wheels.")
else:
    print(f"torch {torch.__version__}; torchaudio {torchaudio.__version__}; GPU {torch.cuda.get_device_name(0)}")
    if torch.ones(1, device="cuda").item() != 1:
        errors.append("CUDA tensor self-test failed.")

model = ktv.resolve_aligner_checkpoint()
if model is None:
    print("NOTE: no optional fine-tuned checkpoint installed; supplied-timing mode works and baseline alignment requires separately available upstream weights.")
elif model.stat().st_size == 0:
    errors.append(f"Empty checkpoint: {model.name}.")
else:
    if model != ktv.DEFAULT_ALIGNER_CKPT.resolve():
        print(f"WARNING: {ktv.DEFAULT_ALIGNER_CKPT.name} missing, using fallback.")
    print(f"Aligner checkpoint: {model.name} ({model.stat().st_size:,} bytes)")

def inspect(tool, *args):
    result = subprocess.run([tool, *args], cwd=ktv.PROJECT_ROOT, check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", timeout=20)
    return result.stdout

for name, option in (("ffmpeg", "-version"), ("ffprobe", "-version"), ("biliup", "--version")):
    tool = ktv.bundled_tool(name)
    if not tool:
        errors.append(f"Missing bin/{name}.exe.")
        continue
    try:
        print(f"{tool}: {inspect(tool, option).splitlines()[0]}")
        if name == "ffmpeg":
            if not re.search(r"\blibx264\b", inspect(tool, "-hide_banner", "-encoders")):
                errors.append("bin/ffmpeg.exe lacks the libx264 encoder.")
            if not re.search(r"^\s*\S+\s+ass\s", inspect(tool, "-hide_banner", "-filters"), re.M):
                errors.append("bin/ffmpeg.exe lacks the libass subtitle filter.")
    except (IndexError, OSError, subprocess.SubprocessError) as exc:
        errors.append(f"bin/{name}.exe could not run: {exc}")

runtime_args = ktv.ytdlp_runtime_args()
runtime_ok = False
for spec in runtime_args[2::2]:
    name, _, exe = spec.partition(":")
    minimum = (2, 3) if name == "deno" else (22, 0)
    try:
        version = inspect(exe, "--version").splitlines()[0]
        match = re.search(r"(\d+)\.(\d+)", version)
        if match and tuple(map(int, match.groups())) >= minimum:
            runtime_ok = True
            print(f"{exe}: {version}")
    except (IndexError, OSError, subprocess.SubprocessError) as exc:
        print(f"Could not verify {name}: {exc}")
if not runtime_ok:
    errors.append("Missing a supported JS runtime. Copy bin/deno.exe (2.3+) or install Node.js 22+.")
print(f"yt-dlp {importlib.metadata.version('yt-dlp')}; yt-dlp-ejs {importlib.metadata.version('yt-dlp-ejs')}")
if not (ktv._WIN_FONTS / "simhei.ttf").is_file():
    print("Font note: install the Windows Simplified Chinese supplemental fonts for the default SimHei layout.")
for message in errors:
    print(f"[ERROR] {message}")
sys.exit(bool(errors))
"@
    $check | & $VenvPython -X utf8 - | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw 'Production self-check failed. See the messages above and PORTABLE_SETUP.md.'
    }

    Write-Host '[5/6] Preparing .env'
    $envFile = Join-Path $Root '.env'
    if (-not (Test-Path -LiteralPath $envFile)) {
        Copy-Item -LiteralPath (Join-Path $Root '.env.example') -Destination $envFile
    }

    Write-Host '[6/6] Running pytest'
    Invoke-Checked $VenvPython @('-m', 'pytest', '-q')
    Write-Host "Setup passed. Report: $Report"
}
catch {
    Write-Host "Setup failed: $($_.Exception.Message)"
    Write-Host "Report: $Report"
    exit 1
}
finally {
    if ($startedTranscript) {
        Stop-Transcript | Out-Host
    }
    [Console]::OutputEncoding = $originalEncoding
    Pop-Location
}
