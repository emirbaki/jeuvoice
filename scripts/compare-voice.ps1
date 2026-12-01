# Measures the Phase 5 criteria 2, 3 and 4 for s1, s2 and s3 (work package WP-2).
#
# The Rust example renders each script `Runs` times after one warm-up and writes the medians and
# the WAVs to target\compare\voice. The Python engine renders the same scripts in its own process
# through the engine's own path (fp16 on the GPU) and writes engine_<id>.wav. Both processes run
# one at a time, so each one owns the card. The script samples the used video memory of the whole
# card every 100 ms and reports the peak minus the idle value (WDDM has no per-process value).
#
#   powershell -ExecutionPolicy Bypass -File scripts\compare-voice.ps1 [-Runs 5]
#
# The Python side writes engine.json with "skipped": true when the venv or the model folder is
# missing. The script then prints a skip message and still prints the Rust numbers.

param(
    [int]$Runs = 5
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$out = Join-Path $repo 'target\compare\voice'
$exe = Join-Path $repo 'target\release\examples\compare_voice.exe'
$python = Join-Path $repo 'engine\.venv\Scripts\python.exe'
$tool = Join-Path $repo 'tools\reference\compare_voice_reference.py'

# The criteria of the plan.
$SpeedLimitS = 3.0
$VramLimitMiB = 2200
# Criterion 4, rule A2 (the median of three seeds). The duration is the raw wave, so the
# frame counts must be equal. The finished duration after the trim is information only.
$A2RmsLimitDb = 1.0

# The criteria file is UTF-8 without a BOM. PowerShell 5.1 writes UTF-16 with a BOM from
# Out-File and Tee-Object, and a tool that greps the file then finds nothing. Every line goes to
# the console and to this list, and Write-Criteria writes the list once at the end.
$script:Report = New-Object System.Collections.Generic.List[string]

function Write-Report {
    param([string]$Line = '')
    Write-Host $Line
    [void]$script:Report.Add($Line)
}

function Add-File {
    # Copy a child process log into the report, line by line.
    param([string]$Path)
    if (-not (Test-Path $Path)) { return }
    foreach ($line in Get-Content -Path $Path) { Write-Report $line }
}

function Write-Criteria {
    $path = Join-Path $out 'criteria-final.txt'
    $text = ($script:Report -join "`r`n") + "`r`n"
    [IO.File]::WriteAllText($path, $text, [Text.UTF8Encoding]::new($false))
    Write-Host "criteria written to $path (UTF-8, no BOM)"
}

# A stopped run still writes the lines it has, so the reason stays on disk.
trap {
    Write-Report "run stopped: $_"
    Write-Criteria
    break
}

function Get-GpuSample {
    # One call for the memory and the state, so the sample stays near 100 ms.
    # A busy driver sometimes answers with an error line; return nothing then.
    $ErrorActionPreference = 'Continue'
    $line = (& nvidia-smi --query-gpu=memory.used,clocks.sm,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if (-not $line) { return $null }
    $parts = $line.Trim() -split ',\s*'
    if ($parts.Count -lt 4 -or $parts[0] -notmatch '^\d+$' -or $parts[1] -notmatch '^\d+$') { return $null }
    return [pscustomobject]@{
        MiB   = [int]$parts[0]
        Clock = [int]$parts[1]
        Temp  = [int]$parts[2]
        Power = [double]$parts[3]
    }
}

function Get-IdleSample {
    # A driver hiccup must not stop a run: try a few times, then report the card as unknown.
    for ($i = 0; $i -lt 10; $i++) {
        $s = Get-GpuSample
        if ($s) { return $s }
        Start-Sleep -Milliseconds 300
    }
    Write-Report 'warning: nvidia-smi gave no sample; memory is reported as 0'
    return [pscustomobject]@{ MiB = 0; Clock = 0; Temp = 0; Power = 0.0 }
}

function Invoke-Measured {
    param([string]$File, [string[]]$Arguments, [string]$Log, [string]$Err)
    # Let the card settle after the last process, then take the idle value.
    Start-Sleep -Seconds 2
    $idleSample = Get-IdleSample
    $idle = $idleSample.MiB
    $p = Start-Process -FilePath $File -ArgumentList $Arguments -NoNewWindow -PassThru -RedirectStandardOutput $Log -RedirectStandardError $Err
    # Read the handle now: without it, ExitCode stays empty after the process ends.
    $null = $p.Handle
    $peak = $idle
    $tempMax = $idleSample.Temp
    $clockMin = $idleSample.Clock
    $clockMax = $idleSample.Clock
    while (-not $p.HasExited) {
        $s = Get-GpuSample
        if ($s) {
            if ($s.MiB -gt $peak) { $peak = $s.MiB }
            if ($s.Temp -gt $tempMax) { $tempMax = $s.Temp }
            if ($s.Clock -gt $clockMax) { $clockMax = $s.Clock }
            if ($s.Clock -lt $clockMin) { $clockMin = $s.Clock }
        }
        Start-Sleep -Milliseconds 100
    }
    $p.WaitForExit()
    return [pscustomobject]@{
        ExitCode = $p.ExitCode
        Idle     = $idle
        Peak     = $peak
        Above    = $peak - $idle
        TempMax  = $tempMax
        ClockMin = $clockMin
        ClockMax = $clockMax
    }
}

Write-Report 'building the Rust example ...'
New-Item -ItemType Directory -Force $out | Out-Null
$buildLog = Join-Path $out 'build.txt'
# The build prints warnings on stderr; keep them in a log so they do not look like a failure.
$previous = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$env:CARGO_INCREMENTAL = '0'
& (Join-Path $repo 'scripts\cargo.cmd') oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example compare_voice 2>&1 | Out-File -FilePath $buildLog -Encoding utf8
$buildCode = $LASTEXITCODE
$ErrorActionPreference = $previous
if ($buildCode -ne 0) {
    Add-File $buildLog
    throw "the build of compare_voice failed (exit $buildCode)"
}
if (-not (Test-Path $exe)) { throw "the example is missing: $exe" }
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"

Write-Report ''
Write-Report "machine: $((& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader).Trim())"

Write-Report ''
Write-Report "Rust service render, $Runs timed runs per script ..."
$rust = Invoke-Measured -File $exe -Arguments @("$Runs", "`"$out`"") -Log (Join-Path $out 'rust-render.txt') -Err (Join-Path $out 'rust-render.err')
Add-File (Join-Path $out 'rust-render.txt')
if ($rust.ExitCode -ne 0) {
    Add-File (Join-Path $out 'rust-render.err')
    throw "the Rust render failed (exit $($rust.ExitCode))"
}

Write-Report ''
$engine = $null
$engineSkipped = $true
$engineReason = 'the Python engine venv is missing'
if (Test-Path $python) {
    Write-Report "Python engine render, $Runs timed runs per script ..."
    # The Rust example loads the preset's LoRA adapter, so the engine must load it too.
    $adapter = Join-Path $env:APPDATA 'Jeu\JeuVoice\data\models\emirbakid__jeuvoice-omnivoice-tr2'
    $engineArgs = @('-I', "`"$tool`"", '--out', "`"$out`"", '--runs', "$Runs")
    if (Test-Path (Join-Path $adapter 'adapter_config.json')) { $engineArgs += @('--adapter', "`"$adapter`"") }
    $engine = Invoke-Measured -File $python -Arguments $engineArgs -Log (Join-Path $out 'engine-run.txt') -Err (Join-Path $out 'engine-run.err')
    Add-File (Join-Path $out 'engine-run.txt')
    if ($engine.ExitCode -ne 0) {
        Add-File (Join-Path $out 'engine-run.err')
        Write-Report "the Python render failed (exit $($engine.ExitCode)); the sound table has no engine wave"
    }
} else {
    Write-Report "skip the Python render: $engineReason"
}

$rustJson = Join-Path $out 'rust.json'
if (-not (Test-Path $rustJson)) { throw "the Rust summary is missing: $rustJson" }
$rustData = Get-Content $rustJson -Raw | ConvertFrom-Json

$engineJson = Join-Path $out 'engine.json'
$engineData = $null
if (Test-Path $engineJson) {
    $engineData = Get-Content $engineJson -Raw | ConvertFrom-Json
    if ($engineData.skipped) {
        $engineReason = $engineData.reason
    } else {
        $engineSkipped = $false
    }
}
if ($engineSkipped) {
    Write-Report "skip the Python render: $engineReason"
}

# Criterion 2: the speed, warm.
Write-Report ''
Write-Report "Criterion 2: end to end, warm, s1 at $SpeedLimitS s or less"
Write-Report ('{0,-8} {1,10} {2,10} {3,10} {4,14} {5,7}' -f 'script', 'total s', 'token s', 'decoder s', 'frames/target', 'state')
$speedOk = $true
$s1Total = $null
foreach ($row in $rustData.scripts) {
    $ok = $row.total_median_s -le $SpeedLimitS
    if ($row.id -eq 's1') { $s1Total = $row.total_median_s; $speedOk = $ok }
    Write-Report ('{0,-8} {1,10:N2} {2,10:N2} {3,10:N2} {4,14} {5,7}' -f $row.id, $row.total_median_s, $row.token_median_s, $row.decode_median_s, "$($row.frames)/$($row.target_len)", $(if ($ok) { 'pass' } else { 'FAIL' }))
}
Write-Report ("criterion 2: {0} (s1 median {1:N2} s against {2:N1} s)" -f $(if ($speedOk) { 'PASS' } else { 'FAIL' }), $s1Total, $SpeedLimitS)

# Criterion 3: the video memory above idle.
Write-Report ''
Write-Report "Criterion 3: video memory at $VramLimitMiB MiB or less above idle during a render"
$vramOk = $rust.Above -le $VramLimitMiB
Write-Report ("rust    peak {0} MiB, idle {1} MiB, above idle {2} MiB  {3}" -f $rust.Peak, $rust.Idle, $rust.Above, $(if ($vramOk) { 'pass' } else { 'FAIL' }))
if ($null -ne $engine) {
    Write-Report ("engine  peak {0} MiB, idle {1} MiB, above idle {2} MiB  (reference)" -f $engine.Peak, $engine.Idle, $engine.Above)
}
Write-Report ("criterion 3: {0} ({1} MiB above idle against {2} MiB)" -f $(if ($vramOk) { 'PASS' } else { 'FAIL' }), $rust.Above, $VramLimitMiB)

# Criterion 4, rule A2: the median of the three seeds (42, 43 and 44) of each side.
Write-Report ''
Write-Report "Criterion 4 (A2): median of seeds 42, 43 and 44; equal frames (the raw duration) and RMS within $A2RmsLimitDb dB. The finished duration (dur %) is information only."
Write-Report ('{0,-8} {1,8} {2,8} {3,8} {4,9} {5,9} {6,8} {7,10} {8,10} {9,7}' -f 'script', 'rust s', 'engine s', 'dur %', 'rust RMS', 'engine RMS', 'RMS dB', 'rust crest', 'engine crest', 'state')
$swapJson = Join-Path $out 'swap.json'
$swapData = $null
$swapA2 = $null
if (Test-Path $swapJson) {
    $swapData = Get-Content $swapJson -Raw | ConvertFrom-Json
    if (-not $swapData.skip -and $null -ne $swapData.a2) { $swapA2 = $swapData.a2 }
}
$a2Rows = 0
$a2Pass = 0
$a2Ok = $true
if ($null -eq $swapA2) {
    $a2Reason = if ($null -ne $swapData -and $swapData.reason) { $swapData.reason } else { 'the swap table did not run' }
    foreach ($row in $rustData.scripts) {
        Write-Report ('{0,-8} {1,8:N2} {2,8} {3,8} {4,9:N2} {5,9} {6,8} {7,10:N2} {8,10} {9,7}' -f $row.id, $row.seed_medians.audio_s, '-', '-', $row.seed_medians.rms_db, '-', '-', $row.seed_medians.crest, '-', 'skip')
    }
    Write-Report "criterion 4 (A2): skip ($a2Reason)"
} else {
    foreach ($r in $swapA2.scripts) {
        $a2Rows = $a2Rows + 1
        if ($r.pass) { $a2Pass = $a2Pass + 1 } else { $a2Ok = $false }
        Write-Report ('{0,-8} {1,8:N2} {2,8:N2} {3,8} {4,9:N2} {5,9:N2} {6,8} {7,10:N2} {8,10:N2} {9,7}' -f $r.id, $r.duration_s_rust, $r.duration_s_engine, $r.duration_pct.ToString('+0.00;-0.00;0.00'), $r.rms_db_rust, $r.rms_db_engine, $r.rms_db.ToString('+0.00;-0.00;0.00'), $r.crest_rust, $r.crest_engine, $(if ($r.pass) { 'pass' } else { 'FAIL' }))
    }
}

# The frame count is its own row: a frame difference moves the duration, so it must be exact.
Write-Report ''
Write-Report 'Frame count against the engine'
Write-Report ('{0,-8} {1,16} {2,16} {3,7}' -f 'script', 'rust frames', 'engine frames', 'state')
$frameRows = 0
$frameOk = $true
foreach ($row in $rustData.scripts) {
    $id = $row.id
    $rustFrames = @($row.seeds | ForEach-Object { [int]$_.frames })
    $engineFrames = @()
    if (-not $engineSkipped) {
        $engineRow = $engineData.scripts | Where-Object { $_.id -eq $id }
        if ($null -ne $engineRow) { $engineFrames = @($engineRow.seeds | ForEach-Object { [int]$_.frames }) }
    }
    if ($engineFrames.Count -eq 0) {
        Write-Report ('{0,-8} {1,16} {2,16} {3,7}' -f $id, ($rustFrames -join '/'), '-', 'skip')
        continue
    }
    $frameRows = $frameRows + 1
    $equal = (($rustFrames | Sort-Object -Unique) -join ',') -eq (($engineFrames | Sort-Object -Unique) -join ',')
    if (-not $equal) { $frameOk = $false }
    Write-Report ('{0,-8} {1,16} {2,16} {3,7}' -f $id, ($rustFrames -join '/'), ($engineFrames -join '/'), $(if ($equal) { 'pass' } else { 'FAIL' }))
}
if ($frameRows -eq 0) {
    Write-Report 'frames: skip (the engine frames are missing)'
} else {
    Write-Report ("frames: {0} ({1} of {2} scripts equal)" -f $(if ($frameOk) { 'PASS' } else { 'FAIL' }), $(if ($frameOk) { $frameRows } else { $frameRows - 1 }), $frameRows)
}

if ($null -ne $swapA2) {
    $framesNote = if ($frameRows -eq 0) { 'frames unknown' } elseif ($frameOk) { 'frames equal' } else { 'frames differ' }
    Write-Report ("criterion 4 (A2): {0} ({1} of {2} scripts with equal frames and the RMS inside 1 dB; {3}; the ear check is open)" -f $(if ($a2Ok -and $frameOk) { 'PASS' } else { 'FAIL' }), $a2Pass, $a2Rows, $framesNote)
}

Write-Report ''
Write-Report "WAV pairs in $out for the ear check: rust_<id>.wav against engine_<id>.wav."
Write-Report ("machine state of the rust run: clock {0}-{1} MHz, temperature up to {2} C" -f $rust.ClockMin, $rust.ClockMax, $rust.TempMax)
if ($null -ne $engine) {
    Write-Report ("machine state of the engine run: clock {0}-{1} MHz, temperature up to {2} C" -f $engine.ClockMin, $engine.ClockMax, $engine.TempMax)
}

Write-Criteria
