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
$DurationLimitPct = 2.0
$RmsLimitDb = 1.0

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
    Write-Host 'warning: nvidia-smi gave no sample; memory is reported as 0'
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

Write-Host 'building the Rust example ...'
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
    Get-Content $buildLog
    throw "the build of compare_voice failed (exit $buildCode)"
}
if (-not (Test-Path $exe)) { throw "the example is missing: $exe" }
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"

Write-Host ''
Write-Host "machine: $((& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader).Trim())"

Write-Host ''
Write-Host "Rust service render, $Runs timed runs per script ..."
$rust = Invoke-Measured -File $exe -Arguments @("$Runs", "`"$out`"") -Log (Join-Path $out 'rust-render.txt') -Err (Join-Path $out 'rust-render.err')
Get-Content (Join-Path $out 'rust-render.txt')
if ($rust.ExitCode -ne 0) {
    Get-Content (Join-Path $out 'rust-render.err')
    throw "the Rust render failed (exit $($rust.ExitCode))"
}

Write-Host ''
$engine = $null
$engineSkipped = $true
$engineReason = 'the Python engine venv is missing'
if (Test-Path $python) {
    Write-Host "Python engine render, $Runs timed runs per script ..."
    $engine = Invoke-Measured -File $python -Arguments @('-I', "`"$tool`"", '--out', "`"$out`"", '--runs', "$Runs") -Log (Join-Path $out 'engine-run.txt') -Err (Join-Path $out 'engine-run.err')
    Get-Content (Join-Path $out 'engine-run.txt')
    if ($engine.ExitCode -ne 0) {
        Get-Content (Join-Path $out 'engine-run.err')
        Write-Host "the Python render failed (exit $($engine.ExitCode)); the sound table has no engine wave"
    }
} else {
    Write-Host "skip the Python render: $engineReason"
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
    Write-Host "skip the Python render: $engineReason"
}

# Criterion 2: the speed, warm.
Write-Host ''
Write-Host "Criterion 2: end to end, warm, s1 at $SpeedLimitS s or less"
Write-Host ('{0,-8} {1,10} {2,10} {3,10} {4,14} {5,7}' -f 'script', 'total s', 'token s', 'decoder s', 'frames/target', 'state')
$speedOk = $true
$s1Total = $null
foreach ($row in $rustData.scripts) {
    $ok = $row.total_median_s -le $SpeedLimitS
    if ($row.id -eq 's1') { $s1Total = $row.total_median_s; $speedOk = $ok }
    Write-Host ('{0,-8} {1,10:N2} {2,10:N2} {3,10:N2} {4,14} {5,7}' -f $row.id, $row.total_median_s, $row.token_median_s, $row.decode_median_s, "$($row.frames)/$($row.target_len)", $(if ($ok) { 'pass' } else { 'FAIL' }))
}
Write-Host ("criterion 2: {0} (s1 median {1:N2} s against {2:N1} s)" -f $(if ($speedOk) { 'PASS' } else { 'FAIL' }), $s1Total, $SpeedLimitS)

# Criterion 3: the video memory above idle.
Write-Host ''
Write-Host "Criterion 3: video memory at $VramLimitMiB MiB or less above idle during a render"
$vramOk = $rust.Above -le $VramLimitMiB
Write-Host ("rust    peak {0} MiB, idle {1} MiB, above idle {2} MiB  {3}" -f $rust.Peak, $rust.Idle, $rust.Above, $(if ($vramOk) { 'pass' } else { 'FAIL' }))
if ($null -ne $engine) {
    Write-Host ("engine  peak {0} MiB, idle {1} MiB, above idle {2} MiB  (reference)" -f $engine.Peak, $engine.Idle, $engine.Above)
}
Write-Host ("criterion 3: {0} ({1} MiB above idle against {2} MiB)" -f $(if ($vramOk) { 'PASS' } else { 'FAIL' }), $rust.Above, $VramLimitMiB)

# Criterion 4: the sound.
Write-Host ''
Write-Host "Criterion 4: duration within $DurationLimitPct percent and RMS within $RmsLimitDb dB"
Write-Host ('{0,-8} {1,8} {2,8} {3,11} {4,9} {5,10} {6,10} {7,7}' -f 'script', 'rust s', 'engine s', 'duration %', 'rms dB', 'lead sil s', 'trail sil s', 'state')
$soundOk = $true
$soundRows = 0
$soundPass = 0
foreach ($row in $rustData.scripts) {
    $id = $row.id
    $engineWav = Join-Path $out "engine_$id.wav"
    $rustWav = Join-Path $out "rust_$id.wav"
    if ($engineSkipped -or -not (Test-Path $engineWav)) {
        Write-Host ('{0,-8} {1,8:N2} {2,8} {3,11} {4,9} {5,10} {6,10} {7,7}' -f $id, $row.audio_s, '-', '-', '-', '-', '-', 'skip')
        continue
    }
    $json = & $exe @('compare', $rustWav, $engineWav)
    if ($LASTEXITCODE -ne 0) { throw "the comparison of $id failed" }
    $c = $json | ConvertFrom-Json
    $ok = $c.duration_ok -and $c.rms_ok
    if (-not $ok) { $soundOk = $false } else { $soundPass = $soundPass + 1 }
    $soundRows = $soundRows + 1
    Write-Host ('{0,-8} {1,8:N2} {2,8:N2} {3,11:N2} {4,9:N2} {5,10:N3} {6,10:N3} {7,7}' -f $id, $c.candidate.seconds, $c.reference.seconds, $c.duration_pct, $c.rms_db, $c.candidate.lead_silence, $c.candidate.trail_silence, $(if ($ok) { 'pass' } else { 'FAIL' }))
    Write-Host ('         engine lead {0:N3} s, trail {1:N3} s; RMS {2:N2} dBFS against {3:N2} dBFS' -f $c.reference.lead_silence, $c.reference.trail_silence, $c.candidate.rms_db, $c.reference.rms_db)
}
if ($soundRows -eq 0) {
    Write-Host "criterion 4: skip ($engineReason)"
} else {
    Write-Host ("criterion 4: {0} ({1} of {2} scripts inside both limits; the ear check is open)" -f $(if ($soundOk) { 'PASS' } else { 'FAIL' }), $soundPass, $soundRows)
}

Write-Host ''
Write-Host "WAV pairs in $out for the ear check: rust_<id>.wav against engine_<id>.wav."
Write-Host ("machine state of the rust run: clock {0}-{1} MHz, temperature up to {2} C" -f $rust.ClockMin, $rust.ClockMax, $rust.TempMax)
if ($null -ne $engine) {
    Write-Host ("machine state of the engine run: clock {0}-{1} MHz, temperature up to {2} C" -f $engine.ClockMin, $engine.ClockMax, $engine.TempMax)
}
