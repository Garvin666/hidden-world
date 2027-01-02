# Q4 isolation runner (ASCII-only on purpose: PS 5.1 parses this file without a BOM).
# Design: NO host bind mounts at all (Docker Desktop WSL2 bind mounts leak host drive
# letters via 9p/drvfs mount metadata). Inputs are baked into a per-run image
# (FROM hw-q4-predict + COPY), /out is a tmpfs, outputs are retrieved via docker cp.
# Enforced flags: --network none --read-only --tmpfs /tmp --tmpfs /out
#                 --cap-drop ALL --security-opt no-new-privileges
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_isolated_predict.ps1 -SelfTest
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_isolated_predict.ps1 -Split both
# Exit codes: 0 = probes passed; 2 = daemon/cli unavailable; 3 = probe failure;
#             4 = image/build failure.
param(
    [switch]$SelfTest,
    [string]$Split = "both",
    [string]$Image = "hw-q4-predict",
    [string]$RunImage = "hw-q4-run",
    [string]$BaseImage = "python:3.12-slim"
)

$ErrorActionPreference = "Continue"   # docker writes progress to stderr; PS5.1 would treat it as terminating. Exit codes are checked explicitly instead.
$here = $PSScriptRoot
$R4 = Split-Path -Parent $here
$sealed = Join-Path $R4 "sealed"
if (-not (Test-Path $sealed)) { New-Item -ItemType Directory -Path $sealed | Out-Null }
$proofPath = Join-Path $sealed "isolation_proof.json"

$docker = $null
$dockerFull = "C:\Program Files\Docker\Docker\resources\bin\docker.exe"
if (Test-Path $dockerFull) { $docker = $dockerFull }
else {
    $cmd = Get-Command docker -ErrorAction SilentlyContinue
    if ($cmd) { $docker = $cmd.Source }
}

function Write-Proof([hashtable]$obj) {
    $obj.generated_at_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $json = $obj | ConvertTo-Json -Depth 6
    Set-Content -Path $proofPath -Value $json -Encoding UTF8
    Write-Host "proof -> $proofPath"
}

if (-not $docker) {
    Write-Proof @{ passed = $false; daemon_running = $false; reason = "docker_cli_not_found"; formal_eval_allowed = $false }
    exit 2
}

$ver = & $docker version --format "{{.Client.Version}}" 2>$null
$null = & $docker info 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker daemon is NOT running. Formal evaluation stays blocked (honest stop at dev)."
    Write-Proof @{
        passed = $false
        daemon_running = $false
        docker_client_version = "$ver"
        reason = "daemon_not_running (owner decision D2 not exercised)"
        formal_eval_allowed = $false
        unlock_command = "Start Docker Desktop; wait for the daemon; then rerun: powershell -NoProfile -ExecutionPolicy Bypass -File isolation\run_isolated_predict.ps1 -SelfTest"
        run_flags_enforced = @("--network none", "--read-only", "--tmpfs /tmp", "--tmpfs /out", "--cap-drop ALL", "--security-opt no-new-privileges")
        mount_policy = "NO bind mounts: inputs baked into per-run image; /out tmpfs; outputs via docker cp (9p/drvfs host-path metadata leak avoided)"
        allowed_inputs = "public inputs, frozen params, sanitized sources (baked :ro into image rootfs)"
        forbidden = @("private/", "truth", "generator", "scorer", "host filesystem", "network")
    }
    exit 2
}

Write-Host "Daemon reachable ($ver). Building images (no-bind-mount design)."

# 1) base image: deps baked at build time (network needed here, once)
& $docker pull $BaseImage 2>&1 | Select-Object -Last 1 | Write-Host
& $docker build -t $Image -f (Join-Path $here "Dockerfile.predict") $here 2>&1 | Select-Object -Last 3 | Write-Host
if ($LASTEXITCODE -ne 0) {
    Write-Proof @{ passed = $false; daemon_running = $true; reason = "image_build_failed"; formal_eval_allowed = $false }
    exit 4
}

# 2) stage: public inputs + frozen params + sanitized sources
$stage = Join-Path $here "_stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Path (Join-Path $stage "in") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $stage "out") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $stage "params") -Force | Out-Null
Set-Content -Path (Join-Path $stage "in\public_sample.jsonl") -Value '{"probe":"public"}' -Encoding ASCII
Set-Content -Path (Join-Path $stage "params\frozen_params.json") -Value '{"public":true}' -Encoding ASCII
Copy-Item (Join-Path $here "probe_inside.py") (Join-Path $stage "params\probe_inside.py")
Copy-Item (Join-Path $here "predict_payload.py") (Join-Path $stage "params\predict_payload.py")

# 3) per-run image: inputs baked, no bind mounts ever
$dockerfile = @"
FROM $Image
COPY in/ /in/
COPY params/ /params/
CMD ["python", "-B", "-X", "utf8", "/params/probe_inside.py"]
"@
Set-Content -Path (Join-Path $stage "Dockerfile") -Value $dockerfile -Encoding ASCII
& $docker build -t $RunImage $stage 2>&1 | Select-Object -Last 3 | Write-Host
if ($LASTEXITCODE -ne 0) {
    Write-Proof @{ passed = $false; daemon_running = $true; reason = "run_image_build_failed"; formal_eval_allowed = $false }
    exit 4
}

# 4) run probes with hard flags; /out is tmpfs (no host path in the container)
$cid = "hwq4-probe-{0}" -f (Get-Date -Format "HHmmss")
& $docker create --name $cid `
    --network none `
    --read-only `
    --tmpfs /tmp `
    --tmpfs /out `
    --cap-drop ALL `
    --security-opt no-new-privileges `
    --log-driver json-file `
    $RunImage | Out-Null
$null = & $docker start -a $cid 2>&1 | Tee-Object -Variable runOut | Out-Null
$exitCode = $LASTEXITCODE
$logs = (& $docker logs $cid 2>&1) -join "`n"

# 5) retrieve /out (tmpfs) via docker cp, then remove container
& $docker cp ("{0}:/out/." -f $cid) (Join-Path $stage "out") 2>&1 | Write-Host
$mounts = (& $docker run --rm --network none --read-only --cap-drop ALL $RunImage cat /proc/mounts 2>&1) -join "`n"
& $docker rm -f $cid 2>&1 | Out-Null

$probeJson = $null
try { $probeJson = $logs | ConvertFrom-Json } catch { }

$passed = ($exitCode -eq 0) -and ($probeJson -ne $null) -and ($probeJson.passed -eq $true)
Write-Proof @{
    passed = $passed
    daemon_running = $true
    docker_client_version = "$ver"
    base_image = "$BaseImage"
    run_image = "$RunImage (inputs baked via COPY; no bind mounts)"
    container_exit_code = $exitCode
    run_flags_enforced = @("--network none", "--read-only", "--tmpfs /tmp", "--tmpfs /out", "--cap-drop ALL", "--security-opt no-new-privileges")
    mount_policy = "NO bind mounts (9p/drvfs host-path metadata leak avoided); outputs via docker cp from tmpfs /out"
    mounts_seen = "$mounts"
    probes = if ($probeJson) { $probeJson.probes } else { $probeJson }
    formal_eval_allowed = $false
    formal_eval_note = "formal eval additionally requires 00-03 dev gates passed and owner D1/D2 sign-off; this file only proves the isolation domain itself"
}
if (-not $passed) { exit 3 }
Write-Host "Isolation probes PASSED (no bind mounts, network none, cap-drop ALL, read-only rootfs)."
exit 0
