param(
    [Parameter(Mandatory = $true)][string]$IP,
    [string]$User = "root",
    [int]$Port = 22
)

$stage = "D:\SONICS\_stage"
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$scripts = @(
    "asr_text_extract.py",
    "text_generalization_eval.py",
    "exp5b_melody_ngram.py",
    "exp4_fusion.py",
    "exp5_melody.py",
    "exp3_distort_extract.py",
    "extract_multi_acoustic.py",
    "select_mert_layer.py",
    "eval_utils.py",
    "extract_text.py",
    "distortion_sweep.py",
    "codec_roundtrip.py",
    "artifactbench_extract.py",
    "artifactbench_eval.py",
    "fma_crossdomain.py"
)
$staged = @()
foreach ($s in $scripts) {
    $src = Join-Path $PSScriptRoot $s
    if (-not (Test-Path -LiteralPath $src)) {
        Write-Warning "skip missing: $s"
        continue
    }
    $dst = Join-Path $stage $s
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $staged += $dst
}

if ($staged.Count -eq 0) {
    Write-Error "没有可传输的脚本"
    exit 1
}

$target = "${User}@${IP}:/cloud/sonics/"
Write-Host "Transferring scripts to $target"
scp -P $Port $staged $target

Remove-Item -Recurse -Force $stage
if ($LASTEXITCODE -eq 0) {
    Write-Host "Scripts transferred."
} else {
    Write-Host "Failed with exit code $LASTEXITCODE"
}
