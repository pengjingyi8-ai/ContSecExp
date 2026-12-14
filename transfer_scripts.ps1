param(
    [Parameter(Mandatory = $true)][string]$IP,
    [string]$User = "root",
    [int]$Port = 22
)

$stage = "D:\SONICS\_stage"
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$scripts = @("extract_text.py", "exp4_fusion.py", "exp5_melody.py", "eval_utils.py",
             "extract_multi_acoustic.py", "select_mert_layer.py", "exp3_distort_extract.py")
$staged = @()
foreach ($s in $scripts) {
    $src = Join-Path $PSScriptRoot $s
    $dst = Join-Path $stage $s
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $staged += $dst
}

$target = "${User}@${IP}:/cloud/"
Write-Host "Transferring scripts to $target"
scp -P $Port $staged $target

Remove-Item -Recurse -Force $stage
if ($LASTEXITCODE -eq 0) {
    Write-Host "Scripts transferred."
} else {
    Write-Host "Failed with exit code $LASTEXITCODE"
}
