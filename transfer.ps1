param(
    [Parameter(Mandatory = $true)][string]$IP,
    [string]$User = "root",
    [int]$Port = 22
)

$target = "${User}@${IP}:/cloud/"

$items = @(
    "D:\SONICS\04_features\feat_mean_64k.7z",
    "D:\SONICS\03_audio\wav24k.7z.001",
    "D:\SONICS\03_audio\wav24k.7z.002",
    "D:\SONICS\00_meta\manifests",
    "D:\SONICS\01_splits",
    "C:\Users\86138\Documents\ChatGPT\AI音乐检测\extract_text.py",
    "C:\Users\86138\Documents\ChatGPT\AI音乐检测\exp4_fusion.py",
    "C:\Users\86138\Documents\ChatGPT\AI音乐检测\exp5_melody.py",
    "C:\Users\86138\Documents\ChatGPT\AI音乐检测\eval_utils.py"
)

Write-Host "Target: $target"
Write-Host "Transferring $($items.Count) items..."
scp -P $Port -r $items $target

if ($LASTEXITCODE -eq 0) {
    Write-Host "Transfer complete."
} else {
    Write-Host "Transfer failed with exit code $LASTEXITCODE"
}
