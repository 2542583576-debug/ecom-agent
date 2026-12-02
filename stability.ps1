# Stability runner: execute the smoke eval N times in independent processes
# and report variance (pass rate, failing case ids, elapsed time, exit code).
# Exit 0 only when every round exits 0; otherwise exit 1.
param(
    [int]$Rounds = 3,
    [switch]$Full
)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$evalScript = Join-Path $root "eval.py"

# Build the Chinese token "pass rate" from code points so this .ps1 stays
# pure ASCII and Windows PowerShell 5.1 parses it regardless of ANSI code page.
$passRateToken = ([string][char]0x901A) + [char]0x8FC7 + [char]0x7387

if (-not (Test-Path $py)) {
    Write-Output "ERROR: missing $py"
    exit 2
}
if (-not (Test-Path $evalScript)) {
    Write-Output "ERROR: missing $evalScript"
    exit 2
}

$modeArgs = @()
if (-not $Full) { $modeArgs = @("--smoke") }

$rows = @()
for ($i = 1; $i -le $Rounds; $i++) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & $py $evalScript @modeArgs 2>&1
    $code = $LASTEXITCODE
    $sw.Stop()

    # Persist raw output so any failure can be reviewed afterwards.
    # 2>&1 may emit ErrorRecord objects, so stringify every line first.
    $tag = if ($Full) { "full" } else { "smoke" }
    $rawPath = Join-Path $root ("stability_{0}_run_{1}.txt" -f $tag, $i)
    $textLines = @($out | ForEach-Object { [string]$_ })
    [System.IO.File]::WriteAllLines($rawPath, $textLines, [System.Text.UTF8Encoding]::new($false))

    $rateLine = "N/A"
    $failIds = @()
    foreach ($item in $out) {
        $s = [string]$item
        if ($s.Contains($passRateToken)) { $rateLine = $s.Trim() }
        if ($s.StartsWith("[FAIL]")) {
            $parts = $s -split '\s+'
            if ($parts.Count -ge 2) { $failIds += $parts[1] }
        }
    }

    $failText = "-"
    if ($failIds.Count -gt 0) { $failText = ($failIds -join ",") }

        $rows += [pscustomobject]@{
        Round    = $i
        PassRate = $rateLine
        FailIds  = $failText
        Seconds  = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        Exit     = $code
        RawFile  = ("stability_{0}_run_{1}.txt" -f $tag, $i)
    }
}

$rows | Format-Table -AutoSize | Out-String | Write-Output

$badCount = @($rows | Where-Object { $_.Exit -ne 0 }).Count
if ($badCount -gt 0) {
    Write-Output ("UNSTABLE: {0}/{1} rounds exited non-zero" -f $badCount, $Rounds)
    exit 1
}
Write-Output ("STABLE: {0}/{0} rounds clean" -f $Rounds)
exit 0
