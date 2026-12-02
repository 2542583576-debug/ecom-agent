param(
    [string]$RunId = "last",
    [string]$BaseUrl = "http://127.0.0.1:8000"
)

$LastRunIdFile = Join-Path $PSScriptRoot ".last_run_id"
$target = $RunId

if ([string]::IsNullOrWhiteSpace($RunId) -or $RunId -ieq "last") {
    if (-not (Test-Path $LastRunIdFile)) {
        Write-Warning "未找到上次运行的 run_id，请先运行 .\chat.ps1，或用 -RunId 显式传入真实 ID。"
        return
    }
    try {
        $saved = [System.IO.File]::ReadAllText($LastRunIdFile)
    } catch {
        Write-Warning ("读取 .last_run_id 失败: " + $_.Exception.Message)
        return
    }
    $saved = $saved.Trim().TrimStart([char]0xFEFF).Trim()
    if ([string]::IsNullOrWhiteSpace($saved)) {
        Write-Warning "未找到上次运行的 run_id，请先运行 .\chat.ps1，或用 -RunId 显式传入真实 ID。"
        return
    }
    if ($saved -notmatch '^[A-Za-z0-9:_-]{1,128}$') {
        Write-Warning "状态文件内容异常，请删除 .last_run_id 后重新运行 .\chat.ps1。"
        return
    }
    $target = $saved
}

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$wc = New-Object System.Net.WebClient
$wc.Encoding = [System.Text.Encoding]::UTF8

try {
    $raw = $wc.DownloadString("$BaseUrl/runs/$target")
    $raw | ConvertFrom-Json | ConvertTo-Json -Depth 8
} catch {
    $ex = $_.Exception
    if ($ex -is [System.Management.Automation.MethodInvocationException] -and $ex.InnerException) {
        $ex = $ex.InnerException
    }
    if ($ex.Response) {
        $reader = New-Object System.IO.StreamReader(
            $ex.Response.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $reader.ReadToEnd()
    } else {
        $ex.Message
    }
}
