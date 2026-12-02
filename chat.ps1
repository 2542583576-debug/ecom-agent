param(
    [string]$Question = "查订单1001尾号8823",
    [string]$BaseUrl = "http://127.0.0.1:8000"
)

$LastRunIdFile = Join-Path $PSScriptRoot ".last_run_id"

function Save-LastRunId([string]$RunId) {
    if ([string]::IsNullOrWhiteSpace($RunId)) { return }
    try {
        $id = $RunId.Trim()
        [System.IO.File]::WriteAllText(
            $LastRunIdFile, $id, (New-Object System.Text.UTF8Encoding($false)))
    } catch {
        Write-Warning ("run_id 保存失败: " + $_.Exception.Message)
    }
}

function Convert-ToJsonEscapes([string]$value) {
    $sb = New-Object System.Text.StringBuilder
    foreach ($ch in $value.ToCharArray()) {
        $code = [int]$ch
        if ($code -lt 128) {
            [void]$sb.Append($ch)
        } else {
            [void]$sb.Append(('\u{0:X4}' -f $code))
        }
    }
    return $sb.ToString()
}

$body = '{"question":"' + (Convert-ToJsonEscapes $Question) + '"}'

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$wc = New-Object System.Net.WebClient
$wc.Encoding = [System.Text.Encoding]::UTF8
$wc.Headers["Content-Type"] = "application/json; charset=utf-8"

try {
    $raw = $wc.UploadString("$BaseUrl/chat", "POST", $body)
    $obj = $raw | ConvertFrom-Json
    Save-LastRunId -RunId $obj.run_id
    $obj | ConvertTo-Json -Depth 8
    Write-Output ""
    Write-Output ("RUN_ID=" + $obj.run_id)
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
