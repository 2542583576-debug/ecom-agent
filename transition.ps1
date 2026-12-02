param(
    [Parameter(Mandatory = $true)][string]$TicketId,
    [ValidateSet("processing", "closed")][string]$NextStatus = "processing",
    [string]$Assignee = "",
    [string]$Note = "",
    [string]$BaseUrl = "http://127.0.0.1:8000"
)

# 用 Unicode 转义发送中文，避免 Windows PowerShell 5.1 把请求体编码成 ???。
$statusMap = @{
    processing = "\u5904\u7406\u4e2d"
    closed     = "\u5df2\u5173\u95ed"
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

$parts = @('"next_status":"' + $statusMap[$NextStatus] + '"')
if ($Assignee) { $parts += '"assignee":"' + (Convert-ToJsonEscapes $Assignee) + '"' }
if ($Note) { $parts += '"note":"' + (Convert-ToJsonEscapes $Note) + '"' }
$body = '{' + ($parts -join ',') + '}'

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$wc = New-Object System.Net.WebClient
$wc.Encoding = [System.Text.Encoding]::UTF8
$wc.Headers["Content-Type"] = "application/json; charset=utf-8"

try {
    $raw = $wc.UploadString("$BaseUrl/tickets/$TicketId/transition", "POST", $body)
    $raw | ConvertFrom-Json | ConvertTo-Json -Depth 5
} catch {
    $ex = $_.Exception
    if ($ex -is [System.Management.Automation.MethodInvocationException] -and $ex.InnerException) {
        $ex = $ex.InnerException
    }
    if ($ex.Response) {
        $stream = $ex.Response.GetResponseStream()
        $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
        $reader.ReadToEnd()
    } else {
        $ex.Message
    }
}
