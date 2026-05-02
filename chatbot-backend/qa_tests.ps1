$env:GROQ_API_KEY = "YOUR_GROQ_API_KEY"
$env:GITHUB_TOKEN = "YOUR_GITHUB_TOKEN"

# T1.2
Write-Output "=== TEST 1.2 ==="
$start = Get-Date
try {
    $response = Invoke-RestMethod -Uri "https://api.groq.com/openai/v1/chat/completions" -Method Post -Headers @{"Authorization"="Bearer $($env:GROQ_API_KEY)"} -ContentType "application/json" -Body '{"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": "Say the word CONNECTED and nothing else."}], "max_tokens": 10, "temperature": 0.0}'
    $elapsed = ((Get-Date) - $start).TotalMilliseconds
    Write-Output "Status: 200"
    Write-Output "Time: $elapsed ms"
    Write-Output "Response: $($response.choices[0].message.content)"
} catch {
    Write-Output "Error: $($_.Exception.Message)"
}

# T1.3
Write-Output "=== TEST 1.3 ==="
for ($i=1; $i -le 3; $i++) {
    $start = Get-Date
    try {
        $response = Invoke-RestMethod -Uri "https://api.groq.com/openai/v1/chat/completions" -Method Post -Headers @{"Authorization"="Bearer $($env:GROQ_API_KEY)"} -ContentType "application/json" -Body '{"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": "Say the word CONNECTED and nothing else."}], "max_tokens": 10, "temperature": 0.0}'
        $elapsed = ((Get-Date) - $start).TotalMilliseconds
        Write-Output "Request ${i}: Status 200, Time $elapsed ms"
    } catch {
        Write-Output "Request ${i}: Error: $($_.Exception.Message)"
    }
}

# T1.4
Write-Output "=== TEST 1.4 ==="
$start = Get-Date
try {
    $response = Invoke-RestMethod -Uri "https://models.inference.ai.azure.com/chat/completions" -Method Post -Headers @{"Authorization"="Bearer $($env:GITHUB_TOKEN)"} -ContentType "application/json" -Body '{"model": "Llama-3.3-70B-Instruct", "messages": [{"role": "user", "content": "Say the word FALLBACK and nothing else."}], "max_tokens": 10, "temperature": 0.0}'
    $elapsed = ((Get-Date) - $start).TotalMilliseconds
    Write-Output "Status: 200"
    Write-Output "Time: $elapsed ms"
    Write-Output "Response: $($response.choices[0].message.content)"
} catch {
    Write-Output "Error: $($_.Exception.Message)"
}

# T2.1
Write-Output "=== TEST 2.1 ==="
$chunks = Get-Content -Raw data\chunks\chunk.json | ConvertFrom-Json
$total = $chunks.Count
$withTier = ($chunks | Where-Object { $_.PSobject.Properties.Match('chunk_tier').Count -gt 0 }).Count
$withoutTier = $total - $withTier
Write-Output "Total chunks: $total"
Write-Output "With chunk_tier: $withTier"
Write-Output "Without chunk_tier: $withoutTier"
$last5 = $chunks | Select-Object -Last 5 | ForEach-Object { $_.chunk_id }
Write-Output "Last 5 IDs: $($last5 -join ', ')"
$ids = $chunks | Select-Object -ExpandProperty chunk_id
Write-Output "chunk_259 exists: $($ids -contains 'chunk_259')"
Write-Output "chunk_260 exists: $($ids -contains 'chunk_260')"
Write-Output "chunk_261 exists: $($ids -contains 'chunk_261')"
Write-Output "chunk_262 exists: $($ids -contains 'chunk_262')"
$chunk_053 = $chunks | Where-Object { $_.chunk_id -eq 'chunk_053' } | Select-Object -First 1
if ($chunk_053) {
    Write-Output "chunk_053 exists: True"
    $hasPhone = ($chunk_053.text -match "1800" -or $chunk_053.text -match "1300" -or $chunk_053.text -match "04" -or $chunk_053.text -match "phone")
    Write-Output "chunk_053 contains phone: $hasPhone"
} else {
    Write-Output "chunk_053 exists: False"
}

# T3.1
Write-Output "=== TEST 3.1 ==="
try {
    $response = Invoke-RestMethod -Uri "http://localhost:8000/api/pipeline/health" -Method Get -TimeoutSec 2
    Write-Output "Status: 200"
    Write-Output "Response: $($response | ConvertTo-Json -Compress)"
} catch {
    Write-Output "Error: $($_.Exception.Message)"
}

# T3.2
Write-Output "=== TEST 3.2 ==="
try {
    $response = Invoke-RestMethod -Uri "http://localhost:8000/api/pipeline/metrics" -Method Get -TimeoutSec 2
    Write-Output "Status: 200"
    Write-Output "Response: $($response | ConvertTo-Json -Compress | %{ $_.Substring(0, [math]::Min($_.Length, 200)) })"
} catch {
    Write-Output "Error: $($_.Exception.Message)"
}
