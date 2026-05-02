Remove-Item -Path data/scraped/* -Force
Get-ChildItem -Path data/chunks | Where-Object { $_.Name -ne 'chunk.json' } | Remove-Item -Force
Remove-Item -Path chunks3.json -Force
