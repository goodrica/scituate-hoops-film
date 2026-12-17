$desktop = [Environment]::GetFolderPath('Desktop')
$lnk = Join-Path $desktop 'Basketball Film Studio.lnk'
$s = New-Object -ComObject WScript.Shell
$sc = $s.CreateShortcut($lnk)
$sc.TargetPath = 'E:\AI-Projects\Mistral\Basketball\basketball_film.bat'
$sc.WorkingDirectory = 'E:\AI-Projects\Mistral\Basketball'
$sc.IconLocation = 'shell32.dll,4'
$sc.Description = 'Basketball Film Studio - auto-update, chunk new film, seed, analyze'
$sc.Save()
Write-Output "shortcut created: $lnk"
