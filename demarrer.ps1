# Démarre MaintiDoc : les deux serveurs MCP puis l'application Streamlit.
# Ctrl+C arrête l'application et les serveurs.
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$modules = @("src.serveurs_mcp.equipements", "src.serveurs_mcp.rag_sav")
# Le bot Telegram ne démarre que si sa clé est renseignée dans .env.
if ((Test-Path .env) -and (Select-String -Path .env -Pattern '^\s*TELEGRAM_TOKEN\s*=\s*[^\s#]' -Quiet)) { $modules += "src.messagerie.telegram" }

$serveurs = foreach ($module in $modules) {
    Start-Process $python -ArgumentList "-m", $module -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
}

try {
    & $python -m streamlit run app.py
}
finally {
    # /T arrête aussi le processus enfant créé par le python.exe du venv.
    foreach ($serveur in $serveurs) { taskkill /PID $serveur.Id /T /F | Out-Null }
}
