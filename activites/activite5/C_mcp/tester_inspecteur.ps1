# Test du serveur MCP avec @modelcontextprotocol/inspector (mode CLI).
# Prérequis : Node.js et le serveur démarré (python .\activites\activite5\C_mcp\mcp_server.py).
# Interface graphique : npx @modelcontextprotocol/inspector  (Transport « Streamable HTTP », URL ci-dessous).
$url = "http://127.0.0.1:24000/mcp"

Write-Host "== tools/list"
npx -y @modelcontextprotocol/inspector --cli $url --transport http --method tools/list

Write-Host "== tools/call consulter_equipement"
npx -y @modelcontextprotocol/inspector --cli $url --transport http --method tools/call --tool-name consulter_equipement --tool-arg reference=PX-200

Write-Host "== tools/call prochain_entretien"
npx -y @modelcontextprotocol/inspector --cli $url --transport http --method tools/call --tool-name prochain_entretien --tool-arg reference=CMP-7
