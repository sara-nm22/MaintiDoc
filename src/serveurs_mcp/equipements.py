"""C.1 — Serveur MCP qui expose deux tools via le transport streamable-http.

    .\\.venv\\Scripts\\python.exe -m src.serveurs_mcp.equipements
    -> http://127.0.0.1:24000/mcp

Test avec l'inspecteur MCP (Node.js requis) :
    npx @modelcontextprotocol/inspector
    Transport : Streamable HTTP, URL : http://127.0.0.1:24000/mcp
"""

import json
import os
from datetime import date, timedelta
from pathlib import Path

from mcp.server.mcpserver import MCPServer

HOTE = os.getenv("MCP_HOTE", "127.0.0.1")
PORT = int(os.getenv("MCP_PORT", "24000"))

mcp = MCPServer(name="maintidoc-mcp")

FICHES = Path(__file__).resolve().parents[2] / "data" / "equipements.json"
EQUIPEMENTS = json.loads(FICHES.read_text(encoding="utf-8"))


@mcp.tool()
def consulter_equipement(reference: str) -> dict:
    """Retourne la fiche d'un équipement (type, site, dernier entretien) à partir de sa référence, par ex. PX-200."""
    fiche = EQUIPEMENTS.get(reference.strip().upper())
    if fiche is None:
        return {"erreur": f"Référence inconnue : {reference}", "references_connues": sorted(EQUIPEMENTS)}
    return {"reference": reference.upper(), **fiche}


@mcp.tool()
def prochain_entretien(reference: str) -> dict:
    """Calcule la date du prochain entretien d'un équipement et indique s'il est en retard."""
    fiche = EQUIPEMENTS.get(reference.strip().upper())
    if fiche is None:
        return {"erreur": f"Référence inconnue : {reference}"}
    prochain = date.fromisoformat(fiche["dernier_entretien"]) + timedelta(days=fiche["intervalle_jours"])
    return {
        "reference": reference.upper(),
        "prochain_entretien": prochain.isoformat(),
        "en_retard": prochain < date.today(),
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host=HOTE, port=PORT)
