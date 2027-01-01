"""C.1 — Serveur MCP des équipements (fiche, entretien, historique) via le transport streamable-http.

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

DONNEES = Path(__file__).resolve().parents[2] / "data"
EQUIPEMENTS = json.loads((DONNEES / "equipements.json").read_text(encoding="utf-8"))
INTERVENTIONS = json.loads((DONNEES / "interventions.json").read_text(encoding="utf-8"))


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


@mcp.tool()
def historique_interventions(reference: str, limite: int = 5) -> dict:
    """Retourne les dernières interventions faites sur un équipement (pannes, réparations, entretiens), de la plus récente à la plus ancienne."""
    cle = reference.strip().upper()
    if cle not in EQUIPEMENTS:
        return {"erreur": f"Référence inconnue : {reference}", "references_connues": sorted(EQUIPEMENTS)}
    trouvees = sorted((i for i in INTERVENTIONS if i["reference"] == cle), key=lambda i: i["date"], reverse=True)
    return {"reference": cle, "total": len(trouvees), "interventions": trouvees[: max(1, min(limite, 20))]}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host=HOTE, port=PORT)
