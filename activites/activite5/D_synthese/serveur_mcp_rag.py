"""Serveur MCP qui publie l'outil distant rag_multimodal (transport streamable-http).

    .\\.venv\\Scripts\\python.exe .\\activites\\activite5\\D_synthese\\serveur_mcp_rag.py
    -> http://127.0.0.1:24001/mcp
"""

import os
import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer
from pydantic import Field

import rag_multimodal as agent_rag

HOTE = os.getenv("MCP_HOTE", "127.0.0.1")
PORT = int(os.getenv("MCP_RAG_PORT", "24001"))
mcp = MCPServer(name="sav-rag-multimodal")


@mcp.tool()
def rag_multimodal(
    question: Annotated[str, Field(description="Question du client, en texte")],
    image_ref: Annotated[str | None, Field(description="Référence de la photo jointe, ex. img_px200_01")] = None,
) -> str:
    """Répond à une question de dépannage à partir des manuels des appareils (passages et figures).
    image_ref : référence facultative de la photo de l'écran fournie par le client (ex. img_px200_01).
    Retourne une réponse sourcée."""
    return agent_rag.repondre(question, image_ref)


if __name__ == "__main__":
    print("Préchargement des index…")
    agent_rag.index_passages()
    agent_rag.index_figures()
    mcp.run(transport="streamable-http", host=HOTE, port=PORT)
