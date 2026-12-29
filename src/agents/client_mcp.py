"""Client MCP (SDK mcp v2, transport streamable-http) et conversion des tools MCP en tools LangChain.

Même approche que le dépôt de référence agent-rag-as-tool-mcp-v2 : la session MCP reste
ouverte pendant toute l'exécution de l'agent, et chaque tool distant devient un
StructuredTool asynchrone qui appelle client.call_tool().

    async with outils_mcp("http://127.0.0.1:24000/mcp") as outils:
        agent = create_agent(model, tools=outils)
"""

import json
from contextlib import asynccontextmanager

from langchain_core.tools import StructuredTool
from mcp import Client


def normaliser(arguments, schema):
    """Les petits modèles envoient parfois {"type": "string", "value": "..."} au lieu de la valeur."""
    proprietes = schema.get("properties", {})
    propres = {}
    for nom, valeur in arguments.items():
        if isinstance(valeur, dict) and "value" in valeur and proprietes.get(nom, {}).get("type") != "object":
            valeur = valeur["value"]
        propres[nom] = valeur
    return propres


def convertir_outil(client, outil):
    async def appeler(**arguments) -> str:
        arguments = normaliser(arguments, outil.input_schema)
        resultat = await client.call_tool(outil.name, arguments=arguments)
        if resultat.is_error:
            raise RuntimeError(f"Échec de {outil.name} : {resultat.content}")
        contenu = resultat.structured_content
        if contenu is None:
            textes = [bloc.text for bloc in resultat.content if getattr(bloc, "type", "") == "text"]
            return "\n".join(textes)
        if isinstance(contenu, dict) and set(contenu) == {"result"}:
            contenu = contenu["result"]  # retour simple (str) encapsulé par le serveur
        return contenu if isinstance(contenu, str) else json.dumps(contenu, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=appeler,
        name=outil.name,
        description=outil.description or outil.name,
        args_schema=outil.input_schema,
    )


@asynccontextmanager
async def outils_mcp(url):
    async with Client(url) as client:
        catalogue = await client.list_tools()
        yield [convertir_outil(client, outil) for outil in catalogue.tools]
