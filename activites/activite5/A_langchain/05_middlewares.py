"""A.5 — Middlewares d'agent LangChain.

Usage : python 05_middlewares.py [dynamic_model|dynamic_prompt|tool_errors|guardrails|hitl|tout]

- dynamic_model  : choisit le modèle selon le contexte d'exécution (test / prod).
- dynamic_prompt : adapte le prompt système au rôle de l'utilisateur.
- tool_errors    : transforme l'exception d'un tool en message renvoyé au modèle.
- guardrails     : filtre déterministe de mots interdits + masquage des données personnelles (PII).
- hitl           : Human In The Loop, validation humaine avant un tool sensible.
"""

import sys
from pathlib import Path
from typing import Any, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    PIIMiddleware,
    before_agent,
    dynamic_prompt,
    hook_config,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

from commun import MODELE_LEGER, creer_llm, derniere_reponse


class Contexte(TypedDict, total=False):
    env: str
    role: str


# ---------------------------------------------------------------- dynamic_model
modele_leger = creer_llm(MODELE_LEGER)  # qwen2.5:1.5b
modele_avance = creer_llm()  # qwen2.5:3b (ou MODELE_LLM)
modele_basique = modele_avance  # modèle utilisé par les autres démos


@wrap_model_call
def selection_dynamique_modele(request: ModelRequest, handler) -> ModelResponse:
    """En production ou pour une longue conversation, utiliser le modèle avancé."""
    env = (request.runtime.context or {}).get("env", "test")
    avance = env == "prod" or len(request.state["messages"]) > 6
    print(f"  [dynamic_model] env={env} -> modèle {'avancé' if avance else 'basique'}")
    return handler(request.override(model=modele_avance if avance else modele_leger))


def demo_dynamic_model():
    agent = create_agent(model=modele_leger, tools=[], middleware=[selection_dynamique_modele], context_schema=Contexte)
    for env in ("test", "prod"):
        r = agent.invoke({"messages": [HumanMessage("Dis bonjour en une phrase.")]}, context={"env": env})
        print(f"  {env} :", derniere_reponse(r))


# --------------------------------------------------------------- dynamic_prompt
@dynamic_prompt
def prompt_selon_role(request: ModelRequest) -> str:
    role = (request.runtime.context or {}).get("role", "operateur")
    base = "Tu es l'assistant de maintenance MaintiDoc. Réponds en français."
    if role == "technicien":
        return f"{base} Donne une réponse technique : causes probables et étapes de diagnostic, en 5 points courts maximum."
    return f"{base} Explique simplement en deux phrases maximum, sans jargon."


def demo_dynamic_prompt():
    agent = create_agent(model=modele_basique, tools=[], middleware=[prompt_selon_role], context_schema=Contexte)
    for role in ("operateur", "technicien"):
        r = agent.invoke({"messages": [HumanMessage("Pourquoi une imprimante fait-elle un bourrage papier ?")]}, context={"role": role})
        print(f"  --- rôle {role} ---\n{derniere_reponse(r)}")


# --------------------------------------------------------- tool_error_handling
@tool
def diviser(a: float, b: float) -> float:
    """Divise a par b."""
    return a / b


@wrap_tool_call
def gerer_erreurs_tools(request, handler):
    try:
        return handler(request)
    except Exception as erreur:
        print(f"  [tool_errors] {type(erreur).__name__} interceptée")
        return ToolMessage(
            content=f"Erreur de l'outil : {erreur}. Vérifie les paramètres et explique le problème à l'utilisateur.",
            tool_call_id=request.tool_call["id"],
        )


def demo_tool_errors():
    agent = create_agent(model=modele_basique, tools=[diviser], middleware=[gerer_erreurs_tools])
    r = agent.invoke({"messages": [HumanMessage("Utilise l'outil diviser pour calculer 10 divisé par 0.")]})
    print(" ", derniere_reponse(r))


# ------------------------------------------------------------------ guardrails
MOTS_INTERDITS = ["hack", "exploit", "malware", "contourner la sécurité"]


@before_agent(can_jump_to=["end"])
def filtre_contenu(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Garde-fou déterministe : bloque la demande si elle contient un mot interdit."""
    texte = state["messages"][0].content.lower() if state["messages"] else ""
    if any(mot in texte for mot in MOTS_INTERDITS):
        print("  [guardrail] demande bloquée")
        return {"messages": [AIMessage("Je ne peux pas traiter cette demande.")], "jump_to": "end"}
    return None


@tool
def envoyer_rapport(email: str, contenu: str) -> str:
    """Envoie un rapport d'intervention à l'adresse e-mail donnée (simulation)."""
    print(f"  -> envoyer_rapport reçoit email={email!r}")
    return f"Rapport envoyé à {email}"


def demo_guardrails():
    agent = create_agent(
        model=modele_basique,
        tools=[envoyer_rapport],
        middleware=[
            filtre_contenu,
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
        ],
    )
    r = agent.invoke({"messages": [HumanMessage("Comment hack le firmware de la PX-200 ?")]})
    print("  demande bloquée ->", derniere_reponse(r))
    r = agent.invoke({"messages": [HumanMessage("Ma carte 5105-1051-0510-5100 et mon mail sara@exemple.com : résume ce que je viens d'écrire.")]})
    print("  PII masquées dans l'entrée :", r["messages"][0].content)
    print("  réponse :", derniere_reponse(r))


# ------------------------------------------------------------------------ HITL
@tool
def planifier_intervention(equipement: str, date: str) -> str:
    """Planifie une intervention de maintenance sur un équipement à une date donnée."""
    return f"Intervention planifiée sur {equipement} le {date}"


def demo_hitl(decision="approve"):
    agent = create_agent(
        model=modele_basique,
        tools=[planifier_intervention],
        checkpointer=InMemorySaver(),
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"planifier_intervention": {"allowed_decisions": ["approve", "reject"]}})],
    )
    config = {"configurable": {"thread_id": "hitl-1"}}
    r = agent.invoke({"messages": [HumanMessage("Planifie une intervention sur la PX-200 le 2027-01-05.")]}, config=config)
    if "__interrupt__" not in r:
        print("  Le modèle n'a pas appelé l'outil :", derniere_reponse(r))
        return
    demande = r["__interrupt__"][0].value["action_requests"][0]
    print(f"  [HITL] validation demandée pour {demande['name']} {demande['args']}")
    try:
        decision = "approve" if input("  Approuver ? (o/n) ").strip().lower() == "o" else "reject"
    except EOFError:  # exécution non interactive : décision par défaut
        pass
    r = agent.invoke(Command(resume={"decisions": [{"type": decision}]}), config=config)
    print(f"  décision={decision} ->", derniere_reponse(r))


DEMOS = {
    "dynamic_model": demo_dynamic_model,
    "dynamic_prompt": demo_dynamic_prompt,
    "tool_errors": demo_tool_errors,
    "guardrails": demo_guardrails,
    "hitl": demo_hitl,
}

if __name__ == "__main__":
    choix = sys.argv[1] if len(sys.argv) > 1 else "tout"
    for nom, demo in DEMOS.items():
        if choix in (nom, "tout"):
            print(f"\n===== {nom} =====")
            demo()
