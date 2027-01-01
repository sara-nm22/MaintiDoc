"""Bot Telegram de MaintiDoc : mêmes agents que l'application, depuis un téléphone.

Le bot interroge l'API de Telegram (long polling) : aucun port n'est ouvert sur le PC.
Seules les personnes listées dans TELEGRAM_UTILISATEURS (.env) peuvent l'utiliser.
Un ticket n'est créé qu'après un appui sur « Valider » par la personne qui l'a demandé.

Réglages dans .env : TELEGRAM_TOKEN et TELEGRAM_UTILISATEURS=identifiant:Nom,identifiant:Nom
    .\\.venv\\Scripts\\python.exe -m src.messagerie.telegram
"""

import asyncio
import os

import httpx

from src.agents import agent_equipements, service_apres_vente, ticket
from src.agents import llm  # noqa: F401  (charge .env)

TAILLE_MAX = 4000  # Telegram refuse les messages de plus de 4096 caractères
AIDE = (
    "Bonjour, je suis MaintiDoc.\n\n"
    "• Écris une question sur un manuel ou une garantie.\n"
    "• /equipement Quand est le prochain entretien de CMP-7 ?\n"
    "• /ticket Le compresseur CMP-7 fait un bruit anormal\n\n"
    "Aucun ticket n'est créé sans ta validation."
)


class ErreurTelegram(Exception):
    """Erreur sans l'adresse appelée, car celle-ci contient la clé du bot."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def lire_utilisateurs(texte):
    """« 123:Sara,456:Ali » -> {123: "Sara", 456: "Ali"}"""
    utilisateurs = {}
    for element in filter(None, (e.strip() for e in texte.split(","))):
        identifiant, _, nom = element.partition(":")
        if not identifiant.strip().isdigit() or not nom.strip():
            raise ValueError("TELEGRAM_UTILISATEURS doit ressembler à 123456789:Sara,987654321:Ali")
        utilisateurs[int(identifiant)] = nom.strip()
    return utilisateurs


class Bot:
    def __init__(self, token, utilisateurs, client):
        self._adresse = f"https://api.telegram.org/bot{token}/"
        self._client = client
        self.utilisateurs = utilisateurs
        self.graphe = ticket.compiler_avec_memoire()
        self.en_attente = {}  # demande_id -> (identifiant du demandeur, brouillon)

    async def appeler(self, methode, **parametres):
        try:
            reponse = (await self._client.post(self._adresse + methode, json=parametres)).json()
        except (httpx.HTTPError, ValueError) as erreur:
            raise ErreurTelegram(f"Telegram injoignable ({type(erreur).__name__})") from None
        if not reponse.get("ok"):
            raise ErreurTelegram(f"Telegram refuse : {reponse.get('description')}", reponse.get("error_code"))
        return reponse["result"]

    async def envoyer(self, conversation, texte, **options):
        morceaux = [texte[i : i + TAILLE_MAX] for i in range(0, len(texte), TAILLE_MAX)] or ["Pas de réponse."]
        for morceau in morceaux[:-1]:
            await self.appeler("sendMessage", chat_id=conversation, text=morceau)
        await self.appeler("sendMessage", chat_id=conversation, text=morceaux[-1], **options)

    async def traiter(self, evenement):
        if clic := evenement.get("callback_query"):
            await self.decider(clic)
        elif (message := evenement.get("message")) and message["chat"]["type"] == "private":
            await self.repondre(message)

    async def repondre(self, message):
        personne, conversation = message["from"]["id"], message["chat"]["id"]
        if personne not in self.utilisateurs:
            await self.envoyer(conversation, f"Accès non autorisé. Ton identifiant Telegram est {personne}.")
            return
        if "text" not in message:
            await self.envoyer(conversation, "Je ne lis que le texte pour l'instant. Décris ce que montre la photo.")
            return
        commande, _, reste = message["text"].strip().partition(" ")
        commande, reste = commande.split("@")[0].lower(), reste.strip()
        if commande in ("/start", "/aide", "/help") or (commande.startswith("/") and not reste):
            await self.envoyer(conversation, AIDE)
            return
        if commande.startswith("/") and commande not in ("/ticket", "/equipement"):
            await self.envoyer(conversation, AIDE)
            return
        await self.envoyer(conversation, "Je cherche, cela peut prendre une minute…")
        try:
            if commande == "/ticket":
                await self.proposer_ticket(personne, conversation, reste)
            elif commande == "/equipement":
                await self.envoyer(conversation, await agent_equipements.repondre(reste))
            else:
                resultat = await service_apres_vente.traiter(message["text"].strip())
                await self.envoyer(conversation, resultat["reponse_finale"])
        except ErreurTelegram:
            raise
        except Exception as erreur:
            print(f"Demande en échec : {type(erreur).__name__}", flush=True)
            await self.envoyer(conversation, "Demande impossible. Vérifie qu'Ollama et les serveurs MCP sont démarrés sur le PC.")

    async def proposer_ticket(self, personne, conversation, demande):
        etat = await ticket.demander(self.graphe, demande)
        if etat["statut"] != "a_valider":
            await self.envoyer(conversation, f"{etat['analyse']}\n\nAucun ticket proposé.")
            return
        brouillon, demande_id = etat["brouillon"], etat["demande_id"]
        self.en_attente[demande_id] = (personne, brouillon)
        boutons = [[{"text": "Valider", "callback_data": f"valider:{demande_id}"}, {"text": "Refuser", "callback_data": f"refuser:{demande_id}"}]]
        await self.envoyer(
            conversation,
            f"BROUILLON, pas encore créé\n{brouillon['equipement']} : {brouillon['titre']}\n"
            f"Priorité : {brouillon['priorite']}\n\n{brouillon['description']}",
            reply_markup={"inline_keyboard": boutons},
        )

    async def decider(self, clic):
        personne = clic["from"]["id"]
        decision, _, demande_id = (clic.get("data") or "").partition(":")
        demandeur, brouillon = self.en_attente.get(demande_id, (None, None))
        if personne not in self.utilisateurs or decision not in ("valider", "refuser"):
            texte = "Accès non autorisé."
        elif demandeur is None:
            texte = "Ce brouillon n'est plus en attente."
        elif demandeur != personne:
            texte = "Seule la personne qui a fait la demande peut décider."
        else:
            del self.en_attente[demande_id]  # un deuxième appui ne fait rien
            etat = await ticket.decider(self.graphe, demande_id, decision, brouillon, self.utilisateurs[personne])
            texte = (
                f"Ticket n° {etat['ticket']['numero']} créé, validé par {etat['ticket']['valide_par']}."
                if etat["statut"] == "cree" else "Ticket refusé. Rien n'a été créé."
            )
            if message := clic.get("message"):
                await self.envoyer(message["chat"]["id"], texte)
        try:
            await self.appeler("answerCallbackQuery", callback_query_id=clic["id"], text=texte)
        except ErreurTelegram:
            pass  # clic trop ancien : la décision est déjà traitée

    async def ecouter(self):
        suivant = 0
        while True:
            try:
                evenements = await self.appeler("getUpdates", offset=suivant, timeout=30, allowed_updates=["message", "callback_query"])
            except ErreurTelegram as erreur:
                if erreur.code in (401, 404):
                    raise SystemExit("Clé refusée par Telegram : vérifie TELEGRAM_TOKEN dans .env.")
                print(erreur, flush=True)
                await asyncio.sleep(5)
                continue
            for evenement in evenements:
                suivant = evenement["update_id"] + 1
                try:
                    await self.traiter(evenement)
                except Exception as erreur:  # un message en échec n'arrête pas le bot
                    print(f"Message ignoré : {type(erreur).__name__}", flush=True)


async def main():
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    if not token:
        raise SystemExit("TELEGRAM_TOKEN est vide : crée un bot avec @BotFather et mets sa clé dans .env.")
    try:
        utilisateurs = lire_utilisateurs(os.getenv("TELEGRAM_UTILISATEURS", ""))
    except ValueError as erreur:
        raise SystemExit(str(erreur))
    async with httpx.AsyncClient(timeout=40) as client:
        print(f"Bot Telegram démarré, {len(utilisateurs)} personne(s) autorisée(s).", flush=True)
        await Bot(token, utilisateurs, client).ecouter()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
