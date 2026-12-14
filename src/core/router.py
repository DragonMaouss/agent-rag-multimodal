import logging
from typing import List, Dict, Any, Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from langsmith import traceable

logger = logging.getLogger(__name__)

class RouteDecision(BaseModel):
    route: Literal["fast", "advanced"] = Field(
        description="Le type de modèle à utiliser : 'fast' pour les questions factuelles directes, 'advanced' pour les calculs, comparaisons, tableaux financiers, synthèses multi-documents ou questions complexes."
    )
    reasoning: str = Field(description="Explication courte du choix de la route.")

class QueryRouter:
    def __init__(self, config):
        self.config = config
        self.routing_llm = ChatOllama(
            model=config.fast_llm_model,
            base_url=config.ollama_base_url,
            temperature=0,
            num_ctx=config.ollama_num_ctx,
        )

        self.router_prompt = ChatPromptTemplate.from_messages([
            ("system", """Vous êtes un routeur intelligent chargé de diriger les requêtes des utilisateurs vers le modèle de langage le plus approprié.
            
            Vous avez le choix entre deux routes :
            1. 'fast' : Pour les questions factuelles simples, les demandes directes d'information, les traductions basiques, ou si la réponse se trouve probablement telle quelle dans un document.
            2. 'advanced' : Pour les tâches nécessitant un raisonnement complexe, de l'analyse, de la synthèse multi-documents, du codage, des mathématiques avancées, ou si l'utilisateur demande explicitement une analyse approfondie.
            
            Évaluez la requête (et le contexte de la conversation) et choisissez la meilleure route."""),
            ("human", "Historique récent : {chat_history}\n\nRequête actuelle : {query}")
        ])
        
        # On force la sortie structurée selon notre schéma Pydantic
        self.router_chain = self.router_prompt | self.routing_llm.with_structured_output(RouteDecision)

    @traceable(name="ROUTE_QUERY", tags=["routing"])
    def route(self, query: str, chat_history: List[Dict[str, Any]] = None) -> RouteDecision:
        """
        Détermine si la requête doit être traitée par le modèle rapide ou le modèle avancé.
        """
        history_str = "Aucun"
        if chat_history:
            history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-3:]])
            
        try:
            decision = self.router_chain.invoke({
                "query": query,
                "chat_history": history_str
            })
            logger.info("Routage décidé : %s (Raison: %s)", decision.route, decision.reasoning)
            return decision
        except Exception as e:
            logger.warning("Erreur lors du routage, utilisation de la route par défaut 'fast'. Erreur: %s", e)
            return RouteDecision(route="fast", reasoning="Fallback suite à une erreur du routeur.")