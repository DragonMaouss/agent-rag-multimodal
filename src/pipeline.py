import logging
import numpy as np
import re
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langsmith import traceable
from pydantic import BaseModel, Field
from contextvars import ContextVar

from src.tools.mcp_tools import create_rag_retrieval_tool, web_search_tool, fetch_web_page_tool, calculator_tool, MCPToolClient
from src.guardrails import InputGuardrails, RetrievalGuardrails, OutputGuardrails, ToolGuardrails, FinalResponseGuardrails
from src.core.router import QueryRouter

logger = logging.getLogger(__name__)

_current_user_roles: ContextVar[List[str]] = ContextVar("current_user_roles", default=["public"])
_current_retrieved_sources: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar(
    "current_retrieved_sources", default=None
)

class RewrittenQuery(BaseModel):
    standalone_query: str = Field(
        description="Une seule requête de recherche autonome, concise et factuelle, sans commentaire ni liste d'options."
    )

class AgenticRAGPipeline:
    def __init__(self, config, db_manager, indexer, retriever_builder):
        self.config = config
        self.db_manager = db_manager
        self.indexer = indexer
        self.fast_llm = ChatOllama(
            model=config.fast_llm_model,
            base_url=config.ollama_base_url,
            temperature=0,
            num_ctx=config.ollama_num_ctx,
        )
        self.advanced_llm = ChatOllama(
            model=config.advanced_llm_model,
            base_url=config.ollama_base_url,
            temperature=0,
            num_ctx=config.ollama_num_ctx,
        )
        self.retriever_builder = retriever_builder
        self.router = QueryRouter(config)
        
        # Instanciation de la liste avant d'initialiser les outils
        self.last_retrieved_sources: List[Dict[str, Any]] = []
        self.active_user_roles: List[str] = ["public"]

        self.input_guardrails = InputGuardrails()
        self.retrieval_guardrails = RetrievalGuardrails()
        self.tool_guardrails = ToolGuardrails()
        self.output_guardrails = OutputGuardrails()
        self.final_response_guardrails = FinalResponseGuardrails()

        self.tools = self._initialize_tools()
        self.fast_llm_with_tools = self.fast_llm.bind_tools(self.tools) if self.tools else self.fast_llm
        self.advanced_llm_with_tools = self.advanced_llm.bind_tools(self.tools) if self.tools else self.advanced_llm

    def _initialize_tools(self) -> List[Any]:
        tools = []
        if self.config.enable_tools:
            # Passage explicite de last_sources_store
            rag_tool = create_rag_retrieval_tool(
                retriever_builder=self.retriever_builder,
                prune_context_fn=self.prune_context,
                last_sources_store=self.last_retrieved_sources,
                current_user_roles_fn=lambda: _current_user_roles.get(),
                get_sources_store_fn=lambda: _current_retrieved_sources.get(),
            )
            tools.extend([rag_tool, web_search_tool, fetch_web_page_tool, calculator_tool])
            mcp_client = MCPToolClient(server_urls=self.config.mcp_server_urls)
            tools.extend(mcp_client.get_tools_sync())
            
        logger.info("%d outils (Tools & MCP) enregistrés dans l'agent.", len(tools))
        return tools

    def _parse_llm_output(self, content: Any) -> str:
        """
        Extrait et convertit le contenu du LLM en chaîne de caractères (str).
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            extracted_text = []
            for item in content:
                if isinstance(item, str):
                    extracted_text.append(item)
                elif isinstance(item, dict) and "text" in item:
                    extracted_text.append(item["text"])
                elif hasattr(item, "text"):
                    extracted_text.append(item.text)
            return "\n".join(extracted_text)
        return str(content) if content is not None else ""

    async def initialize_mcp_tools_async(self):
        """Initialise de façon asynchrone les outils MCP et rafraîchit le binding LLM."""
        if self.config.enable_tools and self.config.mcp_server_urls:
            mcp_client = MCPToolClient(server_urls=self.config.mcp_server_urls)
            mcp_tools = await mcp_client.fetch_mcp_tools()
            self.tools.extend(mcp_tools)
            
            # Mise à jour du binding pour les deux modèles
            self.fast_llm_with_tools = self.fast_llm.bind_tools(self.tools) if self.tools else self.fast_llm
            self.advanced_llm_with_tools = self.advanced_llm.bind_tools(self.tools) if self.tools else self.advanced_llm
            
            logger.info("%d outils au total (Sync + MCP) enregistrés dans l'agent.", len(self.tools))

    @traceable(name="REWRITE_QUERY", tags=["optimization"])
    def rewrite_query(self, user_query: str, raw_chat_history: Optional[List[Dict[str, Any]]] = None) -> str:
        history_context = "Aucun historique."
        if raw_chat_history:
            history_context = "\n".join(
                f"{msg['role']}: {msg['content']}" for msg in raw_chat_history[-4:]
            )

        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "Tu es un expert en recherche documentaire bilingue (français/anglais). "
                       "Transforme la question utilisateur en une seule requête de recherche autonome et concise "
                       "en résolvant les pronoms grâce à l'historique et en ajoutant entre parenthèses les mots-clés "
                       "techniques équivalents en anglais si la question porte sur le RAG ou l'IA "
                       "(ex: HyDE, DenseX, Iterative Recursive Adaptive retrieval). "
                       "Ne propose jamais plusieurs variantes et n'ajoute aucun commentaire."),
            ("human", "Historique récent :\n{history}\n\nQuestion originale : {query}")
        ])
        try:
            structured_rewriter = rewrite_prompt | self.fast_llm.with_structured_output(RewrittenQuery)
            res = structured_rewriter.invoke({"query": user_query, "history": history_context})
            if res and res.standalone_query.strip():
                return res.standalone_query.strip()
        except Exception as e:
            logger.warning("Échec de la réécriture structurée, conservation de la requête originale : %s", e)
        return user_query

    @traceable(name="PRUNE_CONTEXT", tags=["optimization", "pruning"])
    def prune_context(self, docs: List[Document], query: str, max_sentences_per_chunk: int = 3):
        """
        Élimine le bruit à l'intérieur des chunks retenus en ne gardant que 
        les phrases ayant la plus forte similarité sémantique avec la requête.
        """
        safe_docs = self.retrieval_guardrails.validate_and_sanitize_docs(docs)
        if not safe_docs:
            return []
        
        query_vec = np.array(self.indexer.embedding.embed_query(query), dtype=np.float32)

        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return safe_docs
        
        pruned_docs = []
        for doc in safe_docs:
            # Découpage sur ponctuation forte ou sauts de ligne (adapté au Markdown Docling)
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", doc.page_content)
                if len(s.strip()) > 15
            ]
            if len(sentences) <= max_sentences_per_chunk:
                pruned_docs.append(doc)
                continue
            
            sentence_vecs = np.array(self.indexer.embedding.embed_documents(sentences), dtype=np.float32)
            norms = np.linalg.norm(sentence_vecs, axis=1)
            valid_mask = norms > 0
            
            similarities = np.zeros(len(sentences), dtype=np.float32)
            similarities[valid_mask] = (sentence_vecs[valid_mask] @ query_vec) / (norms[valid_mask] * query_norm)
            
            # Sélection des meilleures phrases puis tri des indices pour préserver l'ordre du texte
            top_indices = sorted(np.argsort(similarities)[::-1][:max_sentences_per_chunk])
            pruned_text = " ".join(sentences[i] for i in top_indices)
            pruned_docs.append(Document(page_content=pruned_text, metadata=doc.metadata))

        return pruned_docs

    @traceable(name="PIPELINE_RUN", tags=["production", "agentic_rag"])
    def run_query(self, query: str, user_roles: Optional[List[str]] = None, raw_chat_history: Optional[List[Dict[str, Any]]] = None, use_cache: bool = True):
        self.active_user_roles = user_roles or ["public"]
               
        if not query.strip():
            raise ValueError("La requête ne peut pas être vide.")

        self.last_retrieved_sources.clear()
        effective_roles = user_roles or ["public"]
        request_sources: List[Dict[str, Any]] = []
        roles_token = _current_user_roles.set(effective_roles)
        sources_token = _current_retrieved_sources.set(request_sources)

        try:
            # 1. Input Guardrails
            sanitized_query, detected_pii = self.input_guardrails.process(query)

            # Cloisonnement RBAC du cache sémantique
            roles_scope = ",".join(sorted(set(effective_roles)))
            scoped_cache_query = f"[ROLES:{roles_scope}] {sanitized_query}"

            if use_cache and not raw_chat_history:
                cached_res = self.db_manager.check_semantic_cache(scoped_cache_query)
                if cached_res and isinstance(cached_res, dict):
                    has_legacy_cache = bool(cached_res.get("sources")) and not cached_res.get("retrieved_contexts")
                    if not has_legacy_cache:
                        cached_res["question"] = sanitized_query
                        cached_res["cache_hit"] = True
                        return cached_res

            query_hits = self.db_manager.track_query_frequency(scoped_cache_query)

            route_decision = self.router.route(sanitized_query, raw_chat_history)

            if route_decision.route == "advanced":
                active_llm_with_tools = self.advanced_llm_with_tools
                active_llm = self.advanced_llm
            else:
                active_llm_with_tools = self.fast_llm_with_tools
                active_llm = self.fast_llm

            messages = [
                SystemMessage(
                    content=(
                        "Vous êtes un assistant RAG strictement ancré dans sa base documentaire.\n"
                        "RÈGLES IMPÉRATIVES :\n"
                        "1. Appelez TOUJOURS `search_internal_documents` en premier pour toute question. Si la question croise deux thèmes ou entités distinctes, effectuez un appel `search_internal_documents` séparé pour chaque thème.\n"
                        "2. Répondez UNIQUEMENT à partir des faits explicitement présents dans les extraits retournés. N'ajoutez JAMAIS de connaissances externes ni de détails non demandés.\n"
                        "3. Formulez une phrase complète reprenant les termes de la question et conservez exactement les unités du document source (ex: `161 970 milliers d'euros`) sans ajouter de conversion entre parenthèses.\n"
                        "4. Si l'information exacte ne figure pas dans les extraits, répondez uniquement : « Les documents fournis ne contiennent pas cette information. »\n"
                        "5. Si la question repose sur une affirmation fausse contredite par les extraits, corrigez-la directement."
                    )
                )
            ]

            if raw_chat_history:
                for msg in raw_chat_history:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    else:
                        messages.append(AIMessage(content=msg["content"]))

            optimized_query = self.rewrite_query(sanitized_query, raw_chat_history)
            if optimized_query.lower() != sanitized_query.lower():
                messages.append(
                    HumanMessage(
                        content=f"{sanitized_query}\n\n(Requête reformulée pour la recherche documentaire : {optimized_query})"
                    )
                )
            else:
                messages.append(HumanMessage(content=sanitized_query))

            tool_calls_executed = []
            raw_answer = None
            tools_by_name = {t.name: t for t in self.tools}

            # Boucle d'agent multi-tours bornée
            for iteration in range(self.config.max_agent_iterations):
                ai_msg = active_llm_with_tools.invoke(messages)
                messages.append(ai_msg)

                if not getattr(ai_msg, "tool_calls", None):
                    raw_answer = ai_msg.content
                    break

                for tool_call in ai_msg.tool_calls:
                    tool_name = tool_call["name"]
                    raw_args = tool_call["args"]
                    tool_call_id = tool_call.get("id", f"{tool_name}_{iteration}")

                    # Validation RBAC sur effective_roles
                    validated_args = self.tool_guardrails.validate_tool_call(
                        tool_name=tool_name,
                        tool_args=raw_args,
                        user_roles=effective_roles,
                    )

                    tool_calls_executed.append({"name": tool_name, "args": validated_args})
                    selected_tool = tools_by_name.get(tool_name)

                    if selected_tool:
                        try:
                            tool_output = selected_tool.invoke(validated_args)
                        except Exception as e:
                            logger.error("Erreur lors de l'exécution de l'outil %s : %s", tool_name, e)
                            tool_output = f"Erreur d'exécution de l'outil {tool_name} : {str(e)}"
                    else:
                        tool_output = f"Outil '{tool_name}' indisponible."

                    messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_call_id))

            # Synthèse forcée si le nombre maximal d'itérations est atteint
            if raw_answer is None:
                logger.warning(
                    "Plafond de %d itérations atteint, synthèse finale forcée.",
                    self.config.max_agent_iterations,
                )
                messages.append(
                    HumanMessage(
                        content="Limite d'appels d'outils atteinte. Rédigez maintenant la réponse finale complète à partir des résultats déjà obtenus."
                    )
                )
                final_response = active_llm.invoke(messages)
                raw_answer = final_response.content

            # Filet de sécurité contre les réponses vides + extraction des sources de la requête
            parsed_answer = self._parse_llm_output(raw_answer).strip()
            if not parsed_answer:
                fallback_res = active_llm.invoke(messages)
                parsed_answer = self._parse_llm_output(fallback_res.content).strip()
            if not parsed_answer:
                parsed_answer = "Je n'ai pas pu générer de réponse à partir des éléments disponibles."

            sources_list = list(request_sources)
            sanitized_answer = self.output_guardrails.process(parsed_answer, sources_list)

            if not raw_chat_history and sanitized_answer and query_hits >= self.config.min_frequency_threshold:
                self.db_manager.store_in_semantic_cache(scoped_cache_query, sanitized_answer, sources_list)

            return self.final_response_guardrails.seal_response(
                question=sanitized_query,
                answer=sanitized_answer,
                sources=sources_list,
                tool_calls=tool_calls_executed,
                detected_pii=detected_pii,
                cache_hit=False,
            )
        finally:
            _current_user_roles.reset(roles_token)
            _current_retrieved_sources.reset(sources_token)