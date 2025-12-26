import logging
import os
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
try:
	# preferred standalone wrapper (if used)
	from langchain_openai import ChatOpenAI
except Exception:
	try:
		# langchain's chat model location
		from langchain.chat_models import ChatOpenAI
	except Exception:
		# final fallback: mark as unavailable; code that uses ChatOpenAI should handle None
		ChatOpenAI = None
from langchain_community.llms import Ollama

# Replace direct import with a safe import and fallback
try:
    from rank_bm25 import BM25Okapi
except Exception as e:
    BM25Okapi = None
    logger = logging.getLogger(__name__)
    logger.warning("⚠️ rank_bm25 not available: BM25 features will be disabled (%s)", e)

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RAGSystem:
    """
    RAG optimisé pour L'Île au trésor avec réponses précises et complètes,
    surtout pour les questions "Who is X ?" grâce à un prompt dédié.
    """

    def __init__(self):
        logger.info("Initialisation du RAGSystem amélioré...")

        # Try to initialize HF embeddings; if transformers/torch incompatible,
        # fall back to BM25-only mode (self.embeddings = None)
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info("✅ HuggingFace embeddings initialized")
        except Exception as e:
            self.embeddings = None
            logger.warning("⚠️ HuggingFaceEmbeddings unavailable, falling back to BM25-only mode: %s", e)

        self.llm = self._initialize_main_llm()
        self.chunk_llm = self._initialize_chunk_llm()

        self.vector_store = None
        self.bm25_index = None
        self.all_chunks = []
        self.chunk_id_map = {}
        self.ingested_files = set()

    def _initialize_main_llm(self):
        if OPENAI_API_KEY:
            try:
                llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1, api_key=OPENAI_API_KEY)
                logger.info("LLM principal : OpenAI GPT-3.5-turbo")
                return llm
            except Exception as e:
                logger.warning(f"OpenAI non disponible : {e}")

        try:
            llm = Ollama(model="llama3", temperature=0.1)
            logger.info("LLM principal : Ollama (llama3)")
            return llm
        except Exception as e:
            logger.error("Aucun LLM principal disponible")
            return None

    def _initialize_chunk_llm(self):
        try:
            llm = Ollama(model="phi3", temperature=0.1, num_ctx=8192)
            logger.info("Chunk LLM initialisé : Ollama (phi3)")
            return llm
        except Exception as e:
            logger.warning(f"phi3 non disponible : {e}")
            try:
                llm = Ollama(model="llama3", temperature=0.1)
                logger.info("Chunk LLM fallback : Ollama (llama3)")
                return llm
            except Exception as e2:
                logger.warning(f"Ollama non disponible : {e2}")
                return self.llm  # dernier recours

    def load_existing_vector_store(self) -> bool:
        """Rebuild vector store from disk"""
        if not os.path.exists("./vectorstore"):
            logger.info("Aucun vector store trouvé")
            return False

        try:
            if not self.embeddings:
                logger.warning("⚠️ Skipping FAISS load: embeddings not available")
                return False
            self.vector_store = FAISS.load_local(
                "./vectorstore",
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            ingested_path = "./vectorstore/ingested_files.txt"
            if os.path.exists(ingested_path):
                with open(ingested_path, 'r', encoding='utf-8') as f:
                    self.ingested_files = set(line.strip() for line in f if line.strip())

            self._rebuild_bm25_index()
            logger.info(f"Vector store chargé ({len(self.ingested_files)} fichiers)")
            return True
        except Exception as e:
            logger.error(f"Échec chargement vector store : {e}")
            return False

    def _rebuild_bm25_index(self):
        if not self.vector_store:
            return
        try:
            self.all_chunks = list(self.vector_store.docstore._dict.values())
            self.chunk_id_map = {id(doc): i for i, doc in enumerate(self.all_chunks)}
            tokenized = [doc.page_content.lower().split() for doc in self.all_chunks]
            if BM25Okapi:
                self.bm25_index = BM25Okapi(tokenized)
            else:
                self.bm25_index = None
                logger.warning("⚠️ BM25 index skipped because rank_bm25 is not installed.")
            logger.info(f"✅ BM25 index rebuilt with {len(self.all_chunks)} chunks")
        except Exception as e:
            logger.warning(f"Impossible de reconstruire BM25 : {e}")

    def ingest_documents(self, file_paths: List[str]) -> List[str]:
        logger.info(f"Ingestion de {len(file_paths)} fichier(s)...")
        documents = []
        successfully_loaded = []

        for file_path in file_paths:
            if not os.path.exists(file_path):
                logger.error(f"Fichier manquant : {file_path}")
                continue
            if file_path in self.ingested_files:
                logger.info(f"Déjà ingéré : {file_path}")
                continue

            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source_file"] = os.path.basename(file_path)
                documents.extend(docs)
                successfully_loaded.append(file_path)
                logger.info(f"{len(docs)} pages chargées depuis {os.path.basename(file_path)}")
            except Exception as e:
                logger.error(f"Erreur chargement {file_path} : {e}")

        if not documents:
            logger.info("Aucun nouveau document")
            return successfully_loaded

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,      # augmenté pour plus de contexte
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", "],
            keep_separator=True
        )
        splits = splitter.split_documents(documents)
        logger.info(f"{len(splits)} chunks créés")

        # If embeddings available build FAISS, otherwise keep chunks for BM25 only
        if self.embeddings:
            if self.vector_store:
                self.vector_store.add_documents(splits)
            else:
                try:
                    self.vector_store = FAISS.from_documents(splits, self.embeddings)
                except Exception as e:
                    logger.warning("⚠️ Could not create FAISS vector store: %s", e)
                    self.vector_store = None
        else:
            logger.info("ℹ️ Embeddings not available: skipping FAISS creation (BM25-only)")

        # Indexation Lexicale (BM25)
        self.all_chunks = splits
        if BM25Okapi:
            tokenized = [doc.page_content.lower().split() for doc in self.all_chunks]
            self.bm25_index = BM25Okapi(tokenized)
        else:
            self.bm25_index = None
            logger.warning("⚠️ BM25 index not created (rank_bm25 missing).")

        os.makedirs("./vectorstore", exist_ok=True)
        self.vector_store.save_local("./vectorstore")
        self.ingested_files.update(successfully_loaded)
        self._save_ingested_files_list()

        logger.info(f"Ingestion terminée : {len(successfully_loaded)} fichier(s)")
        return successfully_loaded

    def _save_ingested_files_list(self):
        with open("./vectorstore/ingested_files.txt", "w", encoding="utf-8") as f:
            for path in sorted(self.ingested_files):
                f.write(f"{path}\n")

    def _hybrid_search(self, query: str, k: int = 10) -> List[Tuple[Any, float]]:
        """Hybrid search: BM25 + Vector similarity.
        Works when either FAISS vector_store OR BM25 index is available.
        """
        if not self.vector_store and not self.bm25_index:
            return []

        tokenized_query = query.lower().split()
        # BM25 scores (may be empty)
        if self.bm25_index:
            try:
                bm25_scores = self.bm25_index.get_scores(tokenized_query)
            except Exception:
                bm25_scores = [0.0] * len(self.all_chunks) if self.all_chunks else []
        else:
            bm25_scores = [0.0] * len(self.all_chunks) if self.all_chunks else []

        max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1
        bm25_norm = [s / max_bm25 for s in bm25_scores] if bm25_scores else []

        # Vector similarity (if FAISS available)
        vector_results = []
        if self.vector_store:
            try:
                vector_results = self.vector_store.similarity_search_with_score(query, k=k*2)
            except Exception as e:
                logger.warning("⚠️ Vector search failed: %s", e)
                vector_results = []

        vector_scores = {id(doc): 1 / (1 + dist) for doc, dist in vector_results}

        combined = []
        for doc in self.all_chunks:
            doc_id = id(doc)
            idx = self.chunk_id_map.get(doc_id)
            bm25_score = bm25_norm[idx] if idx is not None and idx < len(bm25_norm) else 0
            vec_score = vector_scores.get(doc_id, 0)
            score = 0.6 * vec_score + 0.4 * bm25_score
            combined.append((doc, score))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:k]

    def _mmr_rerank(self, docs_with_scores: List[Tuple[Any, float]], top_k: int = 12) -> List[Any]:  # plus de docs
        if not docs_with_scores:
            return []
        selected = [docs_with_scores[0][0]]
        candidates = docs_with_scores[1:]

        while candidates and len(selected) < top_k:
            mmr_scores = []
            for doc, rel in candidates:
                max_sim = max(
                    len(set(doc.page_content.lower().split()) & set(s.page_content.lower().split())) /
                    len(set(doc.page_content.lower().split()) | set(s.page_content.lower().split()) or {1})
                    for s in selected
                ) if selected else 0
                mmr = 0.7 * rel - 0.3 * max_sim
                mmr_scores.append((doc, mmr))
            mmr_scores.sort(key=lambda x: x[1], reverse=True)
            selected.append(mmr_scores[0][0])
            candidates = [c for c in candidates if c[0] != mmr_scores[0][0]]
        return selected

    def _retrieve_context_for_question(self, question: str) -> Dict[str, Any]:
        results = self._hybrid_search(question, k=20)
        docs = self._mmr_rerank(results, top_k=12)  # plus de contexte

        context_parts = []
        sources = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source_file", "Inconnu")
            page = doc.metadata.get("page", -1)
            page_display = page + 1 if isinstance(page, int) else "N/A"
            ref = f"[{i+1}]"
            sources.append(f"{ref} {source} (p.{page_display})")
            content = doc.page_content.strip()
            context_parts.append(f"{ref} {content}")

        return {
            "context": "\n\n".join(context_parts),
            "sources": sources[:8],  # plus de sources visibles
            "all_docs": docs,
            "documents_count": len(docs)
        }

    def _generate_from_chunks(self, question: str, docs: List[Any]) -> Optional[str]:
        if not docs or not self.chunk_llm:
            return None

        # Plus de chunks pour une vue d'ensemble
        parts = []
        for i, doc in enumerate(docs[:10]):  # 10 au lieu de 6
            text = doc.page_content.strip()
            source = doc.metadata.get("source_file", "?")
            page = doc.metadata.get("page", -1)
            page_display = page + 1 if isinstance(page, int) else "N/A"
            parts.append(f"[{i+1}] ({source}, p.{page_display}) {text}")

        context = "\n\n".join(parts)

        # PROMPT SPÉCIFIQUE ET PUISSANT pour "Who is..."
        if question.lower().startswith("who is"):
            prompt = f"""Tu es un expert du roman L'Île au trésor de Robert Louis Stevenson.
La question porte sur l'identité d'un personnage. Réponds de façon claire, affirmative et complète.

Utilise UNIQUEMENT le contexte fourni ci-dessous pour répondre.

Structure obligatoire de la réponse :
1. Commence par une phrase claire : "X est [rôle principal / description essentielle]."
2. Donne son âge approximatif, son rôle dans l'histoire, sa personnalité.
3. Mentionne ses actions clés ou son importance dans le récit.
4. Sois précis et affirmé — évite "probablement", "semble", "peut-être".
5. Cite les sources pertinentes avec [1], [2], etc.
6. Si le contexte ne suffit pas pour une description complète, dis-le honnêtement.

QUESTION : {question}

CONTEXTE :
{context}

RÉPONSE :"""

        else:
            prompt = f"""Réponds à la question en utilisant UNIQUEMENT le contexte ci-dessous.
Sois précis, concis (3-6 phrases maximum) et cite les sources [1], [2]... quand tu utilises un fait spécifique.
Si le contexte ne contient pas l'information, réponds : "Le texte fourni ne contient pas cette information."

QUESTION : {question}

CONTEXTE :
{context}

RÉPONSE :"""

        try:
            answer = self.chunk_llm.invoke(prompt).strip()
            # Nettoyage agressif
            answer = re.sub(r'\s+', ' ', answer).strip()
            # Supprime les préfixes inutiles
            for prefix in ["RÉPONSE :", "Answer:", "Réponse :"]:
                if answer.lower().startswith(prefix.lower()):
                    answer = answer[len(prefix):].strip()
            return answer if len(answer) > 15 else None
        except Exception as e:
            logger.error(f"Erreur chunk_llm : {e}")
            return None

    def _calculate_relevance_score(self, question: str, answer: str, context: str) -> float:
        score = 0.0
        q_words = set(re.findall(r'\w+', question.lower()))
        a_words = set(re.findall(r'\w+', answer.lower()))
        overlap = len(q_words & a_words)
        if len(q_words) > 2:
            score += min(overlap / len(q_words), 1.0) * 0.5

        word_count = len(answer.split())
        if 30 <= word_count <= 200:
            score += 0.3
        elif word_count < 20:
            score -= 0.3

        bad_phrases = ["probably", "seems", "likely", "peut-être", "semble", "probablement"]
        if any(phrase in answer.lower() for phrase in bad_phrases):
            score -= 0.3

        return max(0.0, min(1.0, score))

    def _generate_answer(self, question: str, context: str, docs: List[Any]) -> Dict[str, Any]:
        if docs:
            chunk_ans = self._generate_from_chunks(question, docs)
            if chunk_ans:
                score = self._calculate_relevance_score(question, chunk_ans, context)
                if score >= 0.3:  # seuil abaissé car le nouveau prompt est meilleur
                    return {"answer": chunk_ans, "score": score}

        if self.llm:
            try:
                prompt = f"""QUESTION : {question}

CONTEXTE :
{context}

Réponds précisément en te basant uniquement sur le contexte. Cite les sources si possible.

RÉPONSE :"""
                resp = self.llm.invoke(prompt)
                answer = resp.content if hasattr(resp, "content") else str(resp)
                score = self._calculate_relevance_score(question, answer, context)
                return {"answer": answer.strip(), "score": score}
            except Exception as e:
                logger.error(f"Erreur LLM principal : {e}")

        return {"answer": "Aucune information pertinente trouvée dans le texte.", "score": 0.0}

    def query(self, question: str) -> Dict[str, Any]:
        # Proceed if we have a vector store, or BM25 index, or loaded chunks.
        if not (self.vector_store or self.bm25_index or self.all_chunks):
            # try to load FAISS only if embeddings available
            if self.embeddings:
                self.load_existing_vector_store()
            if not (self.vector_store or self.bm25_index or self.all_chunks):
                raise RuntimeError("Aucun document chargé. Utilisez ingest_documents() d'abord.")

        question = question.strip()
        if len(question) < 3:
            return {"answer": "Question trop courte.", "sources": [], "relevance_score": 0.0}

        logger.info(f"Question : {question}")
        retrieval = self._retrieve_context_for_question(question)

        if not retrieval["context"].strip():
            return {"answer": "Aucune information pertinente trouvée.", "sources": [], "relevance_score": 0.0}

        result = self._generate_answer(question, retrieval["context"], retrieval["all_docs"])

        quality = "haute" if result["score"] >= 0.6 else "moyenne" if result["score"] >= 0.4 else "faible"

        return {
            "answer": result["answer"],
            "sources": retrieval["sources"],
            "question": question,
            "documents_used": retrieval["documents_count"],
            "relevance_score": round(result["score"], 2),
            "quality": quality
        }

    def get_system_info(self) -> Dict[str, Any]:
        return {
            "status": "prêt" if self.vector_store else "non initialisé",
            "fichiers_ingérés": len(self.ingested_files),
            "chunks": len(self.all_chunks) if self.all_chunks else 0,
            "chunk_llm": "phi3 (Ollama)" if self.chunk_llm else "non disponible",
            "hybrid_search": bool(self.bm25_index)
        }