import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from typing import List

import os
from dotenv import load_dotenv
load_dotenv()


def filtrar_chunks(chunks: List[Document]) -> List[Document]:
    """Remove chunks de baixa qualidade como listas de assinaturas."""
    filtrados = []
    for chunk in chunks:
        texto = chunk.page_content.strip()
        palavras = texto.split()
        if len(palavras) < 20:
            continue
        virgulas = texto.count("–") + texto.count("-")
        if virgulas > 15:
            continue
        filtrados.append(chunk)
    print(f"  🧹 Chunks após filtragem: {len(filtrados)} (removidos {len(chunks) - len(filtrados)})")
    return filtrados


# ─────────────────────────────────────────────
# Prompt que FORÇA o modelo a usar só o PDF
# ─────────────────────────────────────────────
PROMPT_TEMPLATE = """
Você é um assistente corporativo especializado. Responda APENAS com base no contexto abaixo.
Se a pergunta não puder ser respondida com as informações fornecidas, diga exatamente:
"Não encontrei essa informação no documento. Tente reformular a pergunta."

Não invente, não use conhecimento externo. Seja objetivo e claro.

Contexto:
{context}

Pergunta: {question}

Resposta:"""


class RAGEngine:
    def __init__(self, pdf_path: str):
        """
        Inicializa o motor RAG:
        1. Carrega o PDF
        2. Divide em chunks
        3. Filtra chunks ruins
        4. Gera embeddings semânticos com sentence-transformers
        5. Indexa no FAISS
        6. Configura a chain de QA com Groq
        """
        print("🔄 Inicializando RAG Engine...")

        groq_api_key = os.environ["GROQ_API_KEY"]

        # 1. CARREGAMENTO DO PDF
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        print(f"✅ PDF carregado: {len(pages)} páginas")

        # 2. DIVISÃO EM CHUNKS
        # chunk_size: tamanho de cada pedaço de texto (em caracteres)
        # chunk_overlap: sobreposição entre chunks para não perder contexto
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " "]
        )
        chunks = splitter.split_documents(pages)
        print(f"✅ Texto dividido em {len(chunks)} chunks")

        # 3. FILTRAGEM de chunks ruins
        chunks = filtrar_chunks(chunks)

        # 4. EMBEDDINGS semânticos com sentence-transformers (roda local)
        # Este modelo entende o SIGNIFICADO das frases, não só palavras-chave
        print("⏳ Carregando modelo de embeddings (primeira vez demora ~1 min)...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
        print("✅ Modelo de embeddings carregado!")

        # 5. INDEXAÇÃO NO FAISS (banco de vetores local)
        print("⏳ Gerando embeddings para todos os chunks...")
        self.vectorstore = FAISS.from_documents(chunks, embeddings)
        print("✅ Índice FAISS criado com sucesso")

        # 6. RETRIEVER: busca os 4 chunks mais relevantes por pergunta
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        # 7. LLM: Groq com Llama 3.1 (rápido e gratuito)
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=groq_api_key,
            temperature=0.1
        )

        # 8. PROMPT personalizado
        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

        # 9. CHAIN RAG: une retriever + prompt + LLM
        def formatar_docs(docs):
            self._ultima_fonte = docs
            return "\n\n".join(doc.page_content for doc in docs)

        self._ultima_fonte = []
        self.chain = (
            {"context": retriever | formatar_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        print("✅ RAG Engine pronto!\n")

    def responder(self, pergunta: str) -> str:
        """Recebe uma pergunta e retorna a resposta baseada no PDF."""
        try:
            resposta = self.chain.invoke(pergunta)
            for i, doc in enumerate(self._ultima_fonte):
                pagina = doc.metadata.get("page", "?")
                print(f"  📄 Chunk {i+1} (pág. {pagina}): {doc.page_content[:80]}...")
            return resposta.strip()
        except Exception as e:
            print(f"Erro no RAG: {e}")
            return "Ocorreu um erro ao processar sua pergunta. Tente novamente."
