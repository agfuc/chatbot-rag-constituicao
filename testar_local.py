"""
Script para testar o RAG localmente via terminal,
sem precisar do WhatsApp/Twilio.
"""
import os
from dotenv import load_dotenv
load_dotenv()

# ⚠️ Certifique-se de que o arquivo .env existe com GROQ_API_KEY preenchido

from rag_engine import RAGEngine

def main():
    rag = RAGEngine(pdf_path="documento.pdf")

    print("=" * 50)
    print("🤖 Chatbot RAG - Modo Terminal")
    print("Digite 'sair' para encerrar")
    print("=" * 50)

    while True:
        pergunta = input("\nVocê: ").strip()

        if pergunta.lower() in ["sair", "exit", "quit"]:
            print("Encerrando...")
            break

        if not pergunta:
            continue

        resposta = rag.responder(pergunta)
        print(f"\n🤖 Bot: {resposta}")

if __name__ == "__main__":
    main()
