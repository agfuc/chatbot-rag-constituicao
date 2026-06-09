import os
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from rag_engine import RAGEngine

app = Flask(__name__)

# Inicializa o motor RAG com o PDF escolhido
rag = RAGEngine(pdf_path="documento.pdf")

@app.route("/webhook", methods=["POST"])
def webhook():
    """Recebe mensagens do WhatsApp via Twilio e responde usando RAG."""
    incoming_msg = request.values.get("Body", "").strip()
    sender = request.values.get("From", "")

    print(f"[{sender}] Pergunta: {incoming_msg}")

    # Busca resposta no PDF via RAG
    resposta = rag.responder(incoming_msg)

    print(f"[{sender}] Resposta: {resposta}")

    # Monta resposta Twilio
    resp = MessagingResponse()
    resp.message(resposta)
    return str(resp)

if __name__ == "__main__":
    # debug=False evita que o Flask reinicie e perca o índice RAG
    app.run(debug=False, port=5000)
