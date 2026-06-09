# 🤖 Chatbot RAG via WhatsApp

Chatbot corporativo inteligente que responde perguntas em linguagem natural com base em um documento PDF, usando a arquitetura **RAG (Retrieval-Augmented Generation)**.

## 🏗️ Arquitetura

```
Usuário (WhatsApp) → Twilio Webhook → Flask → LangChain RAG → Groq (LLaMA 3.1) → Resposta
```

**Tecnologias:**
- **Python 3.11+**
- **LangChain** — orquestração do pipeline RAG
- **FAISS** — banco de vetores local para busca por similaridade
- **sentence-transformers/all-MiniLM-L6-v2** — embeddings semânticos (roda localmente)
- **Groq + LLaMA 3.1 8B Instant** — geração de respostas (API gratuita)
- **Twilio** — integração com WhatsApp
- **Flask** — servidor web para receber os webhooks

---

## ⚙️ Como rodar

### 1. Clone o repositório
```bash
git clone https://github.com/seu-usuario/rag-whatsapp.git
cd rag-whatsapp
```

### 2. Crie e ative o ambiente virtual
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Configure as variáveis de ambiente
```bash
cp env.example .env
# Edite o .env com suas chaves de API
```

**Chaves necessárias:**
- `GROQ_API_KEY`: obtenha gratuitamente em https://console.groq.com/keys
- `TWILIO_ACCOUNT_SID` e `TWILIO_AUTH_TOKEN`: obtenha em https://console.twilio.com

### 5. Adicione seu PDF
Coloque o arquivo PDF na raiz do projeto com o nome `documento.pdf`.

### 6. Teste localmente (sem WhatsApp)
```bash
python testar_local.py
```

### 7. Rode o servidor Flask
```bash
python app.py
```

### 8. Exponha o servidor com ngrok (para o Twilio alcançar)
```bash
ngrok http 5000
```
Copie a URL gerada (ex: `https://abc123.ngrok.io`) e configure no painel Twilio:  
**Sandbox Settings → When a message comes in → `https://abc123.ngrok.io/webhook`**

### 9. Configure o WhatsApp Sandbox no Twilio
1. Acesse [console.twilio.com](https://console.twilio.com)
2. Vá em **Messaging → Try it Out → Send a WhatsApp message**
3. Escaneie o QR code com seu WhatsApp
4. Configure o webhook conforme passo 8

---

## 🧠 Como o RAG funciona

1. **Indexação** (ao iniciar): O PDF é carregado, dividido em chunks de 1000 caracteres com overlap de 200, filtrado para remover trechos de baixa qualidade, convertido em vetores semânticos pelo `all-MiniLM-L6-v2` e indexado no FAISS.

2. **Recuperação** (a cada pergunta): A pergunta é convertida em vetor e os 4 chunks mais similares são recuperados do FAISS por similaridade de cosseno.

3. **Geração**: Os chunks recuperados são enviados ao LLaMA 3.1 via Groq como contexto. Um prompt rígido instrui o modelo a responder **somente** com base nesse contexto, evitando alucinações. Quando a resposta não está no PDF, o bot responde: *"Não encontrei essa informação no documento."*

---

## 📁 Estrutura do projeto

```
rag-whatsapp/
├── app.py              # Servidor Flask + Webhook Twilio
├── rag_engine.py       # Pipeline RAG (LangChain + FAISS + Groq)
├── testar_local.py     # Teste via terminal (sem WhatsApp)
├── documento.pdf       # Base de conhecimento (não versionada)
├── requirements.txt    # Dependências Python
├── env.example         # Template de variáveis de ambiente
└── README.md
```

---

## 📋 Requisitos

- Python 3.11+
- Conta Groq (gratuita): https://console.groq.com
- Conta Twilio (gratuita): https://twilio.com
- ngrok (para desenvolvimento local): https://ngrok.com
