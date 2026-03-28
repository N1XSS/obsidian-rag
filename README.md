# Obsidian RAG

Sistema de **Retrieval-Augmented Generation** para Obsidian vaults sincronizados via [LiveSync](https://github.com/vrtmrz/obsidian-livesync) + CouchDB.

Permite que qualquer LLM consulte semanticamente o conteúdo das suas notas do Obsidian via API REST.

## Arquitetura

```
CouchDB (LiveSync) ──→ Vault Bridge API ──→ Markdown Chunker ──→ Gemini Embeddings ──→ Qdrant
    (source of truth)     (read-only)         (semantic split)     (gemini-embedding-001)  (vector store)
                                                                          ↓
                                              API /search ←────── Hybrid Search (Semantic + BM25)
```

### Componentes

| Componente | Tecnologia | Papel |
|---|---|---|
| **Vector DB** | Qdrant | Armazenamento e busca vetorial |
| **Embeddings** | Google Gemini `gemini-embedding-001` | Geração de embeddings (3072 dim) |
| **Chunking** | Markdown-aware | Split por headings/seções com hierarchy |
| **Reranking** | BM25 híbrido | Combina similaridade semântica + keyword |
| **Sync** | CouchDB `_changes` via SSE | Atualização incremental em tempo real |
| **API** | FastAPI | Endpoint REST para busca semântica |

### Chunking Inteligente

- Parse de frontmatter YAML (tags, title, date)
- Split por headings (H1, H2, H3) mantendo hierarquia
- Seções grandes são sub-divididas por parágrafos com overlap
- Cada chunk preserva: `note_path`, `heading_hierarchy`, `tags`, `folder`, `mtime`, `wikilinks`

## Endpoints

### `GET /health`
Health check.

### `GET /status`
Status da collection Qdrant (total de vetores, etc.).

### `POST /search`
Busca semântica principal.

```json
{
  "query": "como configurar SAP HANA",
  "limit": 10,
  "folder": "01 - Áreas",
  "tag": "sap",
  "rerank": true,
  "score_threshold": 0.3
}
```

**Resposta:**
```json
{
  "query": "como configurar SAP HANA",
  "results": [
    {
      "text": "Configuração do Sistema > Parâmetros...",
      "note_path": "01 - Áreas/Bancos de Dados/SAP HANA - Documentação.md",
      "chunk_index": 3,
      "heading_hierarchy": ["Configuração do Sistema", "Parâmetros"],
      "tags": ["sap", "database"],
      "folder": "01 - Áreas/Bancos de Dados",
      "score": 0.89,
      "combined_score": 0.92,
      "bm25_score": 0.95
    }
  ],
  "total": 1
}
```

### `GET /search?q=...`
Versão GET para testes rápidos.

```bash
curl "http://localhost:8430/search?q=automação+processos&limit=5"
```

### `POST /index`
Reindexação completa do vault.

### `POST /index/note?path=...`
Re-indexar uma nota específica.

## Setup

### Pré-requisitos

- Docker + Docker Compose
- [Vault Bridge](https://github.com/N1XSS/vault-bridge) rodando (acesso ao CouchDB do Obsidian LiveSync)
- Google Gemini API key ([obter grátis](https://aistudio.google.com/apikey))

### 1. Clone e configure

```bash
git clone https://github.com/N1XSS/obsidian-rag.git
cd obsidian-rag
cp .env.example .env
# Edite .env com suas credenciais
```

### 2. Configure o `.env`

```env
VAULT_BRIDGE_API_KEY=sua-api-key-do-vault-bridge
GEMINI_API_KEY=sua-gemini-api-key
COUCHDB_URL=http://localhost:5984
COUCHDB_USER=admin
COUCHDB_PASSWORD=sua-senha-couchdb
COUCHDB_DB=obsidian-livesync
RAG_API_KEY=  # opcional, para proteger a API
```

### 3. Suba os containers

```bash
docker compose up -d
```

### 4. Indexação inicial

```bash
curl -X POST http://localhost:8430/index
```

A indexação pode levar alguns minutos dependendo do tamanho do vault.

### 5. Teste a busca

```bash
curl "http://localhost:8430/search?q=como+configurar+SAP"
```

## Sync Incremental

O sistema conecta automaticamente ao SSE stream do Vault Bridge (`/api/events`) e re-indexa notas quando detecta mudanças no CouchDB. Nenhuma configuração adicional necessária.

## Uso com LLMs

Exemplo de system prompt para Claude/GPT:

```
Você tem acesso a uma base de conhecimento via API. Para buscar informações relevantes, faça:

POST http://localhost:8430/search
Content-Type: application/json

{"query": "sua pergunta aqui", "limit": 5}

Use os resultados para fundamentar suas respostas.
```

## Desenvolvimento Local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Suba apenas o Qdrant
docker run -d -p 6333:6333 qdrant/qdrant:v1.13.2

# Rode a API
uvicorn app.main:app --reload --port 8430
```
