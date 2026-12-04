
import axios from 'axios'

const API_BASE_URL = 'http://127.0.0.1:8000/api/v1'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
})

// --------------------------------------------------
// DOCUMENT TYPES
// --------------------------------------------------

export interface Document {
  document_id: string
  filename: string
  file_type: string
  size_bytes: number
  total_pages: number | null
  chunk_count: number
  status: string
  error_message?: string | null
  uploaded_at?: string
}

export interface UploadResponse {
  success: boolean
  message: string
  document: {
    document_id: string
    filename: string
    file_type: string
    size_bytes: number
    total_pages: number | null
    chunk_count: number
    status: string
    sha256: string
  }
}

export interface DocumentsResponse {
  success: boolean
  total_documents: number
  documents: Document[]
}

// --------------------------------------------------
// DOCUMENT API
// --------------------------------------------------

export async function getDocuments(): Promise<Document[]> {
  const response = await api.get<DocumentsResponse>('/documents')
  return response.data.documents
}

export async function uploadDocument(
  file: File,
  onProgress?: (progress: number) => void,
): Promise<UploadResponse> {
  const formData = new FormData()
  formData.append('file', file)

  const response = await api.post<UploadResponse>(
    '/documents/upload',
    formData,
    {
      onUploadProgress: (event) => {
        if (event.total) {
          const progress = Math.round(
            (event.loaded * 100) / event.total,
          )
          onProgress?.(progress)
        }
      },
    },
  )

  return response.data
}

export async function getDocumentDetails(
  documentId: string,
): Promise<Document> {
  const response = await api.get<{
    success: boolean
    document: Document
  }>(`/documents/${documentId}`)

  return response.data.document
}

// --------------------------------------------------
// SEMANTIC SEARCH TYPES
// --------------------------------------------------

export interface SearchResult {
  rank: number
  chunk_id: string
  filename: string
  page_number: number | null
  rrf_score: number
  semantic_score: number | null
  bm25_score: number | null
  reranker_score: number
  text: string
}

export interface SearchResponse {
  query: string
  total_results: number
  results: SearchResult[]
}

// --------------------------------------------------
// SEMANTIC SEARCH API
// --------------------------------------------------

export async function searchDocuments(
  query: string,
  topK: number = 5,
): Promise<SearchResponse> {
  const response = await api.post<SearchResponse>('/search', {
    query,
    top_k: topK,
  })

  return response.data
}

// --------------------------------------------------
// AI ASSISTANT / RAG TYPES
// --------------------------------------------------

export interface Citation {
  source_id: string
  filename: string
  page_number: number | null
  chunk_id: string
  text: string
}

export interface AskResponse {
  question: string
  answer: string
  model: string
  citations: Citation[]
}

// --------------------------------------------------
// ASK AI ASSISTANT
// --------------------------------------------------

export async function askDocuments(
  question: string,
  topK: number = 3,
): Promise<AskResponse> {
  const response = await api.post<AskResponse>('/ask', {
    question,
    top_k: topK,
  })

  return response.data
}

// --------------------------------------------------
// MODEL EVALUATION TYPES
// --------------------------------------------------

export interface RetrievalMetrics {
  precision_at_k: number
  recall_at_k: number
  mrr: number
  ndcg_at_k: number
}

export interface HybridQueryResult {
  query_id: string
  query: string
  retrieved_chunk_ids: string[]
  relevant_chunk_ids: string[]
  retrieved_count: number
  latency_ms: number
  metrics: RetrievalMetrics
}

export interface RerankedQueryResult {
  query_id: string
  query: string
  retrieved_chunk_ids: string[]
  relevant_chunk_ids: string[]
  retrieved_count: number
  reranking_latency_ms: number
  total_pipeline_latency_ms: number
  metrics: RetrievalMetrics
}

export interface HybridEvaluation {
  query_results: HybridQueryResult[]
  average_metrics: RetrievalMetrics
  average_latency_ms: number
}

export interface RerankedEvaluation {
  query_results: RerankedQueryResult[]
  average_metrics: RetrievalMetrics
  average_reranking_latency_ms: number
  average_total_latency_ms: number
}

export interface ModelComparisonResponse {
  project: string
  evaluation_type: string
  dataset: string
  evaluation_timestamp: string
  total_queries: number
  candidate_k: number
  top_k: number
  systems: {
    hybrid: HybridEvaluation
    hybrid_reranked: RerankedEvaluation
  }
}

// --------------------------------------------------
// MODEL EVALUATION API
// --------------------------------------------------


export async function getModelEvaluation(): Promise<ModelComparisonResponse> {
  const response = await api.get<ModelComparisonResponse>(
    '/evaluation',
  )

  return response.data
}

