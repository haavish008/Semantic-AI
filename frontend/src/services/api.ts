const API_BASE_URL = 'http://127.0.0.1:8000'

export interface Document {
  document_id: string
  filename: string
  file_type: string
  size_bytes: number
  chunk_count: number
  status?: string
  uploaded_at?: string
  [key: string]: unknown
}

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
// MODEL EVALUATION TYPES
// --------------------------------------------------

export interface EvaluationMetrics {
  precision_at_k: number
  recall_at_k: number
  mrr: number
  ndcg_at_k: number
}

export interface EvaluationQueryResult {
  query_id: string
  query: string
  rewritten_queries?: string[]
  retrieved_chunk_ids: string[]
  metrics: EvaluationMetrics
  retrieval_latency_ms: number
  reranking_latency_ms: number
  rewrite_latency_ms?: number
  total_latency_ms: number
}

export interface EvaluationSystem {
  query_results: EvaluationQueryResult[]
  average_metrics: EvaluationMetrics
  average_total_latency_ms: number
  average_rewrite_latency_ms?: number
  average_retrieval_latency_ms?: number
  average_reranking_latency_ms?: number
}

export interface ModelComparisonResponse {
  project?: string
  evaluation_type?: string
  dataset: string
  evaluation_timestamp: string
  total_queries: number
  candidate_k: number
  top_k: number
  systems: {
    hybrid_reranked: EvaluationSystem
    multi_query_reranked: EvaluationSystem
  }
}

// --------------------------------------------------
// ERROR HANDLING
// --------------------------------------------------

async function parseErrorResponse(response: Response): Promise<Error> {
  let message = `Request failed (${response.status})`

  try {
    const data = await response.json()
    if (typeof data.detail === 'string') {
      message = data.detail
    } else if (typeof data.message === 'string') {
      message = data.message
    }
  } catch {
    // Keep the fallback error message.
  }

  return new Error(message)
}

// --------------------------------------------------
// DOCUMENT APIs
// --------------------------------------------------

export async function getDocuments(): Promise<Document[]> {
  const response = await fetch(`${API_BASE_URL}/api/v1/documents`)

  if (!response.ok) {
    throw await parseErrorResponse(response)
  }

  const data = await response.json()
  return data.documents ?? []
}

export function uploadDocument(
  file: File,
  onProgress?: (value: number) => void,
): Promise<{ success: boolean; message: string; document: Document }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()

    xhr.open('POST', `${API_BASE_URL}/api/v1/documents/upload`)

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        const progress = Math.round((event.loaded / event.total) * 100)
        onProgress(progress)
      }
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText))
        } catch {
          reject(new Error('Invalid upload response from server.'))
        }
      } else {
        try {
          const data = JSON.parse(xhr.responseText)
          reject(new Error(data.detail || 'Document upload failed.'))
        } catch {
          reject(new Error('Document upload failed.'))
        }
      }
    }

    xhr.onerror = () => {
      reject(new Error('Network error while uploading document.'))
    }

    xhr.onabort = () => {
      reject(new Error('Document upload was cancelled.'))
    }

    const formData = new FormData()
    formData.append('file', file)
    xhr.send(formData)
  })
}

// --------------------------------------------------
// SEARCH API
// --------------------------------------------------

export async function searchDocuments(
  query: string,
  topK: number = 5,
): Promise<SearchResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/search`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      query,
      top_k: topK,
    }),
  })

  if (!response.ok) {
    throw await parseErrorResponse(response)
  }

  return response.json()
}

// --------------------------------------------------
// MODEL EVALUATION API
// --------------------------------------------------

export async function getModelEvaluation(): Promise<ModelComparisonResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/evaluation`)

  if (!response.ok) {
    throw await parseErrorResponse(response)
  }

  return response.json()
}
