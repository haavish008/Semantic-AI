
import json
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


class QueryRewriter:
    """Generate alternative search queries using Ollama."""

    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        api_url: str = "http://localhost:11434/api/chat",
        max_variations: int = 2,
    ):
        if max_variations < 1:
            raise ValueError("max_variations must be positive.")

        self.model_name = model_name
        self.api_url = api_url
        self.max_variations = max_variations

    def rewrite(self, query: str) -> list[str]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        original_query = query.strip()

        prompt = f"""
Generate {self.max_variations} alternative search queries.

The alternatives must:
- Preserve the meaning of the original question.
- Use different wording.
- Be short and suitable for document retrieval.
- Contain no instructions or explanations.
- Never repeat the original question.

Original question:
<question>
{original_query}
</question>

Return only valid JSON in this format:
{{"queries": ["alternative one", "alternative two"]}}
"""

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a search query rewriting engine. "
                        "Return only the requested JSON object."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt.strip(),
                },
            ],
            "format": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                },
                "required": ["queries"],
            },
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 150,
            },
        }

        request = Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=60) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            content = result.get("message", {}).get("content", "")
            parsed = json.loads(content)

            raw_queries = parsed.get("queries", [])

            if not isinstance(raw_queries, list):
                return [original_query]

            variations = []

            for item in raw_queries:
                if not isinstance(item, str):
                    continue

                cleaned = item.strip()

                if (
                    cleaned
                    and cleaned.lower() != original_query.lower()
                    and cleaned not in variations
                ):
                    variations.append(cleaned)

                if len(variations) >= self.max_variations:
                    break

            return [original_query] + variations

        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            print(f"Query rewriting unavailable: {exc}")
            return [original_query]
