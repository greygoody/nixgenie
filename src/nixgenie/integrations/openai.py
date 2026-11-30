import json

from openai import OpenAI
from pydantic import BaseModel

from nixgenie.system.observations import CATALOG


class Selection(BaseModel):
    observations: list[str]


class OpenAIPlanner:
    def __init__(self, model: str):
        self.model = model
        self.client = OpenAI(timeout=30, max_retries=0)

    def __call__(self, question: str) -> list[str]:
        # Only the explicitly submitted question and public capability catalog
        # are transmitted. Local knowledge and evidence stay on the host.
        response = self.client.responses.parse(
            model=self.model,
            store=False,
            max_output_tokens=512,
            input=[
                {
                    "role": "developer",
                    "content": (
                        "Select relevant observation IDs from this catalog. "
                        "Return an empty list if insufficient. "
                        + json.dumps(CATALOG)
                    ),
                },
                {"role": "user", "content": question},
            ],
            text_format=Selection,
        )
        if response.output_parsed is None:
            return []
        return response.output_parsed.observations
