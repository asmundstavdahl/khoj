from abc import ABC, abstractmethod
from typing import List

import openai

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

from tqdm import trange


class BaseEncoder(ABC):
    @abstractmethod
    def __init__(self, model_name: str, device=None, **kwargs): ...

    @abstractmethod
    def encode(self, entries: List[str], device=None, **kwargs): ...


class OpenAI(BaseEncoder):
    def __init__(self, model_name, client: openai.OpenAI, device=None):
        self.model_name = model_name
        self.openai_client = client
        self.embedding_dimensions = None

    def encode(self, entries, device=None, **kwargs):
        embedding_tensors = []

        for index in trange(0, len(entries)):
            processed_entry = entries[index].replace("\n", " ")

            try:
                response = self.openai_client.embeddings.create(input=processed_entry, model=self.model_name)
                if TORCH_AVAILABLE:
                    embedding_tensors += [torch.tensor(response.data[0].embedding, device=device)]
                else:
                    embedding_tensors += [response.data[0].embedding]
                self.embedding_dimensions = len(response.data[0].embedding) if not self.embedding_dimensions else 1536
            except Exception as e:
                print(
                    f"Failed to encode entry {index} of length: {len(entries[index])}\n\n{entries[index][:1000]}...\n\n{e}"
                )
                if TORCH_AVAILABLE:
                    embedding_tensors += [torch.zeros(self.embedding_dimensions, device=device)]
                else:
                    embedding_tensors += [[0.0] * self.embedding_dimensions]

        if TORCH_AVAILABLE:
            return torch.stack(embedding_tensors)
        else:
            import numpy as np
            return np.array(embedding_tensors)
