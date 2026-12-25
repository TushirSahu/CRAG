import hashlib


class FakeEmbedder:
    def embed(self, texts):
        return [self._vector(text) for text in texts]

    def _vector(self, text):
        vector = [0.01] * 32
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
        return vector


class FakeLLM:
    """Returns queued responses per schema; the last response for a schema repeats."""

    def __init__(self, responses):
        self.responses = {schema: list(queue) for schema, queue in responses.items()}
        self.prompts = []
        self.usage = []

    def generate(self, prompt, schema):
        self.prompts.append((schema, prompt))
        queue = self.responses[schema]
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(response, Exception):
            raise response
        return response

    def prompts_for(self, schema):
        return [prompt for used, prompt in self.prompts if used is schema]


class FakeStore:
    def __init__(self, *results):
        self.results = list(results)
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class FakeWeb:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        if isinstance(self.docs, Exception):
            raise self.docs
        return self.docs
