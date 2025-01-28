!pip install rapidfuzz
from ragas import SingleTurnSample
from ragas.metrics import NonLLMContextPrecisionWithReference

context_precision = NonLLMContextPrecisionWithReference()

sample = SingleTurnSample(
    retrieved_contexts=["The Eiffel Tower is located in Paris."], 
    reference_contexts=["Paris is the capital of France.", "The Eiffel Tower is one of the most famous landmarks in Paris."]
)

await context_precision.single_turn_ascore(sample)


from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import NonLLMContextRecall

sample = SingleTurnSample(
    retrieved_contexts=["Paris is the capital of France."],
    reference_contexts=["Paris is the capital of France.", "The Eiffel Tower is one of the most famous landmarks in Paris."]
)

context_recall = NonLLMContextRecall()
await context_recall.single_turn_ascore(sample)

import os

os.environ['OPENAI_API_KEY'] = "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"
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
