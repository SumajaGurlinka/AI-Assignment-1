from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
import os
from dotenv import load_dotenv


load_dotenv()
app = Flask(__name__)
CORS(app)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# ── Complex Few-shot Examples ──
FEW_SHOT_EXAMPLES = """
Here are some examples of detailed, expert-level answers:

Q: How does transformer architecture work in large language models?
A: Transformer architecture is the backbone of modern LLMs like GPT and BERT. It uses a mechanism called "self-attention" which allows every token in a sequence to attend to every other token simultaneously — unlike RNNs which process sequentially. The architecture has two main components: the encoder (understands input context) and decoder (generates output). Multi-head attention runs multiple attention operations in parallel, capturing different relationships between tokens. Positional encoding is added since transformers have no inherent sense of order. Layer normalization and residual connections stabilize training of deep networks. This parallel processing makes transformers significantly faster to train than sequential models.

Q: What is the difference between supervised, unsupervised, and reinforcement learning?
A: Supervised learning trains on labeled data — the model learns a mapping from inputs to known outputs (e.g., image classification). Unsupervised learning finds hidden patterns in unlabeled data without predefined outputs (e.g., clustering customer segments). Reinforcement learning trains an agent through trial and error — it takes actions in an environment, receives rewards or penalties, and learns a policy to maximize cumulative reward over time (e.g., game playing AI). The key distinction: supervised needs labels, unsupervised needs none, and reinforcement learning needs a reward signal instead of labels.

Q: How does RAG (Retrieval Augmented Generation) improve LLM accuracy?
A: RAG addresses the hallucination problem in LLMs by grounding responses in retrieved factual documents. Instead of relying solely on parametric knowledge baked into model weights during training, RAG dynamically retrieves relevant documents from an external knowledge base at inference time using vector similarity search. The retrieved context is injected into the prompt alongside the user query, giving the LLM factual, up-to-date information to reason over. This reduces hallucinations, enables knowledge updates without retraining, and provides source attribution. The tradeoff is added latency and retrieval quality dependency.

Now answer the following question with the same level of technical depth, clarity and structure:
"""

# ── Complex Chain-of-Thought ──
CHAIN_OF_THOUGHT_PREFIX = """
You are an expert analyst. Before answering, reason through the problem systematically:

[ANALYSIS]
- Decompose the problem into its core components
- Identify underlying principles and mechanisms
- Consider edge cases and limitations
- Evaluate trade-offs and alternative perspectives

[REASONING]
- Build your answer logically from first principles
- Connect concepts with clear cause-effect relationships
- Use concrete technical examples where applicable

[CONCLUSION]
- Summarize the key insight concisely
- Highlight what makes this concept important or unique

Now apply this framework to answer:
"""

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    role     = data.get("role", "You are a helpful tutor")
    style    = data.get("style", "zero-shot")
    question = data.get("question", "")

    # ── Build prompt based on style ──
    if style == "few-shot":
        prompt = FEW_SHOT_EXAMPLES + f"Q: {question}\nA:"

    elif style == "chain-of-thought":
        prompt = CHAIN_OF_THOUGHT_PREFIX + f"\nQuestion: {question}"

    else:
        # Zero-shot
        prompt = f"""Answer the following question with technical accuracy and depth.
Provide concrete examples, explain underlying mechanisms, and highlight real-world implications.

Question: {question}"""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": role},
            {"role": "user",   "content": prompt}
        ],
        max_tokens=1000,
        temperature=0.7
    )

    answer = response.choices[0].message.content
    return jsonify({
        "answer": answer,
        "style_used": style,
        "prompt_sent": prompt
    })

if __name__ == "__main__":
    app.run(debug=True)