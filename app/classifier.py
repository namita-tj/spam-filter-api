"""DistilBERT spam classifier and its Integrated Gradients explainer.

TensorFlow is imported lazily so the rest of the service (and its tests) can run
without it.
"""

import json
import os
from pathlib import Path

from app.explain import Explanation, completeness_error, merge_wordpieces, pick_baseline

# Hugging Face TF models need Keras 2 (the tf_keras package); TensorFlow 2.16+ defaults to Keras 3.
# Must be set before TensorFlow is first imported.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

DEFAULT_MAX_LENGTH = 512


def trained_max_length(model_dir: Path | str) -> int:
    """The max length used in training, so serving truncates emails the same way."""
    path = Path(model_dir) / "training_config.json"
    if path.is_file():
        return int(json.loads(path.read_text()).get("max_length", DEFAULT_MAX_LENGTH))
    return DEFAULT_MAX_LENGTH


class DistilBertClassifier:
    def __init__(
        self, model_dir: Path | str, max_length: int | None = None, tokenizer=None, model=None
    ):
        import tensorflow as tf

        self._tf = tf
        if tokenizer is None or model is None:
            from transformers import AutoTokenizer, TFAutoModelForSequenceClassification

            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = TFAutoModelForSequenceClassification.from_pretrained(model_dir)
        self._tokenizer = tokenizer
        self._model = model
        self._max_length = max_length or trained_max_length(model_dir)

    def _encode(self, text: str):
        return self._tokenizer(
            text, return_tensors="tf", truncation=True, max_length=self._max_length
        )

    def spam_probability(self, text: str) -> float:
        logits = self._model(**self._encode(text)).logits
        return float(self._tf.nn.softmax(logits, axis=-1).numpy()[0][1])

    def spam_probabilities(self, texts: list[str], batch_size: int = 16) -> list[float]:
        """Batched version, used by the evaluation scripts."""
        tf = self._tf
        probs: list[float] = []
        for start in range(0, len(texts), batch_size):
            batch = self._tokenizer(
                texts[start:start + batch_size],
                return_tensors="tf",
                truncation=True,
                max_length=self._max_length,
                padding=True,
            )
            logits = self._model(**batch).logits
            probs.extend(tf.nn.softmax(logits, axis=-1).numpy()[:, 1].tolist())
        return probs

    def explain(self, text: str, steps: int = 32, batch_size: int = 16) -> Explanation:
        """Integrated Gradients on the input embeddings.

        Attributes the spam margin (spam logit minus ham logit), not the softmax
        probability: the probability saturates near 0/1, so gradients vanish and
        every word gets a weight near zero on confident predictions.

        Baseline: [CLS]/[SEP] kept, every other token replaced by [PAD] or [MASK],
        whichever scores less spam (a baseline that already looks like spam leaves
        nothing to attribute). Weights are summed over the embedding dimension
        and merged into words. convergence_delta is the relative completeness
        error, see explain.completeness_error.
        """
        tf = self._tf
        encoded = self._encode(text)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        embedding_matrix = self._model.get_input_embeddings().weight
        special = {self._tokenizer.cls_token_id, self._tokenizer.sep_token_id}
        ids = input_ids.numpy()[0].tolist()
        x = tf.gather(embedding_matrix, input_ids)  # (1, seq, dim)

        def margin(embeds, mask):
            logits = self._model(input_ids=None, inputs_embeds=embeds, attention_mask=mask).logits
            return logits[:, 1] - logits[:, 0]

        candidates = []
        for fill in (self._tokenizer.pad_token_id, self._tokenizer.mask_token_id):
            if fill is None:
                continue
            ids_b = [i if i in special else fill for i in ids]
            emb_b = tf.gather(embedding_matrix, tf.constant([ids_b]))
            candidates.append((float(margin(emb_b, attention_mask).numpy()[0]), emb_b))
        m_baseline, baseline = pick_baseline(candidates)
        m_input = float(margin(x, attention_mask).numpy()[0])
        diff = x - baseline

        alphas = tf.linspace(0.0, 1.0, steps + 1)
        grads = []
        for start in range(0, steps + 1, batch_size):
            alpha = tf.reshape(alphas[start:start + batch_size], (-1, 1, 1))
            interpolated = baseline + alpha * diff
            mask = tf.repeat(attention_mask, tf.shape(interpolated)[0], axis=0)
            with tf.GradientTape() as tape:
                tape.watch(interpolated)
                out = margin(interpolated, mask)
            grads.append(tape.gradient(out, interpolated))
        grads = tf.concat(grads, axis=0)

        # Trapezoidal rule over the path, then attribution = (x - baseline) * mean gradient.
        avg_grads = tf.reduce_mean((grads[:-1] + grads[1:]) / 2.0, axis=0, keepdims=True)
        token_scores = tf.reduce_sum(diff * avg_grads, axis=-1).numpy()[0].tolist()

        tokens = self._tokenizer.convert_ids_to_tokens(ids)
        return Explanation(
            method="integrated_gradients",
            spam_probability=self.spam_probability(text),
            words=merge_wordpieces(tokens, token_scores),
            convergence_delta=completeness_error(token_scores, m_input, m_baseline),
        )
