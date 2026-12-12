from numbers import Integral
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.decoder.viterbi import viterbi
from src.preprocessing.tokenizer import tokenize


def _call_viterbi(
    tokens: List[str],
    model: Any,
    decoder_fn: Optional[Callable[[List[str], Any], List[Any]]] = None,
) -> List[str]:
    """Run the Viterbi decoder and normalize tag indices or labels to strings."""
    fn = decoder_fn or viterbi
    raw_tags = fn(tokens, model)

    tags_list = getattr(model, "tags", None)
    normalized: List[str] = []
    for tag in raw_tags:
        if (
            isinstance(tag, Integral)
            and not isinstance(tag, bool)
            and tags_list is not None
            and 0 <= int(tag) < len(tags_list)
        ):
            normalized.append(str(tags_list[int(tag)]))
        else:
            normalized.append(str(tag))

    if len(normalized) != len(tokens):
        raise ValueError(
            f"Decoder returned {len(normalized)} tags for {len(tokens)} tokens."
        )
    return normalized


def is_unknown_token(token: str, model: Any) -> bool:
    """Return True if a token is outside the model's known vocabulary."""
    if hasattr(model, "is_unknown"):
        return bool(model.is_unknown(token))

    vocab = getattr(model, "vocab", None)
    if vocab is not None:
        known = set(vocab)
        known.discard("<UNK>")
        return token not in known

    return False


def tag_sentence_detailed(
    sentence: str,
    model: Any,
    decoder_fn: Optional[Callable[[List[str], Any], List[Any]]] = None,
) -> List[Dict[str, Any]]:
    """Tokenize a sentence, decode POS tags, and mark unknown (<UNK>) words."""
    if not isinstance(sentence, str):
        raise TypeError("Sentence must be a string")

    vocab = getattr(model, "vocab", None)
    tokens = tokenize(sentence, vocabulary=vocab)
    if not tokens:
        return []

    pred_tags = _call_viterbi(tokens, model, decoder_fn=decoder_fn)
    output: List[Dict[str, Any]] = []
    for token, tag in zip(tokens, pred_tags):
        unknown = is_unknown_token(token, model)
        output.append(
            {
                "word": token,
                "tag": tag,
                "is_unknown": unknown,
                "status": "Unknown (<UNK>)" if unknown else "Known",
            }
        )
    return output


def tag_sentence(
    sentence: str,
    model: Any,
    decoder_fn: Optional[Callable[[List[str], Any], List[Any]]] = None,
) -> List[Tuple[str, str]]:
    """Return [(word, predicted_tag), ...] for a single sentence."""
    return [
        (item["word"], item["tag"])
        for item in tag_sentence_detailed(sentence, model, decoder_fn=decoder_fn)
    ]


def tag_sentences(
    sentences: List[str],
    model: Any,
    decoder_fn: Optional[Callable[[List[str], Any], List[Any]]] = None,
) -> List[List[Tuple[str, str]]]:
    """Batch POS tagging helper for downstream corpus processing (e.g., GPAC)."""
    return [tag_sentence(s, model, decoder_fn=decoder_fn) for s in sentences]