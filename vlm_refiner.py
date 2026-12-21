"""
Adaptive (image-aware) concept refiner.

A vision-language model (MedGemma-4b-it, Qwen2.5-VL, ...) re-checks ONLY the concepts that
Explicd is unsure about (top-1 minus top-2 margin < tau, the same tau as the other refiners).

For every uncertain concept the VLM sees the image and a multiple-choice question about ONE
attribute (colour, border, ...). The options are the same closed list of phrases Explicd chooses
from. The VLM never sees a diagnosis label and is told not to diagnose.

  fuse mode (default): final = argmax( p_explicd * p_vlm )   (product of the two experts)
  vlm  mode          : final = argmax( p_vlm )                (VLM overrides Explicd)

Concepts with margin >= tau are never touched.

The pure logic (verify_concepts) is separate from the model code (HFVisionScorer) so it can be
tested without a GPU.
"""
import math
import numpy as np

FIELDS = ['color', 'shape', 'border', 'dermoscopic patterns', 'texture', 'symmetry', 'elevation']

TEMPLATE = ("The color is {}, the shape is {}, the border is {}, the dermoscopic patterns are {}, "
            "the texture is {}, the symmetry is {}, the elevation is {}.")

QUESTIONS = {
    'color': "the colour(s) of the lesion",
    'shape': "the overall shape of the lesion",
    'border': "the border of the lesion",
    'dermoscopic patterns': "the dermoscopic patterns (pigment network, streaks, dots, globules, veils, vessels)",
    'texture': "the surface texture of the lesion",
    'symmetry': "the symmetry of the lesion",
    'elevation': "the elevation of the lesion",
}

LETTERS = "ABCDEFGHIJKL"


def build_prompt(attribute, options):
    """Multiple-choice prompt about ONE attribute. No diagnosis, no label."""
    lines = [
        "This is a dermoscopic image of a skin lesion. Look carefully at the lesion and answer one "
        "question about its appearance. Do not diagnose the lesion.",
        f"Question: Which option best describes {QUESTIONS[attribute]}?",
    ]
    for letter, text in zip(LETTERS, options):
        lines.append(f"{letter}. {text}")
    lines.append("Answer with the single letter of the best option.")
    return "\n".join(lines)


def debiased_option_probs(score_fn, attribute, options):
    """
    Ask twice, with the options in the original and in the reversed order, and average.
    This removes most of the 'always answer A' position bias of small VLMs.
    score_fn(prompt, k) -> np.array of k probabilities (letters A..), plus the letter mass in [0,1].
    """
    k = len(options)
    p_fwd, mass_fwd = score_fn(build_prompt(attribute, options), k)
    rev = list(reversed(options))
    p_rev, mass_rev = score_fn(build_prompt(attribute, rev), k)
    p_rev = np.asarray(p_rev)[::-1]                       # map back to the original order
    p = (np.asarray(p_fwd) + p_rev) / 2.0
    p = p / max(p.sum(), 1e-12)
    return p, (mass_fwd + mass_rev) / 2.0


def verify_concepts(concept_options, explicd_probs, margins, score_fn, tau=0.2, mode="fuse"):
    """
    concept_options : {field: [phrase, ...]}      closed vocabulary (same order as Explicd's output)
    explicd_probs   : {field: np.array}           Explicd softmax per option
    margins         : {field: float}              top1 - top2 margin of Explicd
    score_fn        : callable(prompt, k) -> (probs[k], letter_mass)   (the VLM)
    Returns (final_phrases {field: str}, details [dict per uncertain concept], concept_string)
    """
    if mode not in ("fuse", "vlm"):
        raise ValueError("mode must be 'fuse' or 'vlm'")
    final, details = {}, []
    for key in FIELDS:
        options = list(concept_options[key])
        p_e = np.asarray(explicd_probs[key], dtype=float).flatten()
        p_e = p_e / max(p_e.sum(), 1e-12)
        e_idx = int(p_e.argmax())
        m = float(margins.get(key, 1.0))
        if m >= tau or len(options) < 2 or len(options) > len(LETTERS):
            final[key] = options[e_idx]
            continue
        p_v, mass = debiased_option_probs(score_fn, key, options)
        if mode == "fuse":
            fused = p_e * p_v
            fused = fused / max(fused.sum(), 1e-12)
        else:
            fused = p_v
        f_idx = int(fused.argmax())
        final[key] = options[f_idx]
        details.append({
            "concept": key, "margin": round(m, 4),
            "explicd": options[e_idx], "vlm": options[int(p_v.argmax())], "final": options[f_idx],
            "changed": f_idx != e_idx, "letter_mass": round(float(mass), 3),
        })
    concept_string = TEMPLATE.format(*[final[k] for k in FIELDS])
    return final, details, concept_string


def count_rule_violations(concepts_str):
    """Number of consistency-rule violations (same rules the other refiners use)."""
    from src.self_refiner.concept_refiner import ConceptConsistencyRules, ConceptSelfRefine
    parsed = ConceptSelfRefine(llm_refine_fn=None).parse_concepts(concepts_str)
    return len(ConceptConsistencyRules().check_consistency(parsed))


class HFVisionScorer:
    """
    Scores the letters A, B, C ... for a multiple-choice question about an image.
    Works with any HuggingFace image-text-to-text model (Gemma-3 / MedGemma, Qwen2.5-VL, ...).
    Reads the next-token scores instead of generating text, so the answer is always one of the
    given letters and is a real probability.
    """

    def __init__(self, ckpt, name="vlm", load_4bit=None, max_side=896):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.name = name
        self.max_side = max_side
        self.image = None
        self.processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
        if load_4bit is None:                                  # big checkpoints need 4-bit on one GPU
            load_4bit = any(t in ckpt.lower() for t in ("72b", "70b", "32b"))
        kwargs = dict(device_map={"": 0}, trust_remote_code=True)
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.bfloat16, **kwargs)
        except TypeError:                                      # older transformers
            self.model = AutoModelForImageTextToText.from_pretrained(ckpt, torch_dtype=torch.bfloat16, **kwargs)
        self.model.eval()
        tok = self.processor.tokenizer
        # a letter can be one token with or without a leading space: use both
        self.letter_ids = []
        for letter in LETTERS:
            ids = set()
            for variant in (letter, " " + letter):
                enc = tok.encode(variant, add_special_tokens=False)
                if enc:
                    ids.add(enc[-1])
            self.letter_ids.append(sorted(ids))

    def set_image(self, pil_image):
        img = pil_image.convert("RGB")
        img.thumbnail((self.max_side, self.max_side))
        self.image = img

    def __call__(self, prompt, k):
        torch = self.torch
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=[self.image], return_tensors="pt")
        inputs = {n: (v.to(self.model.device, dtype=self.model.dtype) if v.is_floating_point()
                      else v.to(self.model.device)) for n, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, :].float()
        logp_all = torch.log_softmax(logits, dim=-1)
        scores = []
        for ids in self.letter_ids[:k]:
            scores.append(torch.logsumexp(logp_all[ids], dim=0))
        scores = torch.stack(scores)
        letter_mass = float(torch.exp(torch.logsumexp(scores, dim=0)))   # share of probability on the letters
        probs = torch.softmax(scores, dim=0).cpu().numpy()
        return probs, letter_mass


def build_vlm_verifier(ckpt, name):
    """Returns the scorer object (has set_image(pil) and __call__(prompt, k))."""
    print(f"\n[INFO] Loading adaptive refiner '{name}' from {ckpt} ...")
    scorer = HFVisionScorer(ckpt, name=name)
    print("[INFO] Adaptive refiner ready!")
    return scorer
