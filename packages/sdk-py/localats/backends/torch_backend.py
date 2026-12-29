"""Offline 1B reader with the training checkpoint's three heads."""
from __future__ import annotations

import math
from pathlib import Path

from ..types import ReaderOutput
from .pack import manifest_jd_only_bio, read_pack, model_info


def build_reader_class():
    """Lazily define PyTorch module so non-ML local tests can inspect package safely."""
    import torch
    from torch import nn

    class TechATSReader(nn.Module):
        """Single-pass joint reader for JD + Resume up to 8,192 tokens.

        Inputs:
            input_ids: [1, N] int64
            attention_mask: [1, N] int64 (1 = valid token, 0 = pad)
            resume_mask: [1, N] float32 (1.0 = resume token, 0.0 = JD/special/pad)
            req_membership: [R, N] float32 (row-normalized token weights per JD requirement)

        Outputs:
            token_states: [1, N, D] float32
            req_bio_logits: [1, N, 5] float32 (O, B-REQ, I-REQ, B-PREF, I-PREF)
            evidence_logits: [R, N] float32 (masked to -1e4 outside resume_mask)
            support_logits: [R, 4] float32 (supported, partial, not_evidenced, contradicted)
        """

        def __init__(self, encoder: nn.Module, *, use_null_evidence_slot: bool = False, support_head_type: str = "flat"):
            super().__init__()
            self.encoder = encoder
            width = int(encoder.config.hidden_size)
            self.width = width
            self.scale = 1.0 / math.sqrt(width)
            self.use_null_evidence_slot = bool(use_null_evidence_slot)
            self.support_head_type = str(support_head_type)

            # Head 1: Fused JD requirement BIO + necessity tagger
            self.req_bio = nn.Linear(width, 5)

            # Head 2: Bilinear requirement -> resume evidence attention (+ optional v2 null slot)
            self.evidence_query = nn.Linear(width, width, bias=False)
            self.evidence_key = nn.Linear(width, width, bias=False)
            if self.use_null_evidence_slot:
                self.null_evidence_key = nn.Parameter(torch.zeros(width))
                self.null_evidence_value = nn.Parameter(torch.zeros(width))

            # Head 3: 4-way requirement support classifier (flat or factored)
            if self.support_head_type == "flat":
                self.support = nn.Sequential(
                    nn.Linear(width * 4, 256),
                    nn.GELU(),
                    nn.Linear(256, 4),
                )
            elif self.support_head_type == "factored":
                self.support = nn.Sequential(
                    nn.Linear(width * 4, 256),
                    nn.GELU(),
                )
                self.support_presence = nn.Linear(256, 1)
                self.support_refutation = nn.Linear(256, 1)
                self.support_sufficiency = nn.Linear(256, 1)
            else:
                raise ValueError(f"Unsupported support_head_type: {self.support_head_type!r}")

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            resume_mask: torch.Tensor,
            req_membership: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            states = out.last_hidden_state  # [1, N, D]
            req_bio_logits = self.req_bio(states)  # [1, N, 5]
            if req_membership is None or req_membership.shape[0] == 0:
                empty_evidence = states.new_empty((0, states.shape[1]))
                empty_support = states.new_empty((0, 4))
                return states, req_bio_logits, empty_evidence, empty_support
            hidden = states[0]  # [N, D]

            # Pool each JD requirement span using normalized membership matrix [R, N]
            req_vecs = torch.matmul(req_membership, hidden)  # [R, D]

            # Bilinear attention strictly over resume tokens
            q = self.evidence_query(req_vecs)  # [R, D]
            k = self.evidence_key(hidden)  # [N, D]
            raw_ev = torch.matmul(q, k.transpose(0, 1)) * self.scale  # [R, N]

            # Mask non-resume tokens with -1e4 (FP16-safe!)
            mask_bias = (1.0 - resume_mask) * (-10000.0)  # [1, N]
            evidence_logits = raw_ev + mask_bias  # [R, N]

            if self.use_null_evidence_slot:
                null_logit = torch.matmul(q, self.null_evidence_key.unsqueeze(-1)) * self.scale  # [R, 1]
                evidence_with_null = torch.cat((evidence_logits, null_logit), dim=-1)  # [R, N+1]
                ev_weights = torch.softmax(evidence_with_null, dim=-1)  # [R, N+1]
                ev_vecs = (
                    torch.matmul(ev_weights[:, :-1], hidden)
                    + ev_weights[:, -1:].to(hidden.dtype) * self.null_evidence_value.unsqueeze(0)
                )  # [R, D]
                out_evidence = evidence_with_null
            else:
                ev_weights = torch.softmax(evidence_logits, dim=-1)  # [R, N]
                ev_vecs = torch.matmul(ev_weights, hidden)  # [R, D]
                out_evidence = evidence_logits

            pair_feats = torch.cat(
                (req_vecs, ev_vecs, req_vecs - ev_vecs, req_vecs * ev_vecs),
                dim=-1,
            )  # [R, 4D]
            if self.support_head_type == "flat":
                support_logits = self.support(pair_feats)  # [R, 4]
            else:
                sh = self.support(pair_feats)
                p = torch.sigmoid(self.support_presence(sh).squeeze(-1).float())
                d = torch.sigmoid(self.support_refutation(sh).squeeze(-1).float())
                s = torch.sigmoid(self.support_sufficiency(sh).squeeze(-1).float())
                probs = torch.stack((p * (1.0 - d) * s, p * (1.0 - d) * (1.0 - s), 1.0 - p, p * d), dim=-1)
                support_logits = torch.log(probs.clamp(min=1e-6, max=1.0)).to(pair_feats.dtype)

            return states, req_bio_logits, out_evidence, support_logits

    return TechATSReader


def _validate_optional_limit(name, value, minimum, maximum):
    if value is None:
        return None
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


class Torch1BBackend:
    def __init__(self, directory, *, manifest=None, device="auto", max_tokens=None, window_max_tokens=None,
                 window_overlap_tokens=None, maxTokens=None, windowMaxTokens=None, windowOverlapTokens=None,
                 config_sha256=None, config_bytes=None):
        self.directory = Path(directory).resolve()
        self.manifest_source = manifest
        self.device = device
        self._config_sha256 = config_sha256
        self._config_bytes = config_bytes
        self.reader = None
        self._max_tokens_option = _validate_optional_limit(
            "max_tokens", max_tokens if max_tokens is not None else maxTokens, 8, 7999)
        self._window_max_tokens_option = _validate_optional_limit(
            "window_max_tokens", window_max_tokens if window_max_tokens is not None else windowMaxTokens, 8, 7999)
        overlap = window_overlap_tokens if window_overlap_tokens is not None else windowOverlapTokens
        self._window_overlap_tokens_option = _validate_optional_limit("window_overlap_tokens", overlap, 0, 7999)
        self.window_max_tokens = self._window_max_tokens_option or (4096 if str(device).startswith("cuda") else 2560)
        self.window_overlap_tokens = 256 if self._window_overlap_tokens_option is None else self._window_overlap_tokens_option
        self.max_tokens = self._max_tokens_option if self._max_tokens_option is not None else 7999

    @property
    def jd_only_bio(self):
        manifest = getattr(self, "manifest", None)
        return manifest_jd_only_bio(manifest) if manifest else False

    @property
    def jd_only_bio_pass(self):
        return self.jd_only_bio

    def load(self):
        if self.reader is not None:
            return
        self.manifest, self.tokenizer = read_pack(self.directory, self.manifest_source, self.directory / "tokenizer.json")
        if self.manifest["id"] not in ("localats-v1-1b-tech-en", "localats-v2-1b-tech-en") or not self.manifest["filename"].endswith(".safetensors"):
            raise ValueError("Expected a LocalATS v1/v2 1B safetensors model manifest")
        from ..router import DEFAULT_PACK_CATALOG, V2_PACK_CATALOG
        from .pack import open_regular_file, read_verified_bytes
        from hashlib import sha256 as _sha256
        import json as _json

        catalog_match = next(
            (p for cat in (V2_PACK_CATALOG, DEFAULT_PACK_CATALOG) for p in cat
             if p.get("status") == "available"
             and p.get("id") == self.manifest["id"]
             and p.get("version") == self.manifest["version"]),
            None,
        )
        if self.manifest_source is None and catalog_match is not None:
            pinned_m = catalog_match["manifest"]
            if (self.manifest.get("sha256") != pinned_m["sha256"]
                    or self.manifest.get("bytes") != pinned_m["bytes"]
                    or self.manifest.get("filename") != pinned_m["filename"]
                    or (pinned_m.get("tokenizerSha256") is not None
                        and self.manifest.get("tokenizerSha256") != pinned_m["tokenizerSha256"])):
                raise ValueError("Manifest for known 1B model does not match pinned catalog digest")

        weights_path = self.directory / self.manifest["filename"]
        verified_weight_bytes = read_verified_bytes(weights_path, self.manifest)

        config_sha = self._config_sha256
        config_bytes = self._config_bytes
        if config_sha is None and catalog_match is not None and catalog_match.get("configSha256"):
            config_sha = catalog_match["configSha256"]
            config_bytes = catalog_match.get("configBytes")
        config_path = self.directory / "config.json"
        if config_sha is not None and config_bytes is not None:
            raw_cfg = read_verified_bytes(config_path, {"bytes": config_bytes, "sha256": config_sha})
        else:
            with open_regular_file(config_path) as (handle, _info):
                raw_cfg = handle.read()
            if config_sha is not None and _sha256(raw_cfg).hexdigest() != config_sha:
                raise ValueError("Model config.json SHA-256 mismatch")
        cfg_dict = _json.loads(raw_cfg.decode("utf-8"))
        if not isinstance(cfg_dict, dict) or not isinstance(cfg_dict.get("model_type"), str):
            raise ValueError("Invalid model config.json")

        import torch
        from safetensors.torch import load as load_safetensors_bytes
        from transformers import AutoConfig, AutoModel

        device = self.device
        if device == "auto":
            device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        if device not in ("cpu", "cuda", "mps") and not device.startswith("cuda:"):
            raise ValueError("Device must be auto, cpu, cuda, cuda:N, or mps")
        self.runtime = device
        self.torch = torch
        # Construct both config and state strictly from the already-verified in-memory bytes
        # so no file is reopened after SHA-256 verification.
        model_type = cfg_dict["model_type"]
        config = AutoConfig.for_model(model_type, **{k: v for k, v in cfg_dict.items() if k != "model_type"})
        if getattr(config, "max_position_embeddings", 0) < self.manifest["maxTokens"]:
            raise ValueError("Encoder context is smaller than the manifest context")
        state = load_safetensors_bytes(verified_weight_bytes)
        del verified_weight_bytes
        if device != "cpu":
            state = {k: v.to(device=device) for k, v in state.items()}
        use_null_slot = bool(
            getattr(config, "localats_use_null_evidence_slot", False)
            or self.manifest.get("includeNullSlot")
            or "null_evidence_key" in state
        )
        support_head_type = "factored" if "support_presence.weight" in state else "flat"
        declared_head_type = self.manifest.get("supportHeadType")
        if declared_head_type is not None and declared_head_type != support_head_type:
            raise ValueError(
                f"Manifest supportHeadType ({declared_head_type}) does not match weights ({support_head_type})"
            )
        self._use_null_slot = use_null_slot
        with torch.device("meta"):
            encoder = AutoModel.from_config(config, trust_remote_code=False, attn_implementation="sdpa")
            reader = build_reader_class()(encoder, use_null_evidence_slot=use_null_slot, support_head_type=support_head_type)
        # ModernBERT has nonpersistent RoPE buffers. Building on CPU initializes
        # those buffers while assign=True reuses the verified checkpoint tensors.
        if any(buffer.is_meta for buffer in reader.buffers()):
            encoder = AutoModel.from_config(config, trust_remote_code=False, attn_implementation="sdpa")
            reader = build_reader_class()(encoder, use_null_evidence_slot=use_null_slot, support_head_type=support_head_type)
        reader.load_state_dict(state, strict=True, assign=True)
        del state
        self.max_tokens = (self._max_tokens_option if self._max_tokens_option is not None
                           else int(self.manifest["maxTokens"]))
        if self._window_max_tokens_option is not None:
            window_max = self._window_max_tokens_option
        elif self.manifest.get("windowMaxTokens") is not None:
            window_max = int(self.manifest["windowMaxTokens"])
        else:
            window_max = 4096 if str(device).startswith("cuda") else 2560
        self.window_max_tokens = int(window_max)
        if self._window_overlap_tokens_option is not None:
            overlap = self._window_overlap_tokens_option
        elif self.manifest.get("windowOverlapTokens") is not None:
            overlap = int(self.manifest["windowOverlapTokens"])
        else:
            overlap = 256
        self.window_overlap_tokens = int(overlap)
        self.calibration = self.manifest["calibration"]
        # Use BF16 on MPS and native-BF16 CUDA GPUs; on CPU use float32 unless x86 AVX512-BF16 is present
        # because emulated CPU BF16 (e.g. Apple Silicon CPU) is ~10-20x slower than float32.
        cpu_bf16 = False
        if device == "cpu":
            try:
                cpu_bf16 = bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.is_available()
                                and hasattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported")
                                and torch.ops.mkldnn._is_mkldnn_bf16_supported())
            except Exception:
                cpu_bf16 = False
        use_bf16 = cpu_bf16 or device == "mps" or (str(device).startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False))
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32
        try:
            self.reader = reader.eval().to(device=device, dtype=self.dtype)
        except (RuntimeError, TypeError):
            if device not in ("mps", "cpu") or self.dtype != torch.bfloat16:
                raise
            self.dtype = torch.float32
            self.reader = reader.eval().to(device=device, dtype=self.dtype)

    def score(self, request):
        if self.reader is None:
            raise RuntimeError("Load the LocalATS reader first")
        torch = self.torch
        ids, start = request.input_ids, request.resume_start
        membership = request.membership
        with torch.inference_mode():
            _, bio, evidence, support = self.reader(
                input_ids=torch.tensor([ids], dtype=torch.long, device=self.runtime),
                attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device=self.runtime),
                resume_mask=torch.tensor([[start <= i < len(ids) - 1 for i in range(len(ids))]],
                                         dtype=self.dtype, device=self.runtime),
                req_membership=(torch.tensor(membership, dtype=self.dtype, device=self.runtime)
                                if membership else None),
            )
        if not membership:
            return ReaderOutput(bio[0].float().tolist(), [], [])
        ev_f = evidence.float()
        if getattr(self, "_use_null_slot", False) and ev_f.shape[-1] == len(ids) + 1:
            resume_and_null = torch.cat([ev_f[:, start:len(ids) - 1], ev_f[:, len(ids):len(ids) + 1]], dim=-1)
            null_probs = torch.softmax(resume_and_null, dim=-1)[:, -1].tolist()
            return ReaderOutput(
                bio[0].float().tolist(),
                support.float().tolist(),
                ev_f[:, :len(ids)].tolist(),
                null_evidence_prob=null_probs,
            )
        return ReaderOutput(bio[0].float().tolist(), support.float().tolist(), ev_f.tolist())

    def get_info(self):
        if self.reader is None:
            raise RuntimeError("Load the LocalATS reader first")
        return model_info(self.manifest, "torch", f"{self.runtime}-{str(self.dtype).split('.')[-1]}")

    def dispose(self):
        self.reader = None
