"""两个模型入口共用同一种调用方式：输入提示词和 PIL 图像，返回一段文字。"""

from contextlib import nullcontext

import base64
import io
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


class OutputLimitError(ValueError):
    """Generation stopped at the token limit."""

    def __init__(self, partial=None):
        self.partial = partial
        super().__init__("回复达到长度上限，请精简每项并完整输出 JSON，取证时可用 has_more 分页。")


class HttpModel:
    """连接已启动的视觉模型服务。图片用 PNG 传输，不引入额外 JPEG 压缩。"""

    accepts_token_limit = True

    def __init__(self, model, base_url, timeout=600, encoding_lora=None, connections_lora=None, notation_lora=None, panels_lora=None):
        self.encoding_lora = encoding_lora
        if encoding_lora:
            if encoding_lora == model:
                raise ValueError('服务端 LoRA 别名必须与基础模型名不同。')
            self.ask_encoding = HttpModel(encoding_lora, base_url, timeout).ask
        self.connections_lora = connections_lora
        if connections_lora:
            if connections_lora in (model, encoding_lora):
                raise ValueError("流程角色的 LoRA 别名须与基础模型及图表适配器不同。")
            self.ask_connections = HttpModel(connections_lora, base_url, timeout).ask
        self.notation_lora = notation_lora
        if notation_lora:
            if notation_lora in (model, encoding_lora, connections_lora):
                raise ValueError("文字角色的 LoRA 别名须与基础模型及其他适配器不同。")
            self.ask_notation = HttpModel(notation_lora, base_url, timeout).ask
        self.panels_lora = panels_lora
        if panels_lora:
            if panels_lora in (model, encoding_lora, connections_lora, notation_lora):
                raise ValueError("面板角色的 LoRA 别名须与基础模型及其他适配器不同。")
            self.ask_panels = HttpModel(panels_lora, base_url, timeout).ask
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.backend = "api"

    def ask(self, system, prompt, images, max_tokens=2048):
        parts = []
        for image in images:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        parts.append({"type": "text", "text": prompt})
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}]}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("SCI_IMAGE_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"模型服务返回 HTTP {exc.code}。请核对模型名、密钥及多图/JSON 支持。") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"无法连接模型服务或请求超时，请检查服务地址、启动状态和日志。{exc.reason if isinstance(exc, URLError) else exc}") from exc
        try:
            message = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("模型服务的回复缺少 choices[0].message.content。") from exc
        if data["choices"][0].get("finish_reason") == "length":
            raise OutputLimitError(message if isinstance(message, str) else None)
        if not isinstance(message, str):
            raise ValueError("模型服务未返回文本。")
        return message


class LocalModel:
    """直接加载一份 Qwen3-VL 权重，所有角色依次复用。"""

    accepts_token_limit = True

    def __init__(self, model, encoding_lora=None, connections_lora=None, notation_lora=None, panels_lora=None):
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("本地推理需要 PyTorch、torchvision 和 requirements-image-local.txt 中的依赖。") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("本地 Transformers 入口需要 CUDA GPU。CPU 或量化服务请使用 --backend api。")
        self.model = model
        self.backend = "transformers"
        self.torch = torch
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(model)
        self.network = Qwen3VLForConditionalGeneration.from_pretrained(
            model, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()

        self.encoding_lora = encoding_lora
        self.connections_lora = connections_lora
        self.notation_lora = notation_lora
        self.panels_lora = panels_lora
        adapters = [(name, path) for name, path in (
            ("encoding", encoding_lora), ("connections", connections_lora), ("notation", notation_lora),
            ("panels", panels_lora)) if path]
        if len({path for _, path in adapters}) != len(adapters):
            raise ValueError("请为每个角色分别指定适配器。")
        if adapters:
            from peft import PeftModel
            first, path = adapters[0]
            self.network = PeftModel.from_pretrained(
                self.network, path, adapter_name=first, is_trainable=False)
            for name, path in adapters[1:]:
                self.network.load_adapter(path, adapter_name=name, is_trainable=False)
            self.network.eval()

    def _with_adapter(self, role, system, prompt, images, max_tokens=2048):
        if not getattr(self, role + "_lora", None):
            return self.ask(system, prompt, images, max_tokens)
        if self.network.active_adapter != role:
            self.network.set_adapter(role)
            # PEFT set_adapter can re-enable gradients on the selected adapter.
            self.network.requires_grad_(False)
        return self._generate(system, prompt, images, max_tokens)

    def ask_encoding(self, system, prompt, images, max_tokens=2048):
        return self._with_adapter("encoding", system, prompt, images, max_tokens)

    def ask_connections(self, system, prompt, images, max_tokens=2048):
        return self._with_adapter("connections", system, prompt, images, max_tokens)

    def ask_notation(self, system, prompt, images, max_tokens=2048):
        return self._with_adapter("notation", system, prompt, images, max_tokens)

    def ask_panels(self, system, prompt, images, max_tokens=2048):
        return self._with_adapter("panels", system, prompt, images, max_tokens)

    def ask(self, system, prompt, images, max_tokens=2048):
        adapted = any(getattr(self, role + "_lora", None)
                      for role in ("encoding", "connections", "notation", "panels"))
        with self.network.disable_adapter() if adapted else nullcontext():
            return self._generate(system, prompt, images, max_tokens)

    def _generate(self, system, prompt, images, max_tokens=2048):
        # 先套用模型自带的聊天模板，再把 PIL 像素交给视觉处理器。
        parts = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": parts}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.network.device)
        with self.torch.inference_mode():
            output = self.network.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        generated = output[:, inputs["input_ids"].shape[1]:]
        if generated.shape[1] >= max_tokens:
            eos = self.network.generation_config.eos_token_id
            stop_ids = eos if isinstance(eos, (list, tuple)) else [eos]
            if generated[0, -1].item() not in stop_ids:
                raise OutputLimitError(self.processor.batch_decode(generated, skip_special_tokens=True)[0])
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]
